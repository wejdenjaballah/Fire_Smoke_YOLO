#!/usr/bin/env python3
"""ESP32-CAM fire/smoke detection with Visual Servoing (Manual Switch)."""

from __future__ import annotations
import json
import os
import socket
import threading
import time
from collections import deque
from datetime import datetime, timezone
from http import server
from pathlib import Path
from typing import Dict, Iterable, List
from urllib.parse import urlsplit

import cv2
import numpy as np
import paho.mqtt.client as mqtt
import requests
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent

def resolve_model_path() -> Path:
    search_roots: List[Path] = [BASE_DIR, *BASE_DIR.parents, Path.cwd().resolve()]
    candidates: List[Path] = []
    for root in search_roots:
        candidates.extend([
            root / "models" / "best_nano_111.pt",
            root / "models" / "best.tflite",
            root / "Fire_Smoke_YOLO" / "models" / "best_nano_111.pt",
        ])
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError("Model file not found. Check your weights path.")

# =========================
# CONFIGURATION
# =========================
CAMERAS = {
    "robot": "http://esp-robot.local:81/stream",    # URL camera Robot
    "plafond": "http://esp-plafond.local:81/stream" # URL camera Plafond
}

MQTT_BROKER = "127.0.0.1"
MQTT_PORT = 1883
MQTT_TOPIC_ALERT = "esp32/alert"
MQTT_TOPIC_CONTROL = "esp32/control/camera"
MQTT_TOPIC_MOVE = "esp32/robot/move"

MODEL_PATH = resolve_model_path()
TARGETS = ["fire", "smoke"]
DEVICE = "cpu"
IMAGE_SIZE = 192
CONFIDENCE_THRESHOLD = 0.35
PROCESS_EVERY_N_FRAMES = 1

ANNOTATED_STREAM_BIND = "0.0.0.0"
ANNOTATED_STREAM_PORT = 8081
ANNOTATED_STREAM_PATH = "/stream"
SNAPSHOT_STREAM_PATH = "/snapshot.jpg"
JPEG_QUALITY = 75
SNAPSHOT_MIN_INTERVAL_SEC = 1.0
STREAM_MAX_FPS = 7.0

SNAPSHOT_DIR = BASE_DIR.parent / "outputs" / "snapshots"
SNAPSHOT_PATH = SNAPSHOT_DIR / "last_alert.jpg"

CURRENT_SOURCE_ID = "plafond" # Dima yebda mel plafond
ROBOT_MODE = "auto" # "auto" wela "manual"
stream_reader = None
mqtt_client_global = None

def detect_local_ip() -> str:
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        sock.close()
        return ip
    except OSError:
        return "127.0.0.1"

def annotated_stream_url() -> str: return f"http://{detect_local_ip()}:{ANNOTATED_STREAM_PORT}{ANNOTATED_STREAM_PATH}"
def snapshot_url() -> str: return f"http://{detect_local_ip()}:{ANNOTATED_STREAM_PORT}{SNAPSHOT_STREAM_PATH}"
def format_alert_text(labels: Iterable[str]) -> str: return "NO ALERT" if not labels else "ALERTE : " + ", ".join(label.upper() for label in sorted(set(labels)))

class LatestMJPEGStream:
    def __init__(self, url: str) -> None:
        self.url = url
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._frame_id = 0
        self._frame_ts = 0.0
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive(): return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive(): self._thread.join(timeout=2.0)

    def switch_source(self, new_url: str) -> None:
        print(f"[STREAM] Switching to: {new_url}")
        self.stop()
        with self._lock: self._frame = None
        self.url = new_url
        self.start()

    def latest(self) -> tuple[np.ndarray | None, int, float]:
        with self._lock: return self._frame, self._frame_id, self._frame_ts

    def _set_frame(self, frame: np.ndarray) -> None:
        with self._lock:
            self._frame = frame
            self._frame_id += 1
            self._frame_ts = time.time()

    def _reader_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                with requests.get(self.url, stream=True, timeout=(5.0, 20.0)) as response:
                    response.raise_for_status()
                    buffer = b""
                    for chunk in response.iter_content(chunk_size=8192):
                        if self._stop_event.is_set(): return
                        if not chunk: continue
                        buffer += chunk
                        if len(buffer) > 2_000_000: buffer = buffer[-1_000_000:]
                        start = buffer.find(b"\xff\xd8")
                        end = buffer.find(b"\xff\xd9")
                        while start != -1 and end != -1 and end > start:
                            jpg = buffer[start : end + 2]
                            buffer = buffer[end + 2 :]
                            frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                            if frame is not None: self._set_frame(frame)
                            start = buffer.find(b"\xff\xd8")
                            end = buffer.find(b"\xff\xd9")
            except Exception as exc:
                if self._stop_event.is_set(): return
                print(f"[WARN] Stream lost: {exc}. Reconnecting...")
                time.sleep(1.5)

class AnnotatedFrameStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frame_bytes: bytes | None = None
        self._snapshot_bytes: bytes | None = None
    def update(self, frame: np.ndarray) -> None:
        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        if ok:
            with self._lock: self._frame_bytes = encoded.tobytes()
    def update_snapshot(self, frame: np.ndarray) -> None:
        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if ok:
            SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
            snap = encoded.tobytes()
            SNAPSHOT_PATH.write_bytes(snap)
            with self._lock: self._snapshot_bytes = snap
    def get(self) -> bytes | None:
        with self._lock: return self._frame_bytes
    def get_snapshot(self) -> bytes | None:
        with self._lock: return self._snapshot_bytes

FRAME_STORE = AnnotatedFrameStore()

class MJPEGRequestHandler(server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == SNAPSHOT_STREAM_PATH:
            snap = FRAME_STORE.get_snapshot()
            if not snap:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.end_headers()
            self.wfile.write(snap)
            return
        if path == ANNOTATED_STREAM_PATH:
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    frame_bytes = FRAME_STORE.get()
                    if frame_bytes:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")
                    time.sleep(1.0 / STREAM_MAX_FPS)
            except Exception: pass
            return
        self.send_error(404)
    def log_message(self, format: str, *args) -> None: pass

def start_stream_server():
    httpd = server.ThreadingHTTPServer((ANNOTATED_STREAM_BIND, ANNOTATED_STREAM_PORT), MJPEGRequestHandler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd

def on_connect(client, userdata, flags, rc, properties=None):
    if rc == 0:
        client.subscribe(MQTT_TOPIC_CONTROL)
        print("[MQTT] Connected & Subscribed to Control Topic")

def on_message(client, userdata, msg):
    global CURRENT_SOURCE_ID, stream_reader, ROBOT_MODE
    try:
        payload = json.loads(msg.payload.decode())
        action = payload.get("action")
        
        # Action: Changer de camera
        if action == "switch_camera":
            cam_id = payload.get("camera")
            if cam_id in CAMERAS and cam_id != CURRENT_SOURCE_ID:
                CURRENT_SOURCE_ID = cam_id
                if stream_reader: stream_reader.switch_source(CAMERAS[cam_id])
                
        # Action: Changer le mode (Auto / Manuel)
        elif action == "set_mode":
            ROBOT_MODE = payload.get("mode", "auto")
            print(f"[MODE] Changement de mode : {ROBOT_MODE.upper()}")
            if ROBOT_MODE == "manual":
                client.publish(MQTT_TOPIC_MOVE, "STOP")
                
        # Action: Deplacement Manuel
        elif action == "manual_move":
            if ROBOT_MODE == "manual":
                direction = payload.get("direction", "STOP")
                client.publish(MQTT_TOPIC_MOVE, direction)
                
    except Exception: pass

def draw_info(frame: np.ndarray, labels: List[str], fps: float):
    text = format_alert_text(labels)
    color = (0, 180, 0) if not labels else (0, 0, 255)
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 82), (20, 20, 20), -1)
    mode_txt = f" | MODE: {ROBOT_MODE.upper()}" if CURRENT_SOURCE_ID == "robot" else ""
    cv2.putText(frame, f"Cam: {CURRENT_SOURCE_ID.upper()}{mode_txt} | {text}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    cv2.putText(frame, f"FPS: {fps:.1f}", (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 1, cv2.LINE_AA)
    return frame

def main():
    global stream_reader, CURRENT_SOURCE_ID, mqtt_client_global

    model = YOLO(str(MODEL_PATH))
    names = {int(k): str(v) for k, v in model.names.items()} if isinstance(model.names, dict) else {i: str(v) for i, v in enumerate(model.names)}

    mqtt_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    mqtt_client.on_connect = on_connect
    mqtt_client.on_message = on_message
    mqtt_client.connect(MQTT_BROKER, MQTT_PORT, 60)
    mqtt_client.loop_start()
    mqtt_client_global = mqtt_client

    http_server = start_stream_server()
    stream_reader = LatestMJPEGStream(CAMERAS[CURRENT_SOURCE_ID])
    stream_reader.start()

    last_pub = 0.0
    last_frame_id = 0
    frame_idx = 0
    infer_ts = deque(maxlen=8)
    snapshot_ver = 0
    last_snap_ts = 0.0

    try:
        while True:
            frame, frame_id, ts = stream_reader.latest()
            if frame is None or frame_id == last_frame_id:
                time.sleep(0.01)
                continue

            last_frame_id = frame_id
            frame_idx += 1
            now = ts or time.time()

            if frame_idx == 1 or PROCESS_EVERY_N_FRAMES <= 1 or (frame_idx % PROCESS_EVERY_N_FRAMES) == 0:
                res = model.predict(frame, imgsz=IMAGE_SIZE, conf=CONFIDENCE_THRESHOLD, device=DEVICE, verbose=False)
                detections = []
                if res[0].boxes is not None:
                    for box in res[0].boxes:
                        label = str(names.get(int(box.cls.item()))).strip().lower()
                        if label in TARGETS:
                            x1, y1, x2, y2 = box.xyxy[0].tolist()
                            detections.append({
                                "label": label, "confidence": float(box.conf.item()),
                                "x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2)
                            })
                
                labels = sorted({d["label"] for d in detections})

                # --- VISUAL SERVOING (Le robot bouge UNIQUEMENT si l'utilisateur l'a selectionne) ---
                if CURRENT_SOURCE_ID == "robot" and ROBOT_MODE == "auto":
                    if len(detections) > 0:
                        top = max(detections, key=lambda d: d["confidence"])
                        w = frame.shape[1]
                        cx = (top["x1"] + top["x2"]) / 2
                        area_ratio = ((top["x2"] - top["x1"]) * (top["y2"] - top["y1"])) / (frame.shape[0] * frame.shape[1])
                        
                        cmd = "STOP"
                        if area_ratio > 0.4:
                            cmd = "STOP_PUMP"
                        else:
                            if cx < w / 3.5: cmd = "LEFT"
                            elif cx > w - (w / 3.5): cmd = "RIGHT"
                            else: cmd = "FORWARD"
                        mqtt_client.publish(MQTT_TOPIC_MOVE, cmd)
                    else:
                        mqtt_client.publish(MQTT_TOPIC_MOVE, "STOP")
                # Si on est sur plafond, et que le mode robot est AUTO, on stop le robot pour la securite
                elif CURRENT_SOURCE_ID == "plafond" and ROBOT_MODE == "auto":
                    mqtt_client.publish(MQTT_TOPIC_MOVE, "STOP")

                # --- DESSIN ET ENVOI DASHBOARD ---
                infer_ts.append(now)
                fps = (len(infer_ts) - 1) / max(infer_ts[-1] - infer_ts[0], 1e-6) if len(infer_ts) >= 2 else 0.0
                
                annotated = frame.copy()
                for d in detections:
                    cv2.rectangle(annotated, (d["x1"], d["y1"]), (d["x2"], d["y2"]), (0, 0, 255), 2)
                    cv2.putText(annotated, f"{d['label']} {d['confidence']:.2f}", (d["x1"], d["y1"]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                
                annotated = draw_info(annotated, labels, fps)
                FRAME_STORE.update(annotated)

                if labels and (now - last_snap_ts) >= SNAPSHOT_MIN_INTERVAL_SEC:
                    FRAME_STORE.update_snapshot(annotated)
                    last_snap_ts = now
                    snapshot_ver += 1

                payload = {
                    "source": CURRENT_SOURCE_ID.upper(),
                    "robotMode": ROBOT_MODE.upper(),
                    "streamUrl": annotated_stream_url(),
                    "snapshotUrl": snapshot_url(),
                    "date": datetime.now().strftime("%Y-%m-%d"),
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "alertActive": bool(labels),
                    "labels": labels,
                    "message": format_alert_text(labels),
                    "fps": round(fps, 2)
                }

                if (now - last_pub) >= 1.0 or bool(labels):
                    mqtt_client.publish(MQTT_TOPIC_ALERT, json.dumps(payload), qos=1)
                    last_pub = now

    finally:
        http_server.shutdown()
        if stream_reader: stream_reader.stop()
        mqtt_client.loop_stop()
        mqtt_client.disconnect()

if __name__ == "__main__":
    main()