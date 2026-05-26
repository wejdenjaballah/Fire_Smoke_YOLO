#!/usr/bin/env python3
"""ESP32-CAM fire/smoke detection with MQTT + dynamic camera switching."""

from __future__ import annotations

from collections import deque
import json
import os
import socket
import threading
import time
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
    # (Nafs l'code mta3k bch ylawej 3al model)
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
    raise FileNotFoundError("Model file not found.")

# =========================
# CONFIG CAMERAS
# =========================
# Houni n7otou les IPs mta3 les 2 ESP32
CAMERAS = {
    "robot": "http://esp-robot.local:81/stream",    # Badel hethi b IP robot ken ma tekhdemsh b .local
    "plafond": "http://esp-plafond.local:81/stream" # Badel hethi b IP plafond
}

# L'camera par défaut awel ma yebda l'script
DEFAULT_CAMERA = "robot"
CURRENT_SOURCE_ID = DEFAULT_CAMERA 

MQTT_BROKER = "127.0.0.1"
MQTT_PORT = 1883
MQTT_TOPIC_ALERT = "esp32/alert"
MQTT_TOPIC_CONTROL = "esp32/control/camera" # Topic jdid bch nesm3ou fih les boutons
MQTT_ALERT_HEARTBEAT_SEC = 2.0
MQTT_NO_ALERT_HEARTBEAT_SEC = 0.0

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
STREAM_READ_TIMEOUT_SEC = 20.0
RECONNECT_DELAY_SEC = 1.5

SHOW_PREVIEW = False
SNAPSHOT_DIR = BASE_DIR.parent / "outputs" / "snapshots"
SNAPSHOT_PATH = SNAPSHOT_DIR / "last_alert.jpg"

def utc_now_iso() -> str: return datetime.now(timezone.utc).isoformat()
def normalize_label(label: str) -> str: return label.strip().lower()

def detect_local_ip() -> str:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()

def annotated_stream_url() -> str: return f"http://{detect_local_ip()}:{ANNOTATED_STREAM_PORT}{ANNOTATED_STREAM_PATH}"
def snapshot_url() -> str: return f"http://{detect_local_ip()}:{ANNOTATED_STREAM_PORT}{SNAPSHOT_STREAM_PATH}"

def format_alert_text(labels: Iterable[str]) -> str:
    labels = sorted(set(labels))
    return "NO ALERT" if not labels else "ALERTE : " + ", ".join(label.upper() for label in labels)

def model_names_dict(model: YOLO) -> Dict[int, str]:
    names = model.names
    if isinstance(names, dict): return {int(k): str(v) for k, v in names.items()}
    if isinstance(names, list): return {i: str(v) for i, v in enumerate(names)}
    return {}

def draw_status_panel(frame: np.ndarray, alert_text: str, fps: float, top_confidence: float) -> None:
    color = (0, 180, 0) if alert_text == "NO ALERT" else (0, 0, 255)
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 82), (20, 20, 20), -1)
    cv2.putText(frame, f"Cam: {CURRENT_SOURCE_ID.upper()} | {alert_text}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    cv2.putText(frame, f"FPS: {fps:.1f} | CONF: {top_confidence:.2f}", (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 1, cv2.LINE_AA)

def draw_detections(frame: np.ndarray, detections: List[Dict[str, object]]) -> np.ndarray:
    annotated = frame.copy()
    for item in detections:
        x1, y1, x2, y2 = int(item["x1"]), int(item["y1"]), int(item["x2"]), int(item["y2"])
        label, confidence = str(item["label"]).upper(), float(item["confidence"])
        color = (36, 92, 232) if label == "FIRE" else (38, 166, 91)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        text = f"{label} {confidence:.2f}"
        (text_width, text_height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        label_top = max(0, y1 - text_height - 12)
        cv2.rectangle(annotated, (x1, label_top), (x1 + text_width + 14, label_top + text_height + 10), color, -1)
        cv2.putText(annotated, text, (x1 + 7, label_top + text_height + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    return annotated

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
        if self._thread is not None and self._thread.is_alive(): return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def switch_source(self, new_url: str) -> None:
        """Méthode jdida bch tbadal l'camera dynamique"""
        print(f"[STREAM] Stopping current stream...")
        self.stop()
        with self._lock:
            self._frame = None # Nettoyage frame 9dim
        self.url = new_url
        print(f"[STREAM] Starting new stream: {self.url}")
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
                print(f"[INFO] Connecting to ESP32 stream: {self.url}")
                with requests.get(self.url, stream=True, timeout=(5.0, STREAM_READ_TIMEOUT_SEC)) as response:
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
                time.sleep(RECONNECT_DELAY_SEC)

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
            snapshot_bytes = encoded.tobytes()
            SNAPSHOT_PATH.write_bytes(snapshot_bytes)
            with self._lock: self._snapshot_bytes = snapshot_bytes
    def get(self) -> bytes | None:
        with self._lock: return self._frame_bytes
    def get_snapshot(self) -> bytes | None:
        with self._lock:
            if self._snapshot_bytes is not None: return self._snapshot_bytes
        if SNAPSHOT_PATH.exists():
            data = SNAPSHOT_PATH.read_bytes()
            with self._lock: self._snapshot_bytes = data
            return data
        return None

FRAME_STORE = AnnotatedFrameStore()

class MJPEGRequestHandler(server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        request_path = urlsplit(self.path).path
        if request_path == SNAPSHOT_STREAM_PATH:
            snapshot_bytes = FRAME_STORE.get_snapshot()
            if snapshot_bytes is None:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.end_headers()
            self.wfile.write(snapshot_bytes)
            return
        if request_path == ANNOTATED_STREAM_PATH:
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    frame_bytes = FRAME_STORE.get()
                    if frame_bytes is None:
                        time.sleep(0.05)
                        continue
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")
                    time.sleep(1.0 / STREAM_MAX_FPS)
            except Exception: pass
            return
        self.send_error(404)
    def log_message(self, format: str, *args) -> None: pass

def start_stream_server() -> server.ThreadingHTTPServer:
    httpd = server.ThreadingHTTPServer((ANNOTATED_STREAM_BIND, ANNOTATED_STREAM_PORT), MJPEGRequestHandler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd

# =========================
# MQTT W CHANGER CAMERA
# =========================
stream_reader = None # Bch n'accédiwlou mel callback MQTT

def on_connect(client, userdata, flags, reason_code, properties=None):
    if reason_code == 0:
        print("[MQTT] Connected")
        # Nasem3ou topic mta3 control
        client.subscribe(MQTT_TOPIC_CONTROL)
        print(f"[MQTT] Subscribed to {MQTT_TOPIC_CONTROL}")

def on_message(client, userdata, msg):
    global CURRENT_SOURCE_ID, stream_reader
    try:
        payload = json.loads(msg.payload.decode())
        action = payload.get("action")
        if action == "switch_camera":
            cam_id = payload.get("camera")
            if cam_id in CAMERAS and cam_id != CURRENT_SOURCE_ID:
                print(f"\n[>>>] COMMAND RECEIVED: Switching to {cam_id.upper()} [<<<]\n")
                CURRENT_SOURCE_ID = cam_id
                # Nbadlou l'URL f west l'objet stream_reader bch y9os l9dima w y7el jdida
                if stream_reader:
                    stream_reader.switch_source(CAMERAS[cam_id])
    except Exception as e:
        print(f"[MQTT] Error parsing message: {e}")

def build_payload(labels: List[str], detections: List[Dict[str, object]], fps: float, snapshot_version: int) -> Dict[str, object]:
    now_dt = datetime.now()
    top_detection = max(detections, key=lambda item: float(item["confidence"]), default=None)
    return {
        "source": CURRENT_SOURCE_ID.upper(), # Dynamique tawa (ROBOT wala PLAFOND)
        "streamUrl": annotated_stream_url(),
        "snapshotUrl": snapshot_url(),
        "date": now_dt.strftime("%Y-%m-%d"),
        "time": now_dt.strftime("%H:%M:%S"),
        "alertActive": bool(labels),
        "labels": labels,
        "message": format_alert_text(labels),
        "fps": round(fps, 2),
    }

def main() -> None:
    global stream_reader, CURRENT_SOURCE_ID

    model = YOLO(str(MODEL_PATH))
    model_names = model_names_dict(model)

    mqtt_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    mqtt_client.on_connect = on_connect
    mqtt_client.on_message = on_message
    mqtt_client.connect(MQTT_BROKER, MQTT_PORT, 60)
    mqtt_client.loop_start()

    http_server = start_stream_server()
    
    # Lancement b l'camera par défaut
    stream_reader = LatestMJPEGStream(CAMERAS[CURRENT_SOURCE_ID])
    stream_reader.start()

    last_publish_ts = 0.0
    last_state_signature: str | None = None
    last_seen_frame_id = 0
    frame_index = 0
    infer_timestamps: deque[float] = deque(maxlen=8)
    snapshot_version = 0
    last_snapshot_ts = 0.0

    try:
        while True:
            frame, frame_id, frame_ts = stream_reader.latest()
            if frame is None or frame_id == last_seen_frame_id:
                time.sleep(0.01)
                continue

            last_seen_frame_id = frame_id
            frame_index += 1
            now = frame_ts or time.time()

            should_infer = (frame_index == 1 or PROCESS_EVERY_N_FRAMES <= 1 or (frame_index % PROCESS_EVERY_N_FRAMES) == 0)
            
            if should_infer:
                results = model.predict(frame, imgsz=IMAGE_SIZE, conf=CONFIDENCE_THRESHOLD, device=DEVICE, verbose=False)
                detections = []
                if results[0].boxes is not None:
                    for box in results[0].boxes:
                        label = normalize_label(model_names.get(int(box.cls.item()), str(int(box.cls.item()))))
                        if label in TARGETS:
                            x1, y1, x2, y2 = box.xyxy[0].tolist()
                            detections.append({"label": label, "confidence": round(float(box.conf.item()), 4), "x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2)})

                last_labels_unique = sorted({item["label"] for item in detections})
                infer_timestamps.append(now)
                detection_fps = (len(infer_timestamps) - 1) / max(infer_timestamps[-1] - infer_timestamps[0], 1e-6) if len(infer_timestamps) >= 2 else 0.0
                
                annotated = draw_detections(frame, detections)
                draw_status_panel(annotated, format_alert_text(last_labels_unique), detection_fps, max((float(i["confidence"]) for i in detections), default=0.0))
                FRAME_STORE.update(annotated)

                if last_labels_unique and (now - last_snapshot_ts) >= SNAPSHOT_MIN_INTERVAL_SEC:
                    FRAME_STORE.update_snapshot(annotated)
                    last_snapshot_ts = now
                    snapshot_version += 1

                payload = build_payload(labels=last_labels_unique, detections=detections, fps=detection_fps, snapshot_version=snapshot_version)
                state_signature = f"{payload['alertActive']}|{','.join(last_labels_unique)}|{CURRENT_SOURCE_ID}"

                publish_interval = MQTT_ALERT_HEARTBEAT_SEC if payload["alertActive"] else MQTT_NO_ALERT_HEARTBEAT_SEC
                if last_state_signature is None or state_signature != last_state_signature or (publish_interval > 0 and (now - last_publish_ts) >= publish_interval):
                    mqtt_client.publish(MQTT_TOPIC_ALERT, json.dumps(payload), qos=1)
                    last_publish_ts = now
                    last_state_signature = state_signature

    finally:
        http_server.shutdown()
        if stream_reader: stream_reader.stop()
        mqtt_client.loop_stop()
        mqtt_client.disconnect()

if __name__ == "__main__":
    main()