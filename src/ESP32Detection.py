#!/usr/bin/env python3
"""ESP32-CAM fire/smoke detection with MQTT + annotated MJPEG stream.

This script:
- reads the raw stream from the ESP32-CAM
- runs YOLO detection
- publishes live detection data to MQTT
- exposes an annotated MJPEG stream for Node-RED/FlowFuse
- keeps the local preview disabled by default
"""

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
    env_model_path = os.getenv("YOLO_MODEL_PATH", "").strip()
    if env_model_path:
        candidate = Path(env_model_path).expanduser()
        if candidate.exists():
            return candidate.resolve()
        raise FileNotFoundError(f"YOLO_MODEL_PATH does not exist: {candidate}")

    search_roots: List[Path] = []
    for root in [BASE_DIR, *BASE_DIR.parents, Path.cwd().resolve()]:
        if root not in search_roots:
            search_roots.append(root)

    candidates: List[Path] = []
    for root in search_roots:
        candidates.extend(
            [
                root / "models" / "best_nano_111.pt",
                root / "models" / "best.tflite",
                root / "Fire_Smoke_YOLO" / "models" / "best_nano_111.pt",
                root / "Fire_Smoke_YOLO" / "models" / "best.tflite",
            ]
        )

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(
        "Model file not found. Expected models/best.pt or models/best.tflite "
        "relative to the script or project root. You can also set YOLO_MODEL_PATH."
    )


# =========================
# CONFIG
# =========================
#ESP32_IP = "192.168.137.50"
ESP32_IP = "esp32cam.local"
STREAM_URL = f"http://{ESP32_IP}:81/stream"

MQTT_BROKER = "127.0.0.1"
MQTT_PORT = 1883
MQTT_TOPIC = "esp32/alert"
MQTT_SOURCE_ID = "esp32cam"
MQTT_ALERT_HEARTBEAT_SEC = 2.0
MQTT_NO_ALERT_HEARTBEAT_SEC = 0.0
LOG_MQTT_MESSAGES = False

MODEL_PATH = resolve_model_path()
TARGETS = ["fire", "smoke"]
DEVICE = "cpu"
IMAGE_SIZE = 192
CONFIDENCE_THRESHOLD = 0.35
PROCESS_EVERY_N_FRAMES = 1

ANNOTATED_STREAM_BIND = "0.0.0.0"
ANNOTATED_STREAM_HOST = ""  # Leave empty to auto-detect the PC LAN IP.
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


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_label(label: str) -> str:
    return label.strip().lower()


def detect_local_ip() -> str:
    if ANNOTATED_STREAM_HOST:
        return ANNOTATED_STREAM_HOST
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


def annotated_stream_url() -> str:
    return f"http://{detect_local_ip()}:{ANNOTATED_STREAM_PORT}{ANNOTATED_STREAM_PATH}"


def snapshot_url() -> str:
    return f"http://{detect_local_ip()}:{ANNOTATED_STREAM_PORT}{SNAPSHOT_STREAM_PATH}"


def format_alert_text(labels: Iterable[str]) -> str:
    labels = sorted(set(labels))
    if not labels:
        return "NO ALERT"
    return "ALERTE : " + ", ".join(label.upper() for label in labels)


def model_names_dict(model: YOLO) -> Dict[int, str]:
    names = model.names
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    if isinstance(names, list):
        return {i: str(v) for i, v in enumerate(names)}
    return {}


def draw_status_panel(
    frame: np.ndarray,
    alert_text: str,
    fps: float,
    top_confidence: float,
) -> None:
    color = (0, 180, 0) if alert_text == "NO ALERT" else (0, 0, 255)
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 82), (20, 20, 20), -1)
    cv2.putText(
        frame,
        alert_text,
        (12, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.82,
        color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"FPS: {fps:.1f} | CONF: {top_confidence:.2f}",
        (12, 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )


def draw_detections(frame: np.ndarray, detections: List[Dict[str, object]]) -> np.ndarray:
    annotated = frame.copy()
    for item in detections:
        x1 = int(item["x1"])
        y1 = int(item["y1"])
        x2 = int(item["x2"])
        y2 = int(item["y2"])
        label = str(item["label"]).upper()
        confidence = float(item["confidence"])
        color = (36, 92, 232) if label == "FIRE" else (38, 166, 91)

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        text = f"{label} {confidence:.2f}"
        (text_width, text_height), _ = cv2.getTextSize(
            text,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            2,
        )
        label_top = max(0, y1 - text_height - 12)
        cv2.rectangle(
            annotated,
            (x1, label_top),
            (x1 + text_width + 14, label_top + text_height + 10),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            text,
            (x1 + 7, label_top + text_height + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return annotated


class LatestMJPEGStream:
    """Continuously reads the MJPEG stream and keeps only the newest frame."""

    def __init__(self, url: str) -> None:
        self.url = url
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._frame_id = 0
        self._frame_ts = 0.0
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)

    def latest(self) -> tuple[np.ndarray | None, int, float]:
        with self._lock:
            return self._frame, self._frame_id, self._frame_ts

    def _set_frame(self, frame: np.ndarray) -> None:
        with self._lock:
            self._frame = frame
            self._frame_id += 1
            self._frame_ts = time.time()

    def _reader_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                print(f"[INFO] Connecting to ESP32 stream: {self.url}")
                with requests.get(
                    self.url,
                    stream=True,
                    timeout=(5.0, max(STREAM_READ_TIMEOUT_SEC, 20.0)),
                ) as response:
                    response.raise_for_status()
                    buffer = b""
                    for chunk in response.iter_content(chunk_size=8192):
                        if self._stop_event.is_set():
                            return
                        if not chunk:
                            continue

                        buffer += chunk
                        if len(buffer) > 2_000_000:
                            buffer = buffer[-1_000_000:]

                        start = buffer.find(b"\xff\xd8")
                        end = buffer.find(b"\xff\xd9")
                        while start != -1 and end != -1 and end > start:
                            jpg = buffer[start : end + 2]
                            buffer = buffer[end + 2 :]
                            frame = cv2.imdecode(
                                np.frombuffer(jpg, dtype=np.uint8),
                                cv2.IMREAD_COLOR,
                            )
                            if frame is not None:
                                self._set_frame(frame)
                            start = buffer.find(b"\xff\xd8")
                            end = buffer.find(b"\xff\xd9")
            except Exception as exc:
                if self._stop_event.is_set():
                    return
                print(f"[WARN] Stream lost: {exc}")
                print("[INFO] Reconnecting stream...")
                time.sleep(RECONNECT_DELAY_SEC)


class AnnotatedFrameStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frame_bytes: bytes | None = None
        self._snapshot_bytes: bytes | None = None

    def update(self, frame: np.ndarray) -> None:
        ok, encoded = cv2.imencode(
            ".jpg",
            frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY],
        )
        if not ok:
            return
        with self._lock:
            self._frame_bytes = encoded.tobytes()

    def update_snapshot(self, frame: np.ndarray) -> None:
        ok, encoded = cv2.imencode(
            ".jpg",
            frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), 92],
        )
        if not ok:
            return
        SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
        snapshot_bytes = encoded.tobytes()
        SNAPSHOT_PATH.write_bytes(snapshot_bytes)
        with self._lock:
            self._snapshot_bytes = snapshot_bytes

    def get(self) -> bytes | None:
        with self._lock:
            return self._frame_bytes

    def get_snapshot(self) -> bytes | None:
        with self._lock:
            if self._snapshot_bytes is not None:
                return self._snapshot_bytes
        if SNAPSHOT_PATH.exists():
            data = SNAPSHOT_PATH.read_bytes()
            with self._lock:
                self._snapshot_bytes = data
            return data
        return None


FRAME_STORE = AnnotatedFrameStore()


class MJPEGRequestHandler(server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        request_path = urlsplit(self.path).path

        if request_path in ("/", "/index.html"):
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(
                f"Annotated stream available at {ANNOTATED_STREAM_PATH}\n".encode("utf-8")
            )
            return

        if request_path == SNAPSHOT_STREAM_PATH:
            snapshot_bytes = FRAME_STORE.get_snapshot()
            if snapshot_bytes is None:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
            self.send_header("Pragma", "no-cache")
            self.send_header("Expires", "0")
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(snapshot_bytes)))
            self.end_headers()
            self.wfile.write(snapshot_bytes)
            return

        if request_path != ANNOTATED_STREAM_PATH:
            self.send_error(404)
            return

        self.send_response(200)
        self.send_header("Age", "0")
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Pragma", "no-cache")
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()

        try:
            while True:
                frame_bytes = FRAME_STORE.get()
                if frame_bytes is None:
                    time.sleep(0.05)
                    continue

                self.wfile.write(b"--frame\r\n")
                self.wfile.write(b"Content-Type: image/jpeg\r\n")
                self.wfile.write(f"Content-Length: {len(frame_bytes)}\r\n\r\n".encode())
                self.wfile.write(frame_bytes)
                self.wfile.write(b"\r\n")
                time.sleep(1.0 / STREAM_MAX_FPS)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass

    def log_message(self, format: str, *args) -> None:  # noqa: A003
        return

def start_stream_server() -> server.ThreadingHTTPServer:
    httpd = server.ThreadingHTTPServer(
        (ANNOTATED_STREAM_BIND, ANNOTATED_STREAM_PORT),
        MJPEGRequestHandler,
    )
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    print(f"[INFO] Annotated MJPEG stream: {annotated_stream_url()}")
    return httpd


def on_connect(client, userdata, flags, reason_code, properties=None):
    if reason_code == 0:
        print("[MQTT] Connected")
    else:
        print(f"[MQTT] Connection failed, code={reason_code}")


def on_disconnect(client, userdata, flags, reason_code, properties=None):
    print("[MQTT] Disconnected")


def build_payload(
    *,
    labels: List[str],
    detections: List[Dict[str, object]],
    fps: float,
    snapshot_version: int,
) -> Dict[str, object]:
    now_dt = datetime.now()
    top_detection = max(
        detections,
        key=lambda item: float(item["confidence"]),
        default=None,
    )
    alert = bool(labels)
    stream = annotated_stream_url()
    snap = snapshot_url()

    return {
        "source": MQTT_SOURCE_ID,
        "streamUrl": stream,
        "stream_url": stream,
        "snapshotUrl": snap,
        "snapshot_url": snap,
        "date": now_dt.strftime("%Y-%m-%d"),
        "time": now_dt.strftime("%H:%M:%S"),
        "lastDate": now_dt.strftime("%Y-%m-%d"),
        "lastTime": now_dt.strftime("%H:%M:%S"),
        "timestamp": utc_now_iso(),
        "alert": 1 if alert else 0,
        "alertActive": alert,
        "hasSnapshot": snapshot_version > 0 or SNAPSHOT_PATH.exists(),
        "snapshotVersion": snapshot_version,
        "labels": labels,
        "message": format_alert_text(labels),
        "detections": detections,
        "top_label": top_detection["label"] if top_detection else None,
        "top_confidence": round(float(top_detection["confidence"]), 4)
        if top_detection
        else 0.0,
        "confidence": round(float(top_detection["confidence"]), 4)
        if top_detection
        else 0.0,
        "fps": round(fps, 2),
    }

def main() -> None:
    print("[INFO] Loading model...")
    print(f"[INFO] Model: {MODEL_PATH}")
    model = YOLO(str(MODEL_PATH))
    model_names = model_names_dict(model)

    mqtt_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    mqtt_client.on_connect = on_connect
    mqtt_client.on_disconnect = on_disconnect
    mqtt_client.connect(MQTT_BROKER, MQTT_PORT, 60)
    mqtt_client.loop_start()

    http_server = start_stream_server()
    stream_reader = LatestMJPEGStream(STREAM_URL)
    stream_reader.start()

    last_publish_ts = 0.0
    last_state_signature: str | None = None
    last_seen_frame_id = 0
    frame_index = 0
    last_detections: List[Dict[str, object]] = []
    last_labels_unique: List[str] = []
    last_top_confidence = 0.0
    last_alert_text = "NO ALERT"
    detection_fps = 0.0
    infer_timestamps: deque[float] = deque(maxlen=8)
    last_snapshot_ts = 0.0
    snapshot_version = 0

    try:
        while True:
            frame, frame_id, frame_ts = stream_reader.latest()
            if frame is None or frame_id == last_seen_frame_id:
                time.sleep(0.01)
                continue

            last_seen_frame_id = frame_id
            frame_index += 1
            now = frame_ts or time.time()

            should_infer = (
                frame_index == 1 or
                PROCESS_EVERY_N_FRAMES <= 1 or
                (frame_index % PROCESS_EVERY_N_FRAMES) == 0
            )

            if should_infer:
                results = model.predict(
                    frame,
                    imgsz=IMAGE_SIZE,
                    conf=CONFIDENCE_THRESHOLD,
                    device=DEVICE,
                    verbose=False,
                )

                result = results[0]
                detections: List[Dict[str, object]] = []
                if result.boxes is not None:
                    for box in result.boxes:
                        class_id = int(box.cls.item())
                        label = normalize_label(model_names.get(class_id, str(class_id)))
                        if label not in TARGETS:
                            continue
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        detections.append(
                            {
                                "label": label,
                                "confidence": round(float(box.conf.item()), 4),
                                "x1": int(x1),
                                "y1": int(y1),
                                "x2": int(x2),
                                "y2": int(y2),
                            }
                        )

                last_detections = detections
                last_labels_unique = sorted({item["label"] for item in detections})
                last_top_confidence = max(
                    (float(item["confidence"]) for item in detections),
                    default=0.0,
                )
                last_alert_text = format_alert_text(last_labels_unique)
                infer_timestamps.append(now)
                if len(infer_timestamps) >= 2:
                    detection_span = max(infer_timestamps[-1] - infer_timestamps[0], 1e-6)
                    detection_fps = (len(infer_timestamps) - 1) / detection_span
                else:
                    detection_fps = 0.0

                annotated = draw_detections(frame, last_detections)
                draw_status_panel(
                    annotated,
                    last_alert_text,
                    detection_fps,
                    last_top_confidence,
                )
                FRAME_STORE.update(annotated)

                if last_labels_unique and (now - last_snapshot_ts) >= SNAPSHOT_MIN_INTERVAL_SEC:
                    FRAME_STORE.update_snapshot(annotated)
                    last_snapshot_ts = now
                    snapshot_version += 1

                payload = build_payload(
                    labels=last_labels_unique,
                    detections=last_detections,
                    fps=detection_fps,
                    snapshot_version=snapshot_version,
                )
                state_signature = f"{payload['alert']}|{','.join(last_labels_unique)}"

                publish_interval = (
                    MQTT_ALERT_HEARTBEAT_SEC
                    if payload["alert"]
                    else MQTT_NO_ALERT_HEARTBEAT_SEC
                )
                should_publish = (
                    last_state_signature is None
                    or state_signature != last_state_signature
                    or (
                        publish_interval > 0
                        and (now - last_publish_ts) >= publish_interval
                    )
                )

                if should_publish:
                    payload_json = json.dumps(payload)
                    mqtt_client.publish(MQTT_TOPIC, payload_json, qos=1)
                    if LOG_MQTT_MESSAGES:
                        print(f"[MQTT] {payload_json}")
                    else:
                        print(
                            "[MQTT]",
                            payload["message"],
                            f"labels={payload['labels']}",
                            f"conf={payload['confidence']:.2f}",
                            f"fps={payload['fps']:.2f}",
                        )
                    last_publish_ts = now
                    last_state_signature = state_signature

                if SHOW_PREVIEW:
                    cv2.imshow("ESP32 Fire Detection", annotated)
                    if cv2.waitKey(1) == 27:
                        break
    finally:
        http_server.shutdown()
        stream_reader.stop()
        mqtt_client.loop_stop()
        mqtt_client.disconnect()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()