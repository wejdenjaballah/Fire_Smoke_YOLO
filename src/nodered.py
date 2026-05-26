import cv2
import time
import json
import requests
import numpy as np
from datetime import datetime
from ultralytics import YOLO
import paho.mqtt.client as mqtt

# =========================
# CONFIG
# =========================
ESP32_IP = "192.168.1.22"
STREAM_URL = f"http://{ESP32_IP}:81/stream"

MQTT_BROKER = "127.0.0.1"
MQTT_PORT = 1883
MQTT_TOPIC = "esp32/alert"

MODEL_PATH = "models/best.pt"
TARGETS = ["fire", "smoke"]

# =========================
# MQTT
# =========================
def on_connect(client, userdata, flags, reason_code, properties=None):
    if reason_code == 0:
        print("[MQTT] Connected")
    else:
        print(f"[MQTT] Connection failed, code={reason_code}")

def on_disconnect(client, userdata, flags, reason_code, properties=None):
    print("[MQTT] Disconnected")

mqtt_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
mqtt_client.on_connect = on_connect
mqtt_client.on_disconnect = on_disconnect
mqtt_client.connect(MQTT_BROKER, MQTT_PORT, 60)
mqtt_client.loop_start()

# =========================
# MODEL
# =========================
print("[INFO] Loading model...")
model = YOLO(MODEL_PATH)

# =========================
# STREAM CONNECT
# =========================
def connect_stream():
    while True:
        try:
            print("[INFO] Connecting to ESP32 stream...")
            stream = requests.get(STREAM_URL, stream=True, timeout=10)

            if stream.status_code == 200:
                print("[INFO] Stream connected")
                return stream
            else:
                print(f"[WARN] Bad status code: {stream.status_code}")
                time.sleep(2)

        except Exception as e:
            print(f"[WARN] Connection failed: {e}")
            time.sleep(2)

stream = connect_stream()

# =========================
# MAIN LOOP
# =========================
buffer = b''
last_time = time.time()

# Etat آخر message تبعث
last_state = None          # "ALERT" ou "NO ALERT"
last_labels = None         # مثلا ("fire",) ou ("fire","smoke")

while True:
    try:
        for chunk in stream.iter_content(chunk_size=4096):
            buffer += chunk

            start = buffer.find(b'\xff\xd8')
            end = buffer.find(b'\xff\xd9')

            if start != -1 and end != -1:
                jpg = buffer[start:end+2]
                buffer = buffer[end+2:]

                img = np.frombuffer(jpg, dtype=np.uint8)
                if img.size == 0:
                    continue

                frame = cv2.imdecode(img, cv2.IMREAD_COLOR)
                if frame is None:
                    continue

                # YOLO detection
                results = model.predict(
                    frame,
                    imgsz=256,
                    conf=0.4,
                    device="cpu",
                    verbose=False
                )

                r = results[0]
                annotated = r.plot().copy()

                detected = []

                if r.boxes is not None:
                    for box in r.boxes:
                        cls = int(box.cls.item())
                        label = model.names[cls].lower()

                        if label in TARGETS:
                            detected.append(label)

                labels_unique = sorted(list(set(detected)))
                now_dt = datetime.now()

                # =========================
                # ALERT / NO ALERT LOGIC
                # =========================
                if labels_unique:
                    current_state = "ALERT"
                    current_labels = tuple(labels_unique)
                    alert_value = 1
                    alert_message = "ALERT: " + ",".join(labels_unique).upper()

                    
                    if last_state != current_state or last_labels != current_labels:
                        payload = {
                            "date": now_dt.strftime("%Y-%m-%d"),
                            "time": now_dt.strftime("%H:%M:%S"),
                            "alert": alert_value,
                            "labels": labels_unique,
                            "message": alert_message
                        }

                        payload_json = json.dumps(payload)
                        mqtt_client.publish(MQTT_TOPIC, payload_json)
                        print(f"[MQTT] {payload_json}")

                        last_state = current_state
                        last_labels = current_labels

                else:
                    current_state = "NO ALERT"
                    alert_value = 0
                    alert_message = "NO ALERT"

                    if last_state != current_state:
                        payload = {
                            "date": now_dt.strftime("%Y-%m-%d"),
                            "time": now_dt.strftime("%H:%M:%S"),
                            "alert": alert_value,
                            "labels": [],
                            "message": alert_message
                        }

                        payload_json = json.dumps(payload)
                        mqtt_client.publish(MQTT_TOPIC, payload_json)
                        print(f"[MQTT] {payload_json}")

                        last_state = current_state
                        last_labels = None

                # =========================
                # FPS
                # =========================
                now = time.time()
                fps = 1 / (now - last_time) if now != last_time else 0
                last_time = now

                # =========================
                # Local preview
                # =========================
                cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 70), (20, 20, 20), -1)

                cv2.putText(
                    annotated,
                    alert_message,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255) if alert_value == 1 else (0, 255, 0),
                    2
                )

                cv2.putText(
                    annotated,
                    f"FPS: {fps:.1f}",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )

                cv2.imshow("ESP32 Fire Detection", annotated)

                if cv2.waitKey(1) == 27:
                    mqtt_client.loop_stop()
                    mqtt_client.disconnect()
                    cv2.destroyAllWindows()
                    exit()

    except Exception as e:
        print(f"[WARN] Stream lost: {e}")
        print("[INFO] Reconnecting stream...")
        stream = connect_stream()