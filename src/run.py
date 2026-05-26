import cv2
import time
import requests
import numpy as np
from ultralytics import YOLO

ESP32_IP = "192.168.1.22"
STREAM_URL = f"http://{ESP32_IP}:81/stream"

print("[INFO] Loading model...")
# model = YOLO("models/best.pt")
model = YOLO("models/best_nano_111")


targets = ["fire","smoke"]

def connect_stream():

    while True:

        try:

            print("[INFO] Connecting to ESP32 stream...")
            stream = requests.get(STREAM_URL, stream=True, timeout=10)

            if stream.status_code == 200:
                print("[INFO] Stream connected")
                return stream

        except:
            print("[WARN] Connection failed, retrying...")
            time.sleep(2)

stream = connect_stream()

buffer = b''
last_time = time.time()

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

                # YOLO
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

                        if label in targets:
                            detected.append(label)

                if detected:
                    alert = "ALERT: " + ",".join(set(detected)).upper()
                else:
                    alert = "NO ALERT"

                now = time.time()
                fps = 1/(now-last_time)
                last_time = now

                cv2.rectangle(annotated,(0,0),(annotated.shape[1],70),(20,20,20),-1)

                cv2.putText(
                    annotated,
                    alert,
                    (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0,0,255),
                    2
                )

                cv2.putText(
                    annotated,
                    f"FPS: {fps:.1f}",
                    (10,60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255,255,255),
                    2
                )

                cv2.imshow("ESP32 Fire Detection", annotated)

                if cv2.waitKey(1) == 27:
                    exit()

    except:

        print("[WARN] Stream lost, reconnecting...")
        stream = connect_stream()