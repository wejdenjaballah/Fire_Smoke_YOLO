import cv2

url = "http://192.168.1.22:81/stream"

cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)

while True:

    ret, frame = cap.read()

    if not ret:
        print("Frame error")
        break

    cv2.imshow("ESP32", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()