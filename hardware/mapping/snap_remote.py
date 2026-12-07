# Runs ON A (gosim python, via stdin): grab one frame from the head camera (index 0) -> /tmp/mapA/snap.jpg
import cv2, time
cap = cv2.VideoCapture(0)
for _ in range(8): ok, f = cap.read(); time.sleep(0.05)
cap.release()
print(ok and cv2.imwrite("/tmp/mapA/snap.jpg", f))
