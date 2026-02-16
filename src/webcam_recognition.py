import cv2
from src.recognizer import recognize

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    temp_path = "temp.jpg"
    cv2.imwrite(temp_path, frame)

    name, dist = recognize(temp_path)
    label = f"{name}"

    cv2.putText(frame, label, (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
