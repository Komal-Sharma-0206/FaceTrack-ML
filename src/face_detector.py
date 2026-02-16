import cv2
from mtcnn import MTCNN
import numpy as np

detector = MTCNN()

def detect_face(image, margin=0.2):
    detections = detector.detect_faces(image)
    if len(detections) == 0:
        return None

    x, y, w, h = detections[0]['box']
    m = int(margin * w)

    x1 = max(0, x - m)
    y1 = max(0, y - m)
    x2 = min(image.shape[1], x + w + m)
    y2 = min(image.shape[0], y + h + m)

    face = image[y1:y2, x1:x2]
    face = cv2.resize(face, (160, 160))
    return face
