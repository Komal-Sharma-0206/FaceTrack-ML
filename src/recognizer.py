import pickle
import cv2
import numpy as np
from scipy.spatial.distance import cosine
from src.face_detector import detect_face
from src.face_embedder import get_embedding
from src.config import EMBEDDING_PATH, DISTANCE_THRESHOLD

with open(EMBEDDING_PATH, "rb") as f:
    database = pickle.load(f)

def recognize(image_path):
    image = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)
    face = detect_face(image)

    if face is None:
        return "No Face", None

    emb = get_embedding(face)

    min_dist = 1.0
    identity = "Unknown"

    for name, db_emb in database.items():
        dist = cosine(emb, db_emb)
        if dist < min_dist:
            min_dist = dist
            identity = name

    if min_dist > DISTANCE_THRESHOLD:
        identity = "Unknown"

    return identity, min_dist

