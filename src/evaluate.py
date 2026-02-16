import os
import time
import cv2
import numpy as np
import pickle
from scipy.spatial.distance import cosine
from sklearn.metrics import accuracy_score

from src.face_detector import detect_face
from src.face_embedder import get_embedding
from src.config import EMBEDDING_PATH, DISTANCE_THRESHOLD


# =========================
# Load trained embeddings
# =========================
with open(EMBEDDING_PATH, "rb") as f:
    database = pickle.load(f)


# =========================
# Recognition with timing
# =========================
def recognize_with_timing(image_path):
    image = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)

    # Detection
    t0 = time.time()
    face = detect_face(image)
    t_det = time.time() - t0

    if face is None:
        return "NoFace", t_det, 0.0, 0.0

    # Embedding
    t1 = time.time()
    emb = get_embedding(face)
    t_emb = time.time() - t1

    # Matching
    t2 = time.time()
    min_dist = 1.0
    identity = "Unknown"

    for name, db_emb in database.items():
        dist = cosine(emb, db_emb)
        if dist < min_dist:
            min_dist = dist
            identity = name

    t_match = time.time() - t2

    if min_dist > DISTANCE_THRESHOLD:
        identity = "Unknown"

    return identity, t_det, t_emb, t_match


# =========================
# Evaluation Loop
# =========================
y_true, y_pred = [], []

det_times = []
emb_times = []
match_times = []
latencies = []
fps_list = []

test_dir = "data/test"

pipeline_start = time.time()

for label in os.listdir(test_dir):
    person_dir = os.path.join(test_dir, label)

    for img_name in os.listdir(person_dir):
        img_path = os.path.join(person_dir, img_name)

        frame_start = time.time()

        pred, t_det, t_emb, t_match = recognize_with_timing(img_path)

        frame_time = time.time() - frame_start

        fps = 1.0 / frame_time if frame_time > 0 else 0.0

        y_true.append(label)
        y_pred.append(pred)

        det_times.append(t_det)
        emb_times.append(t_emb)
        match_times.append(t_match)
        latencies.append(t_det + t_emb + t_match)
        fps_list.append(fps)

pipeline_end = time.time()

# =========================
# Metric Calculations
# =========================
accuracy = accuracy_score(y_true, y_pred) * 100.0

avg_det_ms = np.mean(det_times) * 1000
avg_emb_ms = np.mean(emb_times) * 1000
avg_match_ms = np.mean(match_times) * 1000

avg_latency_ms = np.mean(latencies) * 1000
total_pipeline_ms = (pipeline_end - pipeline_start) * 1000

avg_fps = np.mean(fps_list)
throughput = len(fps_list) / (total_pipeline_ms / 1000)


# =========================
# Final Output (With Units)
# =========================
print("\n========== MODEL PERFORMANCE REPORT ==========\n")

print(f"Accuracy                 : {accuracy:.2f} %")
print(f"Avg FPS                  : {avg_fps:.2f} frames/sec")
print(f"Throughput               : {throughput:.2f} frames/sec")
print(f"Avg Latency              : {avg_latency_ms:.2f} ms")
print()
print(f"Avg Detection Time       : {avg_det_ms:.2f} ms")
print(f"Avg Embedding Time       : {avg_emb_ms:.2f} ms")
print(f"Avg Matching Time        : {avg_match_ms:.2f} ms")
print()
print(f"Total Pipeline Time      : {total_pipeline_ms:.2f} ms")

print("\n=============================================\n")
