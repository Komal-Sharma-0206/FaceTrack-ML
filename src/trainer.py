import os
import cv2
import pickle
import numpy as np
from tqdm import tqdm
from src.face_detector import detect_face
from src.face_embedder import get_embedding
from src.config import EMBEDDING_PATH

def train(data_dir="data/train"):
    embeddings = {}

    for person in os.listdir(data_dir):
        person_path = os.path.join(data_dir, person)
        vectors = []

        for img_name in os.listdir(person_path):
            img_path = os.path.join(person_path, img_name)
            image = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)

            face = detect_face(image)
            if face is None:
                continue

            vectors.append(get_embedding(face))

        embeddings[person] = np.mean(vectors, axis=0)

    with open(EMBEDDING_PATH, "wb") as f:
        pickle.dump(embeddings, f)

    print("✅ Training complete. Embeddings saved.")

if __name__ == "__main__":
    train()
