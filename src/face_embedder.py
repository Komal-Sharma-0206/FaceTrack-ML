from keras_facenet import FaceNet
import numpy as np

embedder = FaceNet()

def get_embedding(face):
    face = face.astype("float32")
    embedding = embedder.embeddings([face])[0]
    return embedding
