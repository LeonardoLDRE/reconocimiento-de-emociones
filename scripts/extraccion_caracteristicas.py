import cv2
import mediapipe as mp
import numpy as np
import os
import pickle

# Inicializar MediaPipe FaceMesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1)

# Directorio del dataset
dataset_path = "../dataset/train"
emotions = ["feliz", "triste"]

X = []  # Características
y = []  # Etiquetas

# Procesar cada imagen del dataset
for emotion in emotions:
    emotion_path = os.path.join(dataset_path, emotion)
    for img_name in os.listdir(emotion_path):
        img_path = os.path.join(emotion_path, img_name)
        img = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        results = face_mesh.process(img_rgb)
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                landmarks = []
                for landmark in face_landmarks.landmark:
                    landmarks.append(landmark.x)
                    landmarks.append(landmark.y)
                    landmarks.append(landmark.z)
                
                X.append(landmarks)
                y.append(emotion)

# Guardar datos procesados
with open("face_mesh_features.pkl", "wb") as f:
    pickle.dump((X, y), f)

print("Extracción de características completada y guardada.")
