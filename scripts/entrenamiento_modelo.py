import pickle
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np
import os

# Crear carpeta "models" si no existe
os.makedirs("models", exist_ok=True)


# Cargar características extraídas
with open("face_mesh_features.pkl", "rb") as f:
    X, y = pickle.load(f)
    

# Convertir a arrays de n umpy
X = np.array(X)
y = np.array(y)

# Dividir los datos en entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Crear y entrenar el modelo SVM
clf = SVC(kernel="linear")
clf.fit(X_train, y_train)

# Evaluar el modelo
y_pred = clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Precisión del modelo: {accuracy:.2f}")

# Guardar el modelo entrenado
with open("models/emotion_classifier.pkl", "wb") as f:
    pickle.dump(clf, f)

print("Modelo guardado correctamente.")
