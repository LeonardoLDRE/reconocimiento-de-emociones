import tensorflow as tf
from tensorflow.keras.models import load_model

# === Ruta del modelo ===
ruta_modelo = "/home/leonardo/Documentos/proyecto_reconocimiento_emociones/scripts/modelo_emociones_dashboard.h5"  # cambia por el tuyo

# === Cargar el modelo ===
print(f"Cargando modelo desde: {ruta_modelo}")
modelo = load_model(ruta_modelo)

# === Resumen general ===
print("\n📄 RESUMEN DEL MODELO:")
modelo.summary()

# === Información general ===
print("\n📊 INFORMACIÓN GENERAL:")
print(f"Tipo de modelo: {type(modelo)}")
print(f"Número total de parámetros: {modelo.count_params()}")
print(f"Capas totales: {len(modelo.layers)}")

# === Forma de entrada y salida ===
print("\n🧩 FORMAS DE ENTRADA Y SALIDA:")
for i, layer in enumerate(modelo.layers):
    try:
        print(f"Capa {i+1}: {layer.name}")
        print(f"  Tipo: {layer.__class__.__name__}")
        print(f"  Input shape: {layer.input_shape}")
        print(f"  Output shape: {layer.output_shape}")
        print(f"  Activación: {getattr(layer, 'activation', None)}")
    except Exception as e:
        print(f"  (No se pudo obtener información: {e})")

# === Estructura detallada en JSON ===
print("\n🧾 ARQUITECTURA DEL MODELO EN JSON:")
json_model = modelo.to_json()
print(json_model[:1000] + "..." if len(json_model) > 1000 else json_model)

# === Verificar compilación ===
print("\n⚙️ ESTADO DE COMPILACIÓN:")
if modelo.optimizer:
    print(f"Optimizador: {modelo.optimizer.get_config()['name']}")
    print(f"Función de pérdida: {modelo.loss}")
    print(f"Métricas: {modelo.metrics_names}")
else:
    print("El modelo no está compilado.")

# === Guardar resumen en archivo de texto ===
with open("resumen_modelo.txt", "w") as f:
    modelo.summary(print_fn=lambda x: f.write(x + "\n"))
    f.write("\n--- Fin del resumen ---\n")

print("\n✅ Análisis completado. Se guardó el resumen en 'resumen_modelo.txt'")
