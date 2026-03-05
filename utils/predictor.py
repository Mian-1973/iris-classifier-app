"""
utils/predictor.py
==================
Carga el modelo entrenado y expone la función de predicción.
"""

import os
import json
import numpy as np

# Ruta absoluta a la carpeta 'model' relativa a este archivo
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUTA_MODELO = os.path.join(BASE_DIR, "model", "modelo_iris.h5")
RUTA_SCALER = os.path.join(BASE_DIR, "model", "scaler_params.json")

# Mapeo índice → nombre de especie
ESPECIES = ["Iris Setosa", "Iris Versicolor", "Iris Virginica"]

EMOJIS = {
    "Iris Setosa":     "🌸",
    "Iris Versicolor": "🌺",
    "Iris Virginica":  "🌷",
}


def cargar_modelo(ruta: str = RUTA_MODELO):
    """Carga el modelo Keras desde un archivo .h5"""
    print(f"[DEBUG] Buscando modelo en: {ruta}")
    print(f"[DEBUG] ¿Existe el archivo? {os.path.exists(ruta)}")

    if not os.path.exists(ruta):
        raise FileNotFoundError(
            f"No se encontró el modelo en:\n{ruta}\n\n"
            "Asegúrate de que 'modelo_iris.h5' esté dentro de la carpeta 'model'."
        )
    try:
        import tensorflow as tf
        print("[DEBUG] TensorFlow importado OK, cargando modelo...")
        model = tf.keras.models.load_model(ruta)
        print("[DEBUG] Modelo cargado exitosamente.")
        return model
    except ImportError as e:
        raise RuntimeError(f"TensorFlow no está instalado: {e}")
    except Exception as e:
        raise RuntimeError(f"Error al cargar el modelo: {e}")


def cargar_scaler(ruta: str = RUTA_SCALER):
    """Retorna None si el scaler no existe."""
    if not os.path.exists(ruta):
        print(f"[DEBUG] Scaler no encontrado en {ruta}, se usarán valores crudos.")
        return None
    with open(ruta, "r") as f:
        return json.load(f)


def normalizar(features: list, scaler_params) -> np.ndarray:
    x = np.array(features, dtype=np.float32)
    if scaler_params is not None:
        mean  = np.array(scaler_params["mean"],  dtype=np.float32)
        scale = np.array(scaler_params["scale"], dtype=np.float32)
        x = (x - mean) / scale
    return x.reshape(1, -1)


def predecir(model, scaler_params, features: list) -> dict:
    x_input = normalizar(features, scaler_params)
    probs   = model.predict(x_input, verbose=0)[0]

    indice  = int(np.argmax(probs))
    especie = ESPECIES[indice]

    probabilidades = [
        (ESPECIES[i], round(float(probs[i]) * 100, 2))
        for i in range(3)
    ]

    return {
        "especie":        especie,
        "emoji":          EMOJIS[especie],
        "confianza":      round(float(probs[indice]) * 100, 2),
        "probabilidades": probabilidades,
    }
