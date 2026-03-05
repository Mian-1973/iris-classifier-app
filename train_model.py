"""
train_model.py
==============
Script para entrenar y guardar el modelo de clasificación de flores Iris.
Ejecutar ANTES de app.py para generar el archivo modelo_iris.h5

Uso:
    python train_model.py
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import json
import os


def cargar_datos():
    """Carga y prepara el dataset Iris."""
    iris = load_iris()
    X = iris.data          # (150, 4) — las 4 características
    y = iris.target        # etiquetas 0, 1, 2
    return X, y


def preprocesar(X_train, X_test):
    """
    Normaliza las características con StandardScaler.
    Retorna los datos transformados y el scaler ajustado.
    """
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)
    return X_train_sc, X_test_sc, scaler


def guardar_scaler(scaler, ruta="model/scaler_params.json"):
    """
    Guarda los parámetros del scaler (media y std) en JSON
    para poder reutilizarlos en la aplicación sin depender de pickle.
    """
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    params = {
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist()
    }
    with open(ruta, "w") as f:
        json.dump(params, f, indent=2)
    print(f"  Parámetros del scaler guardados en: {ruta}")


def construir_modelo():
    """
    Construye la arquitectura de la red neuronal.
    Entrada: 4 características
    Salida: 3 clases (softmax)
    """
    import tensorflow as tf
    from tensorflow.keras import layers, models

    model = models.Sequential([
        layers.Input(shape=(4,)),
        layers.Dense(16, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(16, activation="relu"),
        layers.Dense(3,  activation="softmax")   # 3 especies
    ], name="iris_classifier")

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def entrenar(model, X_train, y_train, X_val, y_val, epochs=100):
    """Entrena el modelo y retorna el historial."""
    import tensorflow as tf

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=15, restore_best_weights=True
        )
    ]
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=16,
        callbacks=callbacks,
        verbose=0
    )
    return history


def evaluar(model, X_test, y_test):
    """Imprime la precisión del modelo en el conjunto de prueba."""
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"  Precisión en test: {acc * 100:.2f}%  |  Pérdida: {loss:.4f}")


def guardar_modelo(model, ruta="model/modelo_iris.h5"):
    """Guarda el modelo entrenado en formato HDF5."""
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    model.save(ruta)
    print(f"  Modelo guardado en: {ruta}")


# ── Ejecución principal ──────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("  Entrenamiento del clasificador Iris")
    print("=" * 50)

    # 1. Datos
    print("\n[1/5] Cargando dataset Iris...")
    X, y = cargar_datos()

    # 2. Split
    print("[2/5] Dividiendo en train / test...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3. Normalización
    print("[3/5] Normalizando características...")
    X_train_sc, X_test_sc, scaler = preprocesar(X_train, X_test)
    guardar_scaler(scaler)

    # 4. Modelo
    print("[4/5] Construyendo y entrenando el modelo...")
    model = construir_modelo()
    entrenar(model, X_train_sc, y_train, X_test_sc, y_test)
    evaluar(model, X_test_sc, y_test)

    # 5. Guardar
    print("[5/5] Guardando modelo...")
    guardar_modelo(model)

    print("\n✅  Listo. Ahora puedes ejecutar:  python app.py")
    print("=" * 50)
