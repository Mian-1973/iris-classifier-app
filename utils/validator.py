"""
utils/validator.py
==================
Funciones de validación para las entradas del usuario.
"""

# Rangos biológicamente razonables para flores Iris (en cm)
RANGOS = {
    "Sepal Length": (4.0, 8.0),
    "Sepal Width":  (2.0, 4.5),
    "Petal Length": (1.0, 7.0),
    "Petal Width":  (0.1, 2.6),
}


def validar_campo(nombre: str, valor_texto: str) -> float:
    """
    Valida un campo de entrada individual.

    Args:
        nombre:      Nombre del campo (ej. "Sepal Length").
        valor_texto: Texto ingresado por el usuario.

    Returns:
        El valor numérico como float si es válido.

    Raises:
        ValueError: Con un mensaje descriptivo si la validación falla.
    """
    # ── Verificar que no esté vacío ──────────────────────────────────────────
    if not valor_texto.strip():
        raise ValueError(f"El campo '{nombre}' está vacío.")

    # ── Verificar que sea un número ──────────────────────────────────────────
    try:
        valor = float(valor_texto.replace(",", "."))
    except ValueError:
        raise ValueError(
            f"'{nombre}' debe ser un número (ej. 5.1). "
            f"Se recibió: '{valor_texto}'"
        )

    # ── Verificar rango ──────────────────────────────────────────────────────
    min_val, max_val = RANGOS[nombre]
    if not (min_val <= valor <= max_val):
        raise ValueError(
            f"'{nombre}' debe estar entre {min_val} y {max_val} cm. "
            f"Se recibió: {valor}"
        )

    return valor


def validar_todos(valores: dict) -> list:
    """
    Valida todos los campos del formulario.

    Args:
        valores: Diccionario {nombre_campo: texto_ingresado}.

    Returns:
        Lista de floats [sepal_length, sepal_width, petal_length, petal_width].

    Raises:
        ValueError: Con mensaje del primer campo inválido encontrado.
    """
    resultado = []
    for nombre, texto in valores.items():
        resultado.append(validar_campo(nombre, texto))
    return resultado
