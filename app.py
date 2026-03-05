"""
app.py
======
Clasificador de flores Iris — Interfaz gráfica con Tkinter
Requiere que el modelo haya sido generado con:  python train_model.py

Uso:
    python app.py
"""

import tkinter as tk
from tkinter import ttk, messagebox
import threading
import os
import sys

# ── Ajuste de path para importar utils desde cualquier directorio ────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from utils.validator import validar_todos, RANGOS
from utils.predictor import cargar_modelo, cargar_scaler, predecir


# ── Paleta de colores ────────────────────────────────────────────────────────
COLORES = {
    "fondo":       "#F0F4F8",
    "panel":       "#FFFFFF",
    "primario":    "#2E7D32",   # verde oscuro
    "primario_h":  "#1B5E20",   # hover
    "acento":      "#66BB6A",
    "texto":       "#1A1A2E",
    "subtexto":    "#5A6472",
    "error":       "#C62828",
    "borde":       "#DEE2E6",
    "setosa":      "#F48FB1",
    "versicolor":  "#81D4FA",
    "virginica":   "#A5D6A7",
}

# Colores de resultado por especie
COLOR_ESPECIE = {
    "Iris Setosa":     COLORES["setosa"],
    "Iris Versicolor": COLORES["versicolor"],
    "Iris Virginica":  COLORES["virginica"],
}


# ════════════════════════════════════════════════════════════════════════════
#  Clase principal de la aplicación
# ════════════════════════════════════════════════════════════════════════════
class IrisApp(tk.Tk):
    """Ventana principal de la aplicación clasificadora de Iris."""

    def __init__(self):
        super().__init__()

        # ── Configuración de ventana ─────────────────────────────────────────
        self.title("Clasificador de Flores Iris 🌸")
        self.resizable(False, False)
        self.configure(bg=COLORES["fondo"])
        self._centrar_ventana(520, 680)

        # ── Estado interno ───────────────────────────────────────────────────
        self.model         = None
        self.scaler_params = None
        self.cargando      = False

        # ── Construir UI ─────────────────────────────────────────────────────
        self._construir_ui()

        # El modelo se inyecta externamente desde main()
        pass

    # ── Helpers de ventana ───────────────────────────────────────────────────

    def _centrar_ventana(self, ancho: int, alto: int):
        """Centra la ventana en la pantalla."""
        self.update_idletasks()
        x = (self.winfo_screenwidth()  - ancho) // 2
        y = (self.winfo_screenheight() - alto)  // 2
        self.geometry(f"{ancho}x{alto}+{x}+{y}")

    # ── Construcción de la interfaz ──────────────────────────────────────────

    def _construir_ui(self):
        """Construye todos los widgets de la interfaz."""
        self._crear_header()
        self._crear_formulario()
        self._crear_boton_predecir()
        self._crear_panel_resultado()
        self._crear_footer()

    def _crear_header(self):
        """Encabezado con título e ícono."""
        frame = tk.Frame(self, bg=COLORES["primario"], pady=18)
        frame.pack(fill="x")

        tk.Label(
            frame, text="🌺  Clasificador de Flores Iris",
            font=("Helvetica", 18, "bold"),
            bg=COLORES["primario"], fg="white"
        ).pack()

        tk.Label(
            frame, text="Red neuronal entrenada con TensorFlow / Keras",
            font=("Helvetica", 9),
            bg=COLORES["primario"], fg="#C8E6C9"
        ).pack(pady=(2, 0))

    def _crear_formulario(self):
        """Sección de ingreso de datos con validación visual."""
        frame_outer = tk.Frame(self, bg=COLORES["fondo"], pady=16)
        frame_outer.pack(fill="x", padx=30)

        tk.Label(
            frame_outer, text="Ingresa las medidas de la flor (cm)",
            font=("Helvetica", 11, "bold"),
            bg=COLORES["fondo"], fg=COLORES["texto"]
        ).pack(anchor="w", pady=(0, 10))

        # Definición de campos: (etiqueta_visible, clave_interna)
        campos = [
            ("Sepal Length", "Sepal Length"),
            ("Sepal Width",  "Sepal Width"),
            ("Petal Length", "Petal Length"),
            ("Petal Width",  "Petal Width"),
        ]

        self.entradas = {}       # {clave: StringVar}
        self.labels_error = {}   # {clave: Label de error}

        for label_text, clave in campos:
            self._crear_campo(frame_outer, label_text, clave)

    def _crear_campo(self, parent, label_text: str, clave: str):
        """Crea un campo de entrada con etiqueta, rango y mensaje de error."""
        contenedor = tk.Frame(parent, bg=COLORES["fondo"])
        contenedor.pack(fill="x", pady=5)

        # Fila superior: etiqueta + rango permitido
        fila_top = tk.Frame(contenedor, bg=COLORES["fondo"])
        fila_top.pack(fill="x")

        min_v, max_v = RANGOS[clave]
        tk.Label(
            fila_top, text=label_text,
            font=("Helvetica", 10, "bold"),
            bg=COLORES["fondo"], fg=COLORES["texto"], width=14, anchor="w"
        ).pack(side="left")

        tk.Label(
            fila_top, text=f"Rango: {min_v} – {max_v} cm",
            font=("Helvetica", 8),
            bg=COLORES["fondo"], fg=COLORES["subtexto"]
        ).pack(side="right")

        # Entry
        var = tk.StringVar()
        self.entradas[clave] = var

        entry = tk.Entry(
            contenedor, textvariable=var,
            font=("Helvetica", 11),
            bd=0, relief="flat",
            highlightthickness=1,
            highlightbackground=COLORES["borde"],
            highlightcolor=COLORES["primario"],
            bg=COLORES["panel"], fg=COLORES["texto"],
            insertbackground=COLORES["texto"],
        )
        entry.pack(fill="x", ipady=6, pady=(3, 0))

        # Limpiar error al escribir
        var.trace_add("write", lambda *a, k=clave: self._limpiar_error(k))

        # Label de error (inicialmente invisible)
        lbl_err = tk.Label(
            contenedor, text="",
            font=("Helvetica", 8),
            bg=COLORES["fondo"], fg=COLORES["error"]
        )
        lbl_err.pack(anchor="w")
        self.labels_error[clave] = lbl_err

    def _crear_boton_predecir(self):
        """Botón principal de clasificación."""
        frame = tk.Frame(self, bg=COLORES["fondo"])
        frame.pack(fill="x", padx=30, pady=(8, 0))

        self.btn_predecir = tk.Button(
            frame,
            text="🔍  Clasificar Flor",
            font=("Helvetica", 12, "bold"),
            bg=COLORES["primario"], fg="white",
            activebackground=COLORES["primario_h"],
            activeforeground="white",
            bd=0, relief="flat", cursor="hand2",
            pady=10,
            command=self._on_predecir
        )
        self.btn_predecir.pack(fill="x")

        # Efecto hover
        self.btn_predecir.bind("<Enter>", lambda e: self.btn_predecir.config(bg=COLORES["primario_h"]))
        self.btn_predecir.bind("<Leave>", lambda e: self.btn_predecir.config(bg=COLORES["primario"]))

        # Botón limpiar
        tk.Button(
            frame,
            text="✖  Limpiar",
            font=("Helvetica", 9),
            bg=COLORES["fondo"], fg=COLORES["subtexto"],
            activebackground=COLORES["borde"],
            bd=0, relief="flat", cursor="hand2",
            pady=4,
            command=self._limpiar_formulario
        ).pack(fill="x", pady=(5, 0))

    def _crear_panel_resultado(self):
        """Panel donde se muestra el resultado de la predicción."""
        frame_outer = tk.Frame(self, bg=COLORES["fondo"], pady=10)
        frame_outer.pack(fill="x", padx=30)

        # Marco con borde
        self.frame_resultado = tk.LabelFrame(
            frame_outer, text=" Resultado ",
            font=("Helvetica", 9, "bold"),
            bg=COLORES["panel"],
            fg=COLORES["subtexto"],
            bd=1, relief="groove",
            padx=16, pady=12
        )
        self.frame_resultado.pack(fill="x")

        # Etiqueta principal (especie)
        self.lbl_especie = tk.Label(
            self.frame_resultado,
            text="—",
            font=("Helvetica", 20, "bold"),
            bg=COLORES["panel"],
            fg=COLORES["subtexto"]
        )
        self.lbl_especie.pack()

        # Confianza
        self.lbl_confianza = tk.Label(
            self.frame_resultado,
            text="",
            font=("Helvetica", 10),
            bg=COLORES["panel"],
            fg=COLORES["subtexto"]
        )
        self.lbl_confianza.pack()

        # Separador
        ttk.Separator(self.frame_resultado).pack(fill="x", pady=8)

        # Barras de probabilidad
        self.frame_barras = tk.Frame(self.frame_resultado, bg=COLORES["panel"])
        self.frame_barras.pack(fill="x")

        self._inicializar_barras()

    def _inicializar_barras(self):
        """Crea las barras de probabilidad (inicialmente en 0%)."""
        self.barras = {}  # {especie: (canvas_bar, label_pct)}

        especies_config = [
            ("Iris Setosa",     COLORES["setosa"]),
            ("Iris Versicolor", COLORES["versicolor"]),
            ("Iris Virginica",  COLORES["virginica"]),
        ]

        for especie, color in especies_config:
            fila = tk.Frame(self.frame_barras, bg=COLORES["panel"])
            fila.pack(fill="x", pady=3)

            tk.Label(
                fila, text=especie,
                font=("Helvetica", 9),
                bg=COLORES["panel"], fg=COLORES["texto"],
                width=16, anchor="w"
            ).pack(side="left")

            # Barra de fondo
            fondo = tk.Canvas(fila, height=16, bg=COLORES["borde"],
                              bd=0, highlightthickness=0, width=180)
            fondo.pack(side="left", padx=4)

            # Barra rellena (empieza en ancho 0)
            rect = fondo.create_rectangle(0, 0, 0, 16, fill=color, outline="")

            lbl_pct = tk.Label(
                fila, text="0%",
                font=("Helvetica", 9),
                bg=COLORES["panel"], fg=COLORES["subtexto"],
                width=6, anchor="w"
            )
            lbl_pct.pack(side="left")

            self.barras[especie] = (fondo, rect, lbl_pct)

    def _crear_footer(self):
        """Pie de página con estado de carga del modelo."""
        frame = tk.Frame(self, bg=COLORES["fondo"])
        frame.pack(fill="x", padx=30, pady=(0, 14))

        self.lbl_estado = tk.Label(
            frame,
            text="⏳ Cargando modelo...",
            font=("Helvetica", 8),
            bg=COLORES["fondo"], fg=COLORES["subtexto"]
        )
        self.lbl_estado.pack(anchor="w")

    # ── Lógica de carga del modelo ────────────────────────────────────────────

    def inyectar_modelo(self, model, scaler_params):
        """Recibe el modelo ya cargado e inicializa la app."""
        self.model         = model
        self.scaler_params = scaler_params
        self._modelo_cargado_ok()

    def _cargar_modelo_async(self):
        pass

    def _tarea_carga(self):
        pass

    def _modelo_cargado_ok(self):
        """Callback cuando el modelo cargó correctamente."""
        self.lbl_estado.config(
            text="✅  Modelo listo", fg=COLORES["primario"]
        )
        self.btn_predecir.config(state="normal")

    def _modelo_cargado_error(self, mensaje: str):
        """Callback cuando hubo un error al cargar el modelo."""
        self.lbl_estado.config(
            text=f"❌  Error: {mensaje[:80]}", fg=COLORES["error"]
        )
        messagebox.showerror(
            "Error al cargar el modelo",
            f"{mensaje}\n\nEjecuta primero:\n  python train_model.py"
        )

    # ── Lógica de predicción ─────────────────────────────────────────────────

    def _on_predecir(self):
        """Manejador del clic en 'Clasificar Flor'."""
        if self.model is None:
            messagebox.showwarning(
                "Modelo no disponible",
                "El modelo aún no está cargado. Espera un momento."
            )
            return

        # Recolectar valores del formulario
        valores = {k: v.get() for k, v in self.entradas.items()}

        # Validar
        try:
            features = validar_todos(valores)
        except ValueError as e:
            self._mostrar_error_campo(str(e))
            return

        # Limpiar errores previos
        self._limpiar_todos_errores()

        # Predecir
        try:
            resultado = predecir(self.model, self.scaler_params, features)
            self._mostrar_resultado(resultado)
        except Exception as e:
            messagebox.showerror("Error de predicción", str(e))

    def _mostrar_resultado(self, resultado: dict):
        """Actualiza el panel de resultado con los datos de la predicción."""
        especie   = resultado["especie"]
        emoji     = resultado["emoji"]
        confianza = resultado["confianza"]
        probs     = resultado["probabilidades"]

        # Color de fondo según especie
        color_fondo = COLOR_ESPECIE.get(especie, COLORES["panel"])
        self.frame_resultado.config(bg=color_fondo)

        # Etiqueta principal
        self.lbl_especie.config(
            text=f"{emoji}  {especie}",
            fg=COLORES["texto"],
            bg=color_fondo
        )
        self.lbl_confianza.config(
            text=f"Confianza: {confianza:.1f}%",
            fg=COLORES["primario"],
            bg=color_fondo
        )
        self.lbl_confianza.pack()

        # Actualizar barras de probabilidad
        ANCHO_MAX = 180
        for nombre, porcentaje in probs:
            fondo, rect, lbl_pct = self.barras[nombre]
            ancho_barra = int((porcentaje / 100) * ANCHO_MAX)
            fondo.coords(rect, 0, 0, ancho_barra, 16)
            lbl_pct.config(text=f"{porcentaje:.1f}%")

    # ── Manejo de errores visuales ───────────────────────────────────────────

    def _mostrar_error_campo(self, mensaje: str):
        """
        Muestra el mensaje de error debajo del campo correspondiente.
        Si el mensaje no menciona un campo específico, usa messagebox.
        """
        for clave in self.labels_error:
            if clave in mensaje:
                self.labels_error[clave].config(text=mensaje)
                return
        # Error genérico
        messagebox.showerror("Error de validación", mensaje)

    def _limpiar_error(self, clave: str):
        """Limpia el mensaje de error de un campo al escribir en él."""
        if clave in self.labels_error:
            self.labels_error[clave].config(text="")

    def _limpiar_todos_errores(self):
        """Limpia todos los mensajes de error."""
        for lbl in self.labels_error.values():
            lbl.config(text="")

    def _limpiar_formulario(self):
        """Resetea el formulario y el panel de resultado."""
        for var in self.entradas.values():
            var.set("")
        self._limpiar_todos_errores()

        # Resetear resultado
        self.lbl_especie.config(
            text="—", fg=COLORES["subtexto"],
            bg=COLORES["panel"]
        )
        self.lbl_confianza.config(text="", bg=COLORES["panel"])
        self.frame_resultado.config(bg=COLORES["panel"])

        # Resetear barras
        for fondo, rect, lbl_pct in self.barras.values():
            fondo.coords(rect, 0, 0, 0, 16)
            lbl_pct.config(text="0%")


# ── Punto de entrada ─────────────────────────────────────────────────────────
def main():
    """Función de entrada principal."""
    print("Cargando modelo, por favor espera...")
    try:
        model         = cargar_modelo()
        scaler_params = cargar_scaler()
        print("Modelo listo. Abriendo interfaz...")
    except Exception as e:
        print(f"ERROR al cargar el modelo: {e}")
        input("Presiona Enter para salir...")
        return

    app = IrisApp()
    app.inyectar_modelo(model, scaler_params)
    app.mainloop()


if __name__ == "__main__":
    main()
