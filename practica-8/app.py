import os
import time
from pathlib import Path
import gradio as gr
import spaces
from transformers import pipeline

# En un Space con ZeroGPU, Hugging Face define SPACES_ZERO_GPU: el modelo va a la GPU.
# En tu computadora esa variable no existe: el modelo se queda en la CPU.
DISPOSITIVO = "cuda" if os.getenv("SPACES_ZERO_GPU") else "cpu"

clasificador = pipeline(
    "image-classification",
    model="google/mobilenet_v2_1.0_224",
    device=DISPOSITIVO,
)


@spaces.GPU
def clasificar(imagen):
    if imagen is None:
        return {}, "0.00 s"

    inicio = time.perf_counter()
    resultados = clasificador(imagen, top_k=3)
    segundos = time.perf_counter() - inicio

    etiquetas = {r["label"]: r["score"] for r in resultados}
    return etiquetas, f"{segundos:.2f} s"


# Obtener la lista de imágenes de la carpeta 'ejemplos/'
carpeta_ejemplos = Path("ejemplos")
ejemplos = []
if carpeta_ejemplos.exists():
    ejemplos = sorted(
        str(p)
        for p in carpeta_ejemplos.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )

demo = gr.Interface(
    fn=clasificar,
    inputs=gr.Image(type="pil", label="Cargar Imagen"),
    outputs=[
        gr.Label(num_top_classes=3, label="Predicciones"),
        gr.Textbox(label="Tiempo de inferencia"),
    ],
    title="¿Qué hay en la foto?",
    description=(
        "Esta aplicación utiliza el modelo <code>google/mobilenet_v2_1.0_224</code>"
        " para clasificar imágenes."
    ),
    examples=ejemplos if ejemplos else None,
    cache_examples=False,
)

if __name__ == "__main__":
    demo.launch()