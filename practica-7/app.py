import os
import gradio as gr
from transformers import pipeline

# Crear el pipeline de clasificación de imágenes
clasificador_pipe = pipeline(
    "image-classification", model="google/mobilenet_v2_1.0_224"
)


def clasificar(imagen):
    if imagen is None:
        return {}

    # Obtener predicciones y filtrar las 3 más probables
    resultados = clasificador_pipe(imagen)
    return {pred["label"]: pred["score"] for pred in resultados[:3]}


# Obtener la lista de imágenes de la carpeta 'ejemplos/'
carpeta_ejemplos = "ejemplos"
ejemplos = []
if os.path.exists(carpeta_ejemplos):
    ejemplos = [
        os.path.join(carpeta_ejemplos, f)
        for f in os.listdir(carpeta_ejemplos)
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
    ]

# Construir la interfaz con gr.Blocks
with gr.Blocks() as demo:
    gr.HTML("<h1 style='text-align: center;'>¿Qué hay en la foto?</h1>")
    gr.Markdown(
        "Esta aplicación utiliza el modelo `google/mobilenet_v2_1.0_224` para"
        " clasificar imágenes.",
        elem_classes="text-center",
    )

    with gr.Row():
        with gr.Column():
            input_img = gr.Image(type="pil", label="Cargar Imagen")
            btn = gr.Button("Clasificar")
        with gr.Column():
            output_label = gr.Label(num_top_classes=3, label="Predicciones")

    btn.click(fn=clasificar, inputs=input_img, outputs=output_label)

    # Componente de ejemplos para probar con un clic
    if ejemplos:
        gr.Examples(
            examples=ejemplos, inputs=input_img, fn=clasificar, outputs=output_label
        )

if __name__ == "__main__":
    demo.launch()