import os
import time
import gradio as gr
from transformers import pipeline

# Crear el pipeline de clasificación de imágenes
clasificador_pipe = pipeline(
    "image-classification", model="google/mobilenet_v2_1.0_224"
)


def clasificar(imagen):
    if imagen is None:
        return {}, "0.00 s"

    inicio = time.time()
    resultados = clasificador_pipe(imagen)
    fin = time.time()

    tiempo_transcurrido = fin - inicio
    tiempo_fmt = f"{tiempo_transcurrido:.2f} s"

    top3 = {pred["label"]: pred["score"] for pred in resultados[:3]}
    return top3, tiempo_fmt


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
    gr.HTML(
        "<p style='text-align: center;'>Esta aplicación utiliza el modelo"
        " <code>google/mobilenet_v2_1.0_224</code> para clasificar"
        " imágenes.</p>"
    )

    with gr.Row():
        with gr.Column():
            input_img = gr.Image(type="pil", label="Cargar Imagen")
            btn = gr.Button("Clasificar")
        with gr.Column():
            output_label = gr.Label(num_top_classes=3, label="Predicciones")
            output_time = gr.Textbox(
                label="Tiempo de inferencia",
                interactive=False,
                placeholder="0.00 s",
            )

    btn.click(
        fn=clasificar,
        inputs=input_img,
        outputs=[output_label, output_time],
    )

    # Componente de ejemplos para probar con un clic
    if ejemplos:
        gr.Examples(
            examples=ejemplos,
            inputs=input_img,
            outputs=[output_label, output_time],
            fn=clasificar,
            cache_examples=False,
        )

if __name__ == "__main__":
    demo.launch(share=True)
