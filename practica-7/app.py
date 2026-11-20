import gradio as gr
from transformers import pipeline

# Crear el pipeline de clasificación de imágenes
clasificador_pipe = pipeline(
    "image-classification", model="google/mobilenet_v2_1.0_224"
)


def clasificar(imagen):
    if imagen is None:
        return {}

    # El pipeline devuelve una lista de diccionarios con 'label' y 'score'
    resultados = clasificador_pipe(imagen)

    # Devolver un diccionario {etiqueta: probabilidad} con las 3 más probables
    return {pred["label"]: pred["score"] for pred in resultados[:3]}


# Crear la interfaz de Gradio
demo = gr.Interface(
    fn=clasificar,
    inputs=gr.Image(type="pil", label="Cargar Imagen"),
    outputs=gr.Label(num_top_classes=3, label="Predicciones"),
    title="Clasificación de Imágenes con MobileNetV2",
)

if __name__ == "__main__":
    demo.launch()