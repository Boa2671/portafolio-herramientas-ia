import gradio as gr
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# 1. Cargar modelo de visión (MobileNetV2)
vision_model_name = "google/mobilenet_v2_1.0_224"
image_processor = AutoImageProcessor.from_pretrained(vision_model_name)
vision_model = AutoModelForImageClassification.from_pretrained(vision_model_name)

# 2. Cargar modelo de traducción (Helsinki-NLP/opus-mt-en-es)
translation_model_name = "Helsinki-NLP/opus-mt-en-es"
translator_tokenizer = AutoTokenizer.from_pretrained(translation_model_name)
translator_model = AutoModelForSeq2SeqLM.from_pretrained(translation_model_name)

def traducir_texto(texto_ingles: str) -> str:
    """Traduce un texto en inglés a español usando Helsinki-NLP."""
    inputs = translator_tokenizer(texto_ingles, return_tensors="pt", padding=True)
    with torch.no_grad():
        outputs = translator_model.generate(**inputs)
    traduccion = translator_tokenizer.decode(outputs[0], skip_special_tokens=True)
    return traduccion

def clasificar_y_traducir(imagen):
    if imagen is None:
        return None, "", ""
    
    # Preprocesamiento de la imagen
    inputs = image_processor(imagen, return_tensors="pt")
    with torch.no_grad():
        logits = vision_model(**inputs).logits
    
    # Obtener probabilidades (Top 5)
    probs = torch.nn.functional.softmax(logits[0], dim=-1)
    top5_prob, top5_indices = torch.topk(probs, 5)
    
    # Formatear resultados para gr.Label
    resultados_en = {}
    for prob, idx in zip(top5_prob, top5_indices):
        label = vision_model.config.id2label[idx.item()]
        resultados_en[label] = float(prob)
    
    # Etiqueta principal (Top 1)
    top1_label_en = vision_model.config.id2label[top5_indices[0].item()]
    
    # Traducción de la etiqueta principal
    top1_label_es = traducir_texto(top1_label_en)
    
    return resultados_en, top1_label_en, top1_label_es

# Interfaz gráfica con Gradio Blocks
with gr.Blocks(title="Clasificación y Traducción - Parcial III") as demo:
    gr.Markdown("# Clasificador de Imágenes con Traducción en Tiempo Real")
    gr.Markdown("Sube una imagen para obtener la predicción original en inglés y su traducción al español.")
    
    with gr.Row():
        with gr.Column():
            input_img = gr.Image(type="pil", label="Cargar Imagen")
            btn_submit = gr.Button("Clasificar y Traducir", variant="primary")
        
        with gr.Column():
            output_label_top = gr.Label(num_top_classes=5, label="Top 5 Predicciones (Inglés)")
            output_text_en = gr.Textbox(label="Etiqueta Top 1 (Inglés)")
            output_text_es = gr.Textbox(label="Etiqueta Traducida (Español)")
            
    btn_submit.click(
        fn=clasificar_y_traducir,
        inputs=[input_img],
        outputs=[output_label_top, output_text_en, output_text_es]
    )

if __name__ == "__main__":
    demo.launch()