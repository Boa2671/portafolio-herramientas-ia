# Punto Extra Parcial III - Opción B: Dos Modelos en una App

Este proyecto extiende la aplicación desarrollada en la Práctica 7 integrando un segundo modelo de Inteligencia Artificial para procesamiento de lenguaje natural (`Helsinki-NLP/opus-mt-en-es`). El objetivo principal es traducir automáticamente en tiempo real la etiqueta con mayor probabilidad (Top 1) emitida por el clasificador de imágenes (`google/mobilenet_v2_1.0_224`) del inglés al español.

## Modelos Utilizados

| Modelo | Identificador Hugging Face | Tarea / Función | Licencia |
|---|---|---|---|
| MobileNetV2 | `google/mobilenet_v2_1.0_224` | Clasificación de imágenes (Computer Vision) | Apache 2.0 |
| Opus-MT EN-ES | `Helsinki-NLP/opus-mt-en-es` | Traducción automática (Seq2Seq NLP) | CC-BY-4.0 |

---

## Análisis de Traducciones Literales y Errores de Contexto

Al traducir términos técnicos del conjunto de datos ImageNet de forma aislada sin contexto adicional, el modelo de traducción automática puede presentar imprecisiones o traducciones demasiado literales:

1. **`tiger cat` $\rightarrow$ `tigre gato`**
   * **Análisis:** El modelo traduce cada sustantivo de manera independiente en lugar de reconocer el término compuesto. En español, la forma correcta para esta clase de ImageNet es *gato atigrado* o *gato tabby*.

2. **`envelope` $\rightarrow$ `sobre`**
   * **Análisis:** Aunque la traducción es correcta en el ámbito de la papelería, en contextos técnicos o de visión por computadora puede referirse a una envoltura o cubierta geométrica, perdiendo el sentido adecuado según la imagen procesada.

3. **`ashcan` $\rightarrow$ `cenicero`**
   * **Análisis:** El modelo asocia la raíz de la palabra con residuos o cenizas en lugar de interpretarla correctamente como un *bote de basura* o *contenedor de desperdicios metálico*.

---

## Requisitos e Instalación

Para ejecutar este proyecto en tu entorno local, asegúrate de instalar las dependencias especificadas en el archivo `requirements.txt`:

pip install -r requirements.txt