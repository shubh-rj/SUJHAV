import asyncio
from dotenv import load_dotenv
import io
import json
import os

import numpy as np
import onnxruntime as ort

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

app = FastAPI()
load_dotenv()

GEMINI_MODEL = "gemini-3.5-flash-lite"

from google import genai

gemini = (
    genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    if os.getenv("GEMINI_API_KEY")
    else None
)

with open("advice.json", encoding="utf-8") as f:
    DB = json.load(f)

MODEL_PATH = "model.onnx"
CLASSES = ["early_blight", "healthy", "late_blight"]
session = None

if os.path.exists(MODEL_PATH):
    session = ort.InferenceSession(
        MODEL_PATH,
        providers=["CPUExecutionProvider"]
    )

WORDS = {
    "prevent": [
        "prevent", "prevention", "avoid", "protect",
        "बचाव", "रोकथाम", "बचाएं",
        "ପ୍ରତିରୋଧ", "ରୋକିବା", "ବଞ୍ଚାଇବା"
    ],
    "cause": [
        "why", "cause", "reason",
        "क्यों", "कारण",
        "କାହିଁକି", "କାରଣ"
    ],
}


def preprocess(img):
    width, height = img.size

    if width < height:
        new_width = 256
        new_height = int(256 * height / width)
    else:
        new_height = 256
        new_width = int(256 * width / height)

    img = img.resize(
        (new_width, new_height),
        Image.Resampling.BILINEAR
    )

    left = round((new_width - 224) / 2)
    top = round((new_height - 224) / 2)

    img = img.crop((left, top, left + 224, top + 224))

    image = np.asarray(img, dtype=np.float32) / 255.0

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    image = (image - mean) / std
    image = np.transpose(image, (2, 0, 1))

    return np.expand_dims(image, axis=0).astype(np.float32)

def analyze_with_gemini(img, question, lang):
    if gemini is None:
        raise HTTPException(503, "Gemini API is not configured.")

    language = {
        "en": "English",
        "hi": "Hindi",
        "or": "Odia"
    }[lang]

    prompt = f"""
    You are an agricultural assistant helping farmers.

    Analyze the uploaded agricultural image.

    Farmer's question: {question}

    Respond in {language}.

    Rules:
    - Identify the plant as accurately as possible.
    - Use potato only if the image clearly shows a potato plant.
    - Use other for other plants, crops, animals, objects or scenes.
    - Use uncertain if the subject cannot be identified.
    - For potato images, describe only visible symptoms and possible
      disease indicators. Do not provide treatment or prevention advice.
      The potato disease model and agricultural database handle those.
    - For other plants, identify the plant, explain visible symptoms,
      mention possible diseases and provide practical treatment suggestions.
    - Never claim a disease is confirmed from an image alone.
    - Never invent pesticide names, chemical doses or application schedules.
    - If a chemical treatment is appropriate, explain that the farmer
      should use a locally registered product according to its label.
    - Keep the answer clear, practical and easy for farmers to understand.
    - Do not add unnecessary general prevention advice unless requested.
    """

    response = gemini.models.generate_content(
        model=GEMINI_MODEL,
        contents=[img, prompt],
        config={
            "response_mime_type": "application/json",
            "response_schema": {
                "type": "OBJECT",
                "properties": {
                    "plant": {
                        "type": "STRING",
                        "enum": ["potato", "other", "uncertain"]
                    },
                    "answer": {
                        "type": "STRING"
                    }
                },
                "required": ["plant", "answer"]
            }
        }
    )

    try:
        return json.loads(response.text)

    except (json.JSONDecodeError, TypeError, AttributeError):
        print("Gemini response:", repr(response.text))
        raise HTTPException(
            502,
            "Could not understand Gemini's response."
        )

@app.post("/api/diagnose")
async def diagnose(
    photo: UploadFile = File(...),
    lang: str = Form("en"),
    question: str = Form("")
):
    if lang not in ("en", "hi", "or"):
        lang = "en"

    try:
        contents = await photo.read()

        if len(contents) > 10 * 1024 * 1024:
            raise HTTPException(400, "Image must be smaller than 10 MB")

        img = Image.open(io.BytesIO(contents)).convert("RGB")

    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "Not a readable image")

    try:
        analysis = await asyncio.to_thread(
            analyze_with_gemini, img, question, lang
        )

    except HTTPException as e:
        print("Analysis HTTP error:", e.status_code, e.detail)
        raise

    except Exception as e:
        print("Analysis error:", repr(e))
        raise HTTPException(502, "Image analysis failed. Please try again.")

    plant = analysis.get("plant", "uncertain")
    gemini_answer = analysis.get("answer", "")

    if plant not in ("potato", "other", "uncertain"):
        plant = "uncertain"

    # For plants other than potato, use Gemini's analysis.
    if plant != "potato":
        return {
            "answer": gemini_answer,
            "disease": plant,
            "confidence": 0,
            "demo": False
        }

    # Potato disease detection using ONNX.
    if session is None:
        raise HTTPException(
            503,
            "Potato disease detection model is unavailable."
        )

    input_data = preprocess(img)

    outputs = session.run(None, {"input": input_data})[0]

    scores = outputs[0]
    scores = np.exp(scores - np.max(scores))
    probabilities = scores / np.sum(scores)

    index = int(np.argmax(probabilities))
    confidence = float(probabilities[index])

    label = CLASSES[index]

    if confidence < 0.70:
        label = "unsure"

    # Identify what the farmer wants to know.
    q = question.lower()

    topic = next(
        (
            t for t, words in WORDS.items()
            if any(word in q for word in words)
        ),
        "treat"
    )

    # Get verified guidance from the local advice database.
    if label == "unsure":
        disease_info = DB["unsure"][lang]
    else:
        disease_info = DB[label][lang]

    parts = []

    # Include Gemini's observations and explanation.
    if gemini_answer:
        parts.append(gemini_answer)

    # Include ONNX disease prediction and database guidance.
    parts.append(disease_info["name"])
    parts.append(disease_info.get(topic, disease_info["treat"]))

    answer = ". ".join(parts)

    return {
        "answer": answer,
        "disease": label,
        "confidence": round(confidence * 100, 2),
        "demo": False
    }

app.mount("/", StaticFiles(directory="static", html=True))