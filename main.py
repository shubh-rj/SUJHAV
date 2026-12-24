import io
import json
import os

import numpy as np
import onnxruntime as ort

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

app = FastAPI()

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
        "prevent", "stop", "again", "बचाव", "रोक",
        "ଅଟକାଇ", "ପ୍ରତିରୋଧ"
    ],
    "cause": [
        "why", "cause", "what", "क्यों", "कारण",
        "क्या रोग", "କାହିଁକି", "କାରଣ", "କଣ ରୋଗ"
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

    if session is None:
        raise HTTPException(
            503,
            "Disease detection model is not available."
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

    q = question.lower()

    topic = next(
        (
            t for t, words in WORDS.items()
            if any(word in q for word in words)
        ),
        "treat"
    )

    if label == "unsure":
        parts = [
            DB["unsure"][lang]["name"],
            DB["unsure"][lang]["treat"]
        ]
    else:
        disease = DB[label][lang]
        parts = [disease["name"], disease[topic]]

    answer = ". ".join(parts)
    answer += " " + DB["help"][lang]

    return {
        "answer": answer,
        "disease": label,
        "confidence": round(confidence * 100, 2),
        "demo": False
    }


app.mount("/", StaticFiles(directory="static", html=True))