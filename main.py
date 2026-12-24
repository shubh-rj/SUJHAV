import io, json, os, random
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image

app = FastAPI()
DB = json.load(open("advice.json", encoding="utf-8"))
model = None
if os.path.exists("model.pt"):
    import torch
    from torchvision import models, transforms
    ckpt = torch.load("model.pt", map_location="cpu")
    model = models.mobilenet_v3_small(num_classes=len(ckpt["classes"]))
    model.load_state_dict(ckpt["state"])
    model.eval()
    prep = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([.485, .456, .406], [.229, .224, .225])])

WORDS = {
    "prevent": ["prevent", "stop", "again", "बचाव", "रोक", "ରୋକ", "ପ୍ରତିରୋଧ"],
    "cause": ["why", "cause", "what", "क्यों", "कारण", "क्या रोग", "କାହିଁକି", "କାରଣ", "କଣ ରୋଗ", "କ'ଣ ରୋଗ"],
}

PROMPT = "You help a farmer. Look at the crop photo and answer the farmer's question directly in {L}, in at most 6 short plain sentences. Say what you see and how sure you are. If the photo is unclear or not a crop, say so and ask for a better one. If no question was asked, say what the problem is and what to do. Do not give pesticide doses."

def ask_ai(img, lang, question):
    import anthropic, base64
    img.thumbnail((1024, 1024))
    buf = io.BytesIO()
    img.save(buf, "JPEG")
    r = anthropic.Anthropic().messages.create(model="claude-sonnet-5-6", max_tokens=2000,
        system=PROMPT.format(L={"en": "English", "hi": "Hindi", "or": "Odia"}[lang]),
        messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.b64encode(buf.getvalue()).decode()}},
            {"type": "text", "text": question or "What is wrong with my crop?"}]}])
    return "".join(b.text for b in r.content if b.type == "text")

@app.post("/api/diagnose")
async def diagnose(photo: UploadFile = File(...), lang: str = Form("en"), question: str = Form("")):
    if lang not in ("en", "hi", "or"):
        lang = "en"
    try:
        img = Image.open(io.BytesIO(await photo.read())).convert("RGB")
    except Exception:
        raise HTTPException(400, "Not a readable image")
    if os.getenv("ANTHROPIC_API_KEY"):
        try:
            return {"answer": ask_ai(img.copy(), lang, question) + " " + DB["help"][lang], "demo": False}
        except Exception as e:
            print("AI call failed:", e)
    if model:
        with torch.no_grad():
            p = model(prep(img)[None]).softmax(1)[0]
        conf, i = p.max(0)
        label = ckpt["classes"][i] if conf >= 0.7 else "unsure"
    else:  # demo mode: random, NOT a diagnosis
        label = random.choice(["early_blight", "late_blight", "healthy"])
    q = question.lower()
    topic = next((t for t, ws in WORDS.items() if any(w in q for w in ws)), "treat")
    d = DB[label][lang]
    parts = [d["name"], d[topic]] if label != "unsure" else [d["name"], d["treat"]]
    return {"answer": ". ".join(parts) + " " + DB["help"][lang], "demo": model is None}

app.mount("/", StaticFiles(directory="static", html=True))
