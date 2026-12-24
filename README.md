# 🌱 SUJHAV
### AI-Powered Crop Disease Detection & Smart Farming Assistant

SUJHAV is an AI-powered agricultural assistance platform designed to help farmers identify crop diseases, understand their causes, and receive actionable treatment recommendations.

By combining Machine Learning and Generative AI, SUJHAV aims to make agricultural knowledge more accessible, understandable, and useful for farmers.

**Live Application:** https://sujhav-y152.onrender.com

---

## 🚜 The Problem

Farmers often struggle to identify crop diseases at an early stage and access reliable treatment recommendations.

- Limited access to agricultural experts.
- Difficulty identifying crop diseases.
- Lack of accessible and understandable treatment guidance.
- Language barriers when accessing agricultural information.

## 💡 Our Solution

SUJHAV provides an accessible platform where farmers can upload crop images, identify potential diseases, and receive AI-generated agricultural guidance.

## ✨ Key Features

- **Crop Disease Detection:** Identify crop diseases using an image-based machine learning model.
- **AI-Powered Recommendations:** Get treatment suggestions and practical agricultural guidance using Gemini AI.
- **Multilingual Assistance:** Designed to make agricultural information more accessible to farmers.
- **Voice Interaction:** Supports voice-based interaction for easier accessibility.
- **Farmer-Friendly Interface:** Simple interface designed with usability in mind.
- **Real-Time Assistance:** Ask agricultural questions and receive AI-generated responses.

## 🧠 Technology Stack

| Component | Technology |
|---|---|
| Backend | Python, FastAPI |
| Frontend | HTML, CSS, JavaScript |
| Machine Learning | PyTorch, ONNX |
| AI Integration | Google Gemini API |
| Model Deployment | ONNX Runtime |
| Hosting | Render |
| Version Control | Git & GitHub |

## ⚙️ How It Works

1. The farmer uploads an image of an affected crop leaf.
2. The trained machine learning model analyzes the image.
3. The system predicts the possible crop disease.
4. Gemini AI generates understandable agricultural guidance and treatment recommendations.
5. The farmer receives the results through the application.

## 🏗️ Project Architecture

- `main.py` – FastAPI backend and application logic.
- `model.onnx` – Exported crop disease detection model.
- `export_model.py` – Model export functionality.
- `train.py` – Model training script.
- `prepare_dataset.py` – Dataset preparation.
- `advice.json` – Agricultural advice data.
- `static/` – Frontend files and assets.

## 🚀 Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/shubhraj-codes/SUJHAV.git
cd SUJHAV
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

Windows:
```bash
.venv\Scripts\activate
```

Linux/macOS:
```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project directory:

```env
GEMINI_API_KEY=your_gemini_api_key
```

### 5. Start the application

```bash
uvicorn main:app --reload
```

Open:

```text
http://localhost:8000
```

## 🔮 Future Improvements

- Expand the disease detection dataset to support more crops.
- Improve prediction accuracy with larger and more diverse datasets.
- Add regional agricultural recommendations.
- Integrate weather-based farming insights.
- Improve offline accessibility for rural areas.

## 🎯 Our Vision

To make AI-powered agricultural assistance accessible to every farmer and help build a smarter, more informed, and climate-resilient agricultural ecosystem.

---

**Built with the vision of empowering farmers through Artificial Intelligence.**
