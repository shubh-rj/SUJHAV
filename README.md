# 🌱 SUJHAV
### AI-Powered Crop Disease Detection & Farmer Assistance System

SUJHAV is an AI-powered agricultural assistance platform designed to help farmers identify crop diseases and access understandable agricultural guidance.

The platform combines Machine Learning and Generative AI to make crop disease identification and farming assistance more accessible, helping farmers make better-informed decisions and reduce potential crop losses.

**Live Application:** https://sujhav-y152.onrender.com

---

## 🎯 Problem Statement

Farmers often face difficulties identifying crop diseases at an early stage. Limited access to agricultural knowledge and expert guidance can result in crop damage, reduced productivity and financial losses.

There is a need for an accessible and affordable solution that helps farmers identify potential crop diseases and receive practical guidance.

## 💡 Our Solution

SUJHAV provides a web-based platform where farmers can upload crop images to identify potential diseases and receive AI-generated explanations and treatment suggestions.

By combining an image-based disease detection model with Gemini AI, the platform aims to make agricultural information easier to understand and access.

## ✨ Key Features

- **Crop Disease Detection:** Identify potential crop diseases through uploaded leaf images using a trained machine learning model.
- **AI-Powered Farming Assistance:** Receive explanations, precautions and treatment recommendations through Gemini AI.
- **Multilingual Support:** Agricultural assistance designed for English, Hindi and Odia-speaking farmers.
- **Voice Assistance:** Audio-based interaction to make information more accessible.
- **Farmer-Friendly Interface:** Simple and accessible interface designed with farmers in mind.
- **Interactive Assistance:** Farmers can ask questions and receive AI-generated responses about crop health.

## 🌾 Supported Crops

The current disease detection model focuses on selected disease classes from:

- Potato
- Tomato

The project vision includes expanding disease detection to additional crops, including rice.

## 🧠 Technology Stack

| Component | Technology |
|---|---|
| Backend | Python, FastAPI |
| Frontend | HTML, CSS, JavaScript |
| Machine Learning | PyTorch |
| Model Inference | ONNX Runtime |
| AI Integration | Google Gemini API |
| Model Architecture | MobileNet-based CNN |
| Deployment | Render |
| Version Control | Git, GitHub |

## ⚙️ How SUJHAV Works

1. The farmer opens the web application.
2. The farmer selects a crop and uploads an image of an affected leaf.
3. The trained machine learning model analyzes the image and predicts the possible disease.
4. Gemini AI processes the available information and generates an understandable explanation.
5. The farmer receives disease-related guidance, precautions and treatment suggestions.
6. The farmer can interact with the AI assistant for additional farming-related questions.

## 🏗️ Project Structure

| File / Folder | Description |
|---|---|
| `main.py` | FastAPI backend and application logic |
| `model.onnx` | Trained crop disease detection model |
| `train.py` | Model training script |
| `prepare_dataset.py` | Dataset preparation |
| `export_model.py` | Model export functionality |
| `advice.json` | Agricultural advice data |
| `static/` | Frontend files and assets |
| `requirements.txt` | Application dependencies |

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

**Windows**
```bash
.venv\Scripts\activate
```

**Linux/macOS**
```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API credentials

Create a `.env` file in the project directory:

```env
GEMINI_API_KEY=your_gemini_api_key
```

### 5. Start the application

```bash
uvicorn main:app --reload
```

Open the application at:

`http://localhost:8000`

## 🔮 Future Scope

- Expand disease detection to support more crops, including rice.
- Improve prediction accuracy using larger and more diverse datasets.
- Provide more region-specific treatment recommendations.
- Improve multilingual and voice-based accessibility.
- Explore offline disease detection capabilities for areas with limited internet connectivity.
- Integrate additional agricultural information to provide more comprehensive farming assistance.

## 🎯 Our Vision

Our vision is to make AI-powered agricultural assistance accessible to farmers, helping them identify crop diseases earlier, understand potential solutions and make better-informed farming decisions.

---

**Built with the vision of empowering farmers through Artificial Intelligence.**
