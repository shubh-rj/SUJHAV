# SUJHAV
Run:  pip install -r requirements.txt   then   uvicorn main:app --reload
Open: http://localhost:8000
Train: put photos in data/early_blight, data/late_blight, data/healthy, run pip install -r requirements-train.txt, then python train.py, restart.
Without model.pt the app runs in DEMO mode (random results).
Phone: camera and mic need HTTPS (deploy, or use a tunnel). Odia voice support depends on the phone.
AI answers to any question: set ANTHROPIC_API_KEY before starting (paid API). The photo and question are sent to Anthropic.
