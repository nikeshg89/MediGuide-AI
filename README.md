# MediGuide AI 🏥🤖
**AI-Powered Healthcare Navigator**

MediGuide AI is a premium, production-ready SaaS healthcare platform that predicts diseases from symptoms, estimates treatment costs, recommends hospitals using real geographic data, and analyzes medical reports.

## Features
- **Disease Prediction:** Highly calibrated ML model (Random Forest + Isotonic Regression) to predict 30 distinct diseases.
- **Explainable AI:** Understand *why* a disease was predicted based on symptom weights.
- **Cost Estimator:** Machine learning regressor to accurately estimate treatment costs (room, doctor, tests, medicine).
- **Hospital Recommender:** Finds nearby hospitals using actual location data, provides directions via Google Maps.
- **Medical Report Analyzer:** Upload PDF blood reports or prescriptions for automatic OCR analysis and summarization.
- **Health Dashboard:** Save predictions, favorite hospitals, and track your health timeline.
- **Calculators:** Built-in BMI, Calorie, and Water Intake calculators.
- **Voice Assistant & Chatbot:** Hands-free symptom entry and 24/7 AI chat support.

## Tech Stack
- **Frontend:** Vanilla HTML5, CSS3 (Glassmorphism), JavaScript (SPA Router, Web Speech API).
- **Backend:** Python, Flask, SQLite.
- **Machine Learning:** Scikit-Learn, Pandas, NumPy, Joblib.

## Installation
1. Clone the repository
2. Install Python 3.9+
3. Install dependencies: `pip install -r requirements.txt`
4. Train the models and initialize the database: `python train_models.py && python db_init.py`
5. Run the application: `python app.py`
6. Visit `http://localhost:5000`

## Medical Disclaimer
*This application is intended for educational and informational purposes only. It is not a substitute for professional medical advice, diagnosis, or treatment.*
