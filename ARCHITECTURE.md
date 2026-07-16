# MediGuide AI - System Architecture

## Overview
MediGuide AI follows a classic client-server architecture, decoupled into three major tiers:
1. **Frontend (Client)**: Vanilla HTML5, CSS3, JS Single Page Application (SPA).
2. **Backend (Server)**: Flask API serving JSON.
3. **Data/ML Tier**: SQLite Database and Scikit-Learn `.pkl` models.

## 1. Directory Structure
```
mediguide-ai/
├── app.py                 # Main Flask application & API routes
├── train_models.py        # ML pipeline script to generate models
├── db_init.py             # Database schema initialization and seeding
├── requirements.txt       # Python dependencies
├── database.db            # SQLite database
├── models/                # Trained ML models (.pkl) & JSON metadata
│   ├── model.pkl
│   ├── disease_rf.pkl
│   ├── dept_rf.pkl
│   └── cost_rf_regressor.pkl
├── static/                # Static assets (CSS, JS, Images)
│   ├── css/style.css
│   ├── js/main.js
│   ├── js/predictor.js
│   ├── js/hospitals.js
│   ├── js/cost.js
│   ├── js/chat.js
│   └── js/dashboard.js
└── templates/             # HTML Templates
    └── index.html         # Main SPA shell
```

## 2. Machine Learning Architecture
- **Data Generation:** Synthetic data representing 30 diseases and 157+ symptoms.
- **Disease Classifier:** `RandomForestClassifier` wrapped in `CalibratedClassifierCV` (Isotonic regression) to ensure highly accurate probability scores.
- **Department Classifier:** Secondary `RandomForest` mapped to 14 medical departments.
- **Cost Regressor:** `RandomForestRegressor` predicting costs based on disease severity, hospital type, and city tier.
- **Text Classifier:** Simple TF-IDF + Logistic Regression for raw text input parsing.

## 3. Database Schema
- `users`: id, username, email, password_hash, role
- `search_history`: id, user_id, symptoms, predicted_disease, confidence, department, timestamp
- `hospitals`: id, name, city, address, rating, department, type, base_cost, lat, lng, contact, etc.
- `saved_hospitals`: id, user_id, hospital_id, saved_at
- `diseases`: name, department, severity, recovery, treatment, medicines, diet

## 4. Frontend Architecture
The frontend operates as a pseudo-React SPA using Vanilla JavaScript:
- `main.js`: Handles `#hash` routing, hiding/showing `.page-section` divs.
- `fetch` API is used extensively to communicate with the Flask backend.
- Global CSS variables (`style.css`) govern the Glassmorphism design system.
