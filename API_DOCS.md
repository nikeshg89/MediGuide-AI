# MediGuide AI - API Documentation

Base URL: `http://localhost:5000/api`

## Authentication

### `POST /login`
- **Body:** `{"username": "...", "password": "..."}`
- **Response:** `{"success": True, "user": {"id": 1, "username": "...", "role": "user"}}`

### `POST /register`
- **Body:** `{"username": "...", "email": "...", "password": "..."}`
- **Response:** `{"success": True, "message": "Registered successfully"}`

### `GET /user`
- **Response:** `{"logged_in": True, "user": {...}}`

---

## Machine Learning & Prediction

### `GET /symptoms`
- **Response:** `{"symptoms": ["fever", ...], "diseases": ["Covid-19", ...]}`

### `GET /symptoms/categories`
- **Response:** `{"categories": {"General": ["fever", ...], ...}}`

### `POST /predict`
Predicts disease based on symptoms.
- **Body:** `{"symptoms": ["fever", "cough"], "text": "optional description"}`
- **Response:**
  ```json
  {
      "predicted_disease": "Malaria",
      "confidence": 0.92,
      "low_confidence": false,
      "top_5_predictions": [
          {"disease": "Malaria", "probability": 0.92},
          {"disease": "Dengue", "probability": 0.05}
      ],
      "predicted_department": "General Medicine",
      "disease_details": {
          "severity": "High",
          "treatment_options": "..."
      }
  }
  ```

---

## Hospitals & Cost

### `POST /recommend-hospitals`
- **Body:** `{"city": "Mumbai", "hospital_type": "Government", "department": "General Medicine"}`
- **Response:** `{"hospitals": [{...}, {...}]}`

### `POST /estimate-cost`
- **Body:** `{"disease": "Malaria", "city": "Tier 1", "hospital_type": "Private", "insurance": true}`
- **Response:** 
  ```json
  {
      "disease": "Malaria",
      "average_cost": 25000,
      "formatted_costs": {"min": "₹20,000", "avg": "₹25,000", "max": "₹32,000"},
      "breakdown": {"room_charges": 5000, "doctor_fees": 8000, "tests": 7000, "medicines": 5000}
  }
  ```

---

## Dashboard (Requires Login)

### `GET /dashboard/history`
- **Response:** `{"history": [{...}]}`

### `POST /dashboard/save`
- **Body:** `{"symptoms": [...], "disease": "...", "confidence": 0.9, "department": "..."}`

### `POST /dashboard/saved-hospitals`
- **Body:** `{"hospital_id": 5}`
