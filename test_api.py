"""
MediGuide AI — Automated API Verification Suite
Tests all major endpoints against the running Flask server.
"""
import requests
import json

BASE_URL = "http://localhost:5000"
session = requests.Session()
PASS = "[PASS]"
FAIL = "[FAIL]"
results = []

def test(name, passed, detail=""):
    status = PASS if passed else FAIL
    results.append((name, status, detail))
    print(f"  {status}  {name}: {detail}")

print("\n" + "="*60)
print("  MEDIGUIDE AI — API VERIFICATION SUITE")
print("="*60)

# ---- 1. USER API ----
print("\n[1] Authentication & Session APIs")

r = requests.get(f"{BASE_URL}/api/user")
test("GET /api/user (guest)", r.status_code == 200 and not r.json()["logged_in"], str(r.status_code))

r = session.post(f"{BASE_URL}/api/login", json={"username": "admin", "password": "admin123"})
test("POST /api/login (admin)", r.status_code == 200, r.json().get("user", {}).get("role", "?"))

r = session.get(f"{BASE_URL}/api/user")
test("GET /api/user (after login)", r.status_code == 200 and r.json()["logged_in"], r.json().get("user", {}).get("username", "?"))

# ---- 2. ML APIS ----
print("\n[2] Machine Learning APIs")

r = session.get(f"{BASE_URL}/api/symptoms")
data = r.json()
test("GET /api/symptoms", r.status_code == 200 and "symptoms" in data and "diseases" in data,
     f"{len(data.get('symptoms',[]))} symptoms, {len(data.get('diseases',[]))} diseases")

# Test symptom-based prediction
r = session.post(f"{BASE_URL}/api/predict", json={"symptoms": ["high_fever", "cough", "body_ache", "fatigue", "dry_cough"]})
data = r.json()
test("POST /api/predict (symptoms)", r.status_code == 200 and "predicted_disease" in data,
     data.get("predicted_disease", "?") + f" ({round(data.get('confidence', 0)*100)}%)")

# Test free-text prediction
r = session.post(f"{BASE_URL}/api/predict", json={"text": "I have a high fever, severe headache, and pain behind my eyes"})
data = r.json()
test("POST /api/predict (free text)", r.status_code == 200 and "predicted_disease" in data,
     data.get("predicted_disease", "?") + f" ({round(data.get('confidence', 0)*100)}%)")

# Test emergency detection
r = session.post(f"{BASE_URL}/api/predict", json={"symptoms": ["chest_pain", "shortness_of_breath", "sweating"]})
data = r.json()
test("POST /api/predict (emergency)", r.status_code == 200 and data.get("emergency_detected") == True,
     f"Emergency detected: {data.get('emergency_detected')}")

# Test cost estimation
r = session.post(f"{BASE_URL}/api/estimate-cost", json={
    "disease": "Dengue", "city": "Mumbai", "hospital_type": "Private", "insurance": 0
})
data = r.json()
test("POST /api/estimate-cost", r.status_code == 200 and "average_cost" in data,
     f"Avg: ₹{data.get('average_cost', 0):,}")

# Test hospital recommendations
r = session.post(f"{BASE_URL}/api/recommend-hospitals", json={
    "disease": "Dengue", "city": "Mumbai", "hospital_type": "All"
})
data = r.json()
test("POST /api/recommend-hospitals", r.status_code == 200 and len(data.get("hospitals", [])) > 0,
     f"{len(data.get('hospitals', []))} hospitals found")

# ---- 3. DASHBOARD APIS ----
print("\n[3] Dashboard APIs")

r = session.post(f"{BASE_URL}/api/dashboard/save", json={
    "symptoms": "Fever, Cough, Body Ache",
    "disease": "Influenza",
    "confidence": 0.88,
    "department": "General Medicine",
    "cost": 4500,
    "city": "Delhi",
    "hospital_type": "Private"
})
test("POST /api/dashboard/save", r.status_code == 201, r.json().get("message", "?"))

r = session.get(f"{BASE_URL}/api/dashboard/history")
data = r.json()
test("GET /api/dashboard/history", r.status_code == 200 and "history" in data,
     f"{len(data.get('history', []))} records")

# ---- 4. ADMIN APIS ----
print("\n[4] Admin Panel APIs")

r = session.get(f"{BASE_URL}/api/admin/stats")
data = r.json()
test("GET /api/admin/stats", r.status_code == 200 and "ml_metrics" in data,
     f"Users: {data.get('db_stats', {}).get('total_users', '?')}, Searches: {data.get('db_stats', {}).get('total_searches', '?')}")

r = session.get(f"{BASE_URL}/api/admin/hospitals")
data = r.json()
test("GET /api/admin/hospitals", r.status_code == 200, f"{len(data.get('hospitals', []))} hospitals in DB")

r = session.get(f"{BASE_URL}/api/admin/diseases")
data = r.json()
test("GET /api/admin/diseases", r.status_code == 200, f"{len(data.get('diseases', []))} diseases in DB")

# ---- SUMMARY ----
total = len(results)
passed = sum(1 for _, s, _ in results if s == PASS)
failed = total - passed

print("\n" + "="*60)
print(f"  RESULTS: {passed}/{total} tests passed  {'>>> All green!' if failed == 0 else f'>>> {failed} failures'}")
print("="*60 + "\n")
