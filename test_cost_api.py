import requests
import random
import json

API_URL = "http://127.0.0.1:5000/api/estimate-cost"

DISEASES = ["Dengue", "Malaria", "Typhoid", "Pneumonia", "Tuberculosis", "Asthma", "Diabetes Type 2", "Hypertension", "Heart Attack", "Stroke", "Migraine", "Appendicitis", "Kidney Stones", "Cataract", "Glaucoma", "Anemia", "Breast Cancer", "Prostate Cancer", "Lung Cancer", "Leukemia"]
CITIES = ["Delhi", "Mumbai", "Bangalore", "Chennai", "Hyderabad", "Kolkata", "Pune", "Ahmedabad", "Jaipur", "Lucknow", "Chandigarh"]
H_TYPES = ["Government", "Private"]

def test_api():
    success_count = 0
    failure_count = 0
    errors = []

    print("Running 100 ML Cost Estimator Validations...")

    for i in range(100):
        payload = {
            "disease": random.choice(DISEASES),
            "city": random.choice(CITIES),
            "hospital_type": random.choice(H_TYPES),
            "insurance": random.choice([True, False])
        }
        
        try:
            res = requests.post(API_URL, json=payload)
            if res.status_code == 200:
                data = res.json()
                
                # Validation Checks
                avg = data['average_cost']
                b_sum = sum(data['breakdown'].values())
                
                assert avg == b_sum, f"Breakdown sum {b_sum} does not equal total avg {avg}"
                assert data['lowest_cost'] < avg < data['highest_cost'], "Min/Max bounds are invalid"
                if payload['insurance']:
                    assert data['insurance_savings'] >= 0, "Insurance savings should not be negative"
                    
                assert 'comparison' in data, "Missing comparison block"
                assert 'transparency' in data, "Missing transparency block"
                
                success_count += 1
            else:
                failure_count += 1
                errors.append(f"HTTP {res.status_code}: {res.text}")
        except Exception as e:
            failure_count += 1
            errors.append(str(e))

    print(f"\nValidation Complete.")
    print(f"Success: {success_count}/100")
    print(f"Failures: {failure_count}/100")
    
    if failure_count > 0:
        print("\nErrors encountered:")
        for e in errors[:5]:
            print(f"- {e}")
            
if __name__ == "__main__":
    test_api()
