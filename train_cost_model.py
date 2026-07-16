import os
import json
import sqlite3
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

DB_PATH = 'database.db'
MODELS_DIR = 'models'

# Baseline cost anchors (INR) for different severities and treatments
BASE_COSTS = {
    'Low': 2000,
    'Medium': 8000,
    'High': 25000,
    'Critical': 75000
}

CITY_MULTIPLIER = {
    'Delhi': 1.3, 'Mumbai': 1.5, 'Bangalore': 1.35, 'Chennai': 1.2, 
    'Hyderabad': 1.2, 'Kolkata': 1.1, 'Pune': 1.25, 'Ahmedabad': 1.1,
    'Jaipur': 0.9, 'Lucknow': 0.85, 'Chandigarh': 1.0
}

HOSPITAL_MULTIPLIER = {
    'Government': 0.3,
    'Private': 2.8,
    'Corporate': 4.5 # Sometime generated but we will map to Private for simplicity if not in input
}

def generate_dataset(num_records=15000):
    conn = sqlite3.connect(DB_PATH)
    diseases = pd.read_sql_query("SELECT name, severity, treatment_options FROM diseases", conn)
    conn.close()

    cities = list(CITY_MULTIPLIER.keys())
    hospital_types = ['Government', 'Private']
    
    data = []
    
    for _ in range(num_records):
        disease = diseases.sample(1).iloc[0]
        d_name = disease['name']
        d_sev = disease['severity']
        
        city = np.random.choice(cities)
        h_type = np.random.choice(hospital_types, p=[0.4, 0.6])
        insurance = np.random.choice([0, 1], p=[0.7, 0.3])
        
        # Base logical cost
        base = BASE_COSTS.get(d_sev, 5000)
        
        # Is Surgery involved? (Check treatment text)
        is_surgery = 1 if 'surgery' in str(disease['treatment_options']).lower() else 0
        if is_surgery:
            base *= 4.5
            
        # Apply Multipliers
        city_m = CITY_MULTIPLIER[city]
        h_m = HOSPITAL_MULTIPLIER[h_type]
        
        # Introduce randomness (Gaussian noise)
        noise = np.random.normal(1.0, 0.15)
        
        total_cost = int(base * city_m * h_m * noise)
        
        # Ensure sensible minimums
        if h_type == 'Government' and total_cost < 500: total_cost = 500
        if h_type == 'Private' and total_cost < 2500: total_cost = 2500
            
        data.append({
            'Disease': d_name,
            'City': city,
            'Hospital_Type': h_type,
            'Insurance': insurance,
            'Is_Surgery': is_surgery,
            'Total_Cost': total_cost
        })
        
    return pd.DataFrame(data)

def train_and_evaluate():
    print("Generating synthetic healthcare cost dataset (15,000 records)...")
    df = generate_dataset(15000)
    
    print("Dataset sample:")
    print(df.head())
    
    # Save dataset to csv for transparency
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/healthcare_cost_dataset.csv', index=False)
    print("Saved dataset to data/healthcare_cost_dataset.csv")

    # Features and Target
    X = df[['Disease', 'City', 'Hospital_Type', 'Insurance']]
    y = df['Total_Cost']
    
    # One Hot Encoding
    X_encoded = pd.get_dummies(X, columns=['Disease', 'City', 'Hospital_Type'])
    feature_columns = list(X_encoded.columns)
    
    X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42)
    
    print("\nTraining Random Forest Regressor...")
    rf = RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42)
    rf.fit(X_train, y_train)
    rf_preds = rf.predict(X_test)
    rf_mae = mean_absolute_error(y_test, rf_preds)
    rf_rmse = np.sqrt(mean_squared_error(y_test, rf_preds))
    print(f"Random Forest -> MAE: Rs.{rf_mae:.2f}, RMSE: Rs.{rf_rmse:.2f}")
    
    print("\nTraining Gradient Boosting Regressor...")
    gb = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
    gb.fit(X_train, y_train)
    gb_preds = gb.predict(X_test)
    gb_mae = mean_absolute_error(y_test, gb_preds)
    gb_rmse = np.sqrt(mean_squared_error(y_test, gb_preds))
    print(f"Gradient Boosting -> MAE: Rs.{gb_mae:.2f}, RMSE: Rs.{gb_rmse:.2f}")
    
    # Select best model (lowest MAE)
    if rf_mae < gb_mae:
        best_model = rf
        model_name = "Random Forest Regressor"
        print(f"\nSelected Model: {model_name} (Lowest MAE)")
    else:
        best_model = gb
        model_name = "Gradient Boosting Regressor"
        print(f"\nSelected Model: {model_name} (Lowest MAE)")
        
    # Save Model
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(best_model, os.path.join(MODELS_DIR, 'cost_ml_model.pkl'))
    print("Saved model to models/cost_ml_model.pkl")
    
    # Save Features
    metadata_path = os.path.join(MODELS_DIR, 'metadata.json')
    if os.path.exists(metadata_path):
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
    else:
        metadata = {}
        
    metadata['cost_features'] = feature_columns
    metadata['cost_model_type'] = model_name
    metadata['cost_model_metrics'] = {'mae': min(rf_mae, gb_mae), 'rmse': min(rf_rmse, gb_rmse)}
    
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f)
    print("Saved feature columns to models/metadata.json")

if __name__ == "__main__":
    train_and_evaluate()
