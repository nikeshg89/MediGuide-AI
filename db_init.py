import sqlite3
import os
from werkzeug.security import generate_password_hash

DB_PATH = 'database.db'

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    print("Initializing database schema...")
    conn = get_db()
    cursor = conn.cursor()

    # 1. Users Table
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        password TEXT NOT NULL,
        email TEXT,
        role TEXT DEFAULT 'user',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    ''')

    # 2. Diseases Table (Full details)
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS diseases (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT UNIQUE NOT NULL,
        description TEXT NOT NULL,
        severity TEXT NOT NULL,
        department TEXT NOT NULL,
        specialist TEXT NOT NULL,
        recovery_time TEXT NOT NULL,
        treatment_options TEXT NOT NULL,
        medicines TEXT NOT NULL,
        diet_to_eat TEXT NOT NULL,
        diet_to_avoid TEXT NOT NULL,
        preventive_measures TEXT NOT NULL,
        lifestyle_changes TEXT NOT NULL
    )
    ''')

    # 3. Enhanced Hospitals Table
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS hospitals (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        city TEXT NOT NULL,
        state TEXT NOT NULL,
        pincode TEXT NOT NULL,
        department TEXT NOT NULL,
        rating REAL NOT NULL,
        address TEXT NOT NULL,
        contact TEXT NOT NULL,
        email TEXT,
        website TEXT,
        working_hours TEXT NOT NULL DEFAULT '24/7',
        emergency_available INTEGER NOT NULL DEFAULT 1,
        insurance_accepted TEXT,
        google_maps TEXT,
        latitude REAL,
        longitude REAL,
        facilities TEXT NOT NULL,
        hospital_type TEXT NOT NULL,
        est_base_cost INTEGER NOT NULL,
        image_url TEXT
    )
    ''')

    # 4. Search History Table
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS search_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        symptoms TEXT NOT NULL,
        predicted_disease TEXT NOT NULL,
        confidence REAL NOT NULL,
        department TEXT NOT NULL,
        estimated_cost INTEGER,
        city TEXT,
        hospital_type TEXT,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY(user_id) REFERENCES users(id)
    )
    ''')

    # 5. Saved Hospitals Table (NEW)
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS saved_hospitals (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        hospital_id INTEGER NOT NULL,
        saved_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE,
        FOREIGN KEY(hospital_id) REFERENCES hospitals(id) ON DELETE CASCADE,
        UNIQUE(user_id, hospital_id)
    )
    ''')

    conn.commit()
    conn.close()
    print("Database schema initialized successfully.")

def seed_data():
    print("Seeding database with initial data...")
    conn = get_db()
    cursor = conn.cursor()

    # Clear existing data
    cursor.execute('DELETE FROM diseases')
    cursor.execute('DELETE FROM hospitals')
    cursor.execute('DELETE FROM users WHERE username="admin"')
    
    # -------------------------------------------------------------------------
    # SEED 1: ADMIN USER
    # -------------------------------------------------------------------------
    cursor.execute(
        'INSERT INTO users (username, password, email, role) VALUES (?, ?, ?, ?)',
        ('admin', generate_password_hash('admin123'), 'admin@mediguide.ai', 'admin')
    )

    # -------------------------------------------------------------------------
    # SEED 2: DISEASES DATA
    # -------------------------------------------------------------------------
    diseases_data = [
        ("Common Cold", "A viral infection of your nose and throat (upper respiratory tract).", "Low", "General Medicine", "General Physician", "3-5 Days", "Rest, Hydration, OTC Cold Medications", "Paracetamol, Cetirizine, Cough Syrups", "Warm fluids, Soups, Vitamin C rich fruits", "Cold drinks, Ice cream, Fried food", "Hand hygiene, Avoid close contact with sick people", "Adequate sleep, regular exercise to boost immunity"),
        ("Influenza", "A viral infection that attacks your respiratory system — your nose, throat and lungs.", "Medium", "General Medicine", "General Physician", "7-10 Days", "Antiviral drugs, Rest, Plenty of fluids", "Oseltamivir, Ibuprofen, Paracetamol", "Broth, Herbal tea, Bland diet (BRAT)", "Dairy products, Sugary foods, Alcohol", "Annual flu vaccine, Wash hands frequently", "Stop smoking, Manage stress"),
        ("COVID-19", "An infectious disease caused by the SARS-CoV-2 virus.", "High", "General Medicine", "General Physician / Pulmonologist", "10-14 Days", "Isolation, Symptom management, Oxygen therapy if severe", "Paracetamol, Corticosteroids (if prescribed)", "High protein diet, Citrus fruits, Warm water", "Processed foods, High sugar items", "Vaccination, Wearing masks in crowds", "Breathing exercises, Quarantine if symptomatic"),
        ("Asthma", "A condition in which your airways narrow and swell and may produce extra mucus.", "High", "Pulmonology", "Pulmonologist", "Chronic Management", "Inhalers, Trigger avoidance, Breathing exercises", "Albuterol, Fluticasone, Montelukast", "Apples, Cantaloupe, Carrots (Beta-carotene)", "Sulfites (wine, dried fruits), Gas-producing foods", "Identify and avoid asthma triggers, Get vaccinated", "Maintain a healthy weight, Exercise regularly (with precautions)"),
        ("Pneumonia", "An infection that inflames the air sacs in one or both lungs.", "High", "Pulmonology", "Pulmonologist", "2-3 Weeks", "Antibiotics/Antivirals, Fever reducers, Hospitalization if severe", "Amoxicillin, Azithromycin, Paracetamol", "Plenty of fluids, Lean protein, Whole grains", "Dairy (if it thickens mucus), Fried foods", "Pneumococcal vaccine, Good hygiene", "Quit smoking, Avoid excessive alcohol"),
        ("Hypertension", "A condition in which the force of the blood against the artery walls is too high.", "Medium", "Cardiology", "Cardiologist", "Chronic Management", "Blood pressure monitoring, Dietary changes, Medications", "Amlodipine, Losartan, Hydrochlorothiazide", "DASH diet, Bananas, Leafy greens, Berries", "High sodium foods, Processed meats, Alcohol", "Regular BP checkups, Limit salt intake", "Regular aerobic exercise, Stress management"),
        ("Coronary Artery Disease", "Damage or disease in the heart's major blood vessels.", "Critical", "Cardiology", "Cardiologist", "Ongoing / Post-Surgery", "Angioplasty, CABG surgery, Medications, Lifestyle overhaul", "Aspirin, Statins, Beta-blockers", "Omega-3 rich fish, Oats, Nuts, Olive oil", "Trans fats, Saturated fats, High sugar", "Control BP and cholesterol, Don't smoke", "Cardiac rehabilitation, Daily walking"),
        ("Stroke", "A medical emergency when poor blood flow to the brain results in cell death.", "Critical", "Neurology", "Neurologist", "1-6 Months", "Thrombolytic therapy, Surgery, Physical therapy", "Alteplase (TPA), Clopidogrel", "Mediterranean diet, Fish, Vegetables", "High sodium, High cholesterol foods", "Control hypertension, Manage diabetes", "Physical rehab, Speech therapy"),
        ("Migraine", "A headache of varying intensity, often accompanied by nausea and sensitivity to light.", "Medium", "Neurology", "Neurologist", "1-2 Days", "Pain relievers, Triptans, Rest in a dark room", "Sumatriptan, Ibuprofen, Propranolol", "Magnesium-rich foods, Ginger, Water", "Aged cheese, Chocolate, Artificial sweeteners", "Identify and avoid triggers, Consistent sleep", "Yoga, Meditation to reduce stress"),
        ("Dermatophytosis", "A highly contagious fungal infection of the skin or scalp.", "Low", "Dermatology", "Dermatologist", "1-2 Weeks", "Antifungal creams, Keeping skin dry and clean", "Clotrimazole, Terbinafine", "Garlic, Coconut oil, Probiotics", "Excessive sugar, Refined carbohydrates", "Don't share personal items, Wear breathable clothes", "Change socks daily, Dry skin completely after shower"),
        ("Psoriasis", "A condition in which skin cells build up and form scales and itchy, dry patches.", "Medium", "Dermatology", "Dermatologist", "Chronic Management", "Topical treatments, Light therapy, Systemic medications", "Corticosteroids, Methotrexate", "Anti-inflammatory foods, Fatty fish", "Red meat, Dairy, Nightshade vegetables", "Moisturize daily, Avoid skin injuries", "Stress reduction, Limit alcohol"),
        ("Acne", "A skin condition that occurs when hair follicles plug with oil and dead skin cells.", "Low", "Dermatology", "Dermatologist", "1-3 Months", "Topical creams, Oral antibiotics, Chemical peels", "Benzoyl peroxide, Salicylic acid, Isotretinoin", "Low-glycemic foods, Zinc-rich foods", "High-glycemic dairy, Fast food", "Wash face twice daily, Don't pick at pimples", "Use non-comedogenic cosmetics"),
        ("Cataract", "Clouding of the normally clear lens of the eye.", "Medium", "Ophthalmology", "Ophthalmologist", "1-2 Weeks (Post-Op)", "Surgery (Lens replacement)", "Antibiotic eye drops (post-op)", "Foods rich in Vitamin C and E, Leafy greens", "High sugar diet", "Wear sunglasses with UV protection", "Quit smoking, Reduce alcohol"),
        ("Conjunctivitis", "Inflammation or infection of the outer membrane of the eyeball and the inner eyelid.", "Low", "Ophthalmology", "Ophthalmologist", "3-7 Days", "Warm compresses, Eye drops", "Ciprofloxacin eye drops, Artificial tears", "Vitamin A rich foods (Carrots, Sweet potatoes)", "Spicy foods, Known allergens", "Wash hands frequently, Don't rub eyes", "Change pillowcases regularly"),
        ("Dental Caries", "Permanently damaged areas in teeth that develop into tiny holes.", "Low", "Dentistry", "Dentist", "1-2 Days", "Fillings, Crowns, Root canal (if severe)", "Fluoride treatments, Painkillers if needed", "Cheese, Crunchy fruits and vegetables, Water", "Sugary snacks, Sticky candies, Sodas", "Brush twice daily, Floss daily", "Regular dental checkups"),
        ("Gingivitis", "A mild form of gum disease that causes irritation, redness and swelling.", "Low", "Dentistry", "Dentist", "1-2 Weeks", "Professional dental cleaning, Better oral hygiene", "Chlorhexidine mouthwash", "Vitamin C rich foods, Green tea", "Sugary drinks, Refined carbs", "Brush and floss daily, Stop smoking", "Use a soft-bristled toothbrush"),
        ("Otitis Media", "An infection of the air-filled space behind the eardrum.", "Medium", "ENT", "ENT Specialist", "5-7 Days", "Pain management, Antibiotics (if bacterial)", "Amoxicillin, Ibuprofen, Ear drops", "Warm fluids, Soft foods", "Cold foods, Dairy (if it causes congestion)", "Prevent colds, Avoid secondhand smoke", "Keep ears dry"),
        ("Sinusitis", "A condition in which the cavities around the nasal passages become inflamed.", "Low", "ENT", "ENT Specialist", "7-10 Days", "Nasal decongestants, Steam inhalation, Saline spray", "Pseudoephedrine, Amoxicillin (if bacterial)", "Spicy foods (to clear mucus), Garlic, Ginger", "Dairy products, Cold drinks", "Use a humidifier, Avoid allergens", "Elevate head while sleeping"),
        ("Osteoarthritis", "A type of arthritis that occurs when flexible tissue at the ends of bones wears down.", "Medium", "Orthopedics", "Orthopedic Surgeon", "Chronic Management", "Physical therapy, Pain management, Joint replacement", "Acetaminophen, NSAIDs, Corticosteroid injections", "Omega-3 fatty acids, Broccoli, Green tea", "Processed foods, Added sugars, Saturated fats", "Maintain healthy weight, Protect joints from injury", "Low-impact exercises (swimming, cycling)"),
        ("Rheumatoid Arthritis", "A chronic inflammatory disorder affecting many joints, including those in the hands and feet.", "High", "Orthopedics", "Rheumatologist", "Chronic Management", "DMARDs, Biologic agents, Physical therapy", "Methotrexate, Infliximab, Ibuprofen", "Mediterranean diet, Olive oil, Berries", "Red meat, Processed foods, Gluten (for some)", "Early diagnosis and treatment is key", "Balance rest and exercise, Heat/cold therapy"),
        ("Major Depressive Disorder", "A mental health disorder characterized by persistently depressed mood or loss of interest.", "High", "Psychiatry", "Psychiatrist", "Ongoing Treatment", "Psychotherapy (CBT), Antidepressants", "SSRIs (Sertraline, Fluoxetine)", "Complex carbs, Lean protein, Omega-3s", "Alcohol, Excessive caffeine, High sugar", "Seek support early, Stay connected with others", "Maintain a routine, Regular exercise"),
        ("Generalized Anxiety Disorder", "Severe, ongoing anxiety that interferes with daily activities.", "Medium", "Psychiatry", "Psychiatrist", "Ongoing Treatment", "Therapy, Medication, Stress management", "Escitalopram, Buspirone", "Chamomile, Dark chocolate, Yoghurt", "Caffeine, Alcohol, Artificial additives", "Practice mindfulness, Avoid caffeine", "Deep breathing exercises, Yoga"),
        ("Kidney Stones", "A small, hard deposit that forms in the kidneys and is often painful when passed.", "High", "Urology", "Urologist", "1-2 Weeks", "Drinking water, Pain relievers, Lithotripsy", "Tamsulosin, Ibuprofen", "Plenty of water, Citrus juices", "High sodium, High oxalate foods (spinach, nuts)", "Drink 2-3 liters of water daily", "Limit animal protein, Reduce salt"),
        ("Urinary Tract Infection", "An infection in any part of the urinary system, the kidneys, bladder or urethra.", "Medium", "Urology", "Urologist", "3-5 Days", "Antibiotics, Plenty of fluids", "Nitrofurantoin, Ciprofloxacin", "Cranberry juice, Water, Probiotics", "Caffeine, Alcohol, Spicy foods", "Wipe front to back, Empty bladder after intercourse", "Wear cotton underwear"),
        ("Pregnancy Care", "Routine care for expecting mothers.", "Medium", "Gynecology", "Gynecologist", "9 Months (Routine)", "Prenatal vitamins, Regular checkups, Ultrasound", "Folic Acid, Iron supplements", "Folic acid rich foods, Iron, Calcium, Protein", "Raw meat, High-mercury fish, Unpasteurized dairy", "Start prenatal care early", "Avoid alcohol and smoking, Gentle prenatal yoga"),
        ("Polycystic Ovary Syndrome", "A hormonal disorder causing enlarged ovaries with small cysts on the outer edges.", "Medium", "Gynecology", "Gynecologist", "Chronic Management", "Hormonal birth control, Metformin, Lifestyle changes", "Oral contraceptives, Metformin", "High fiber foods, Lean proteins", "Refined carbohydrates, Sugary snacks", "Maintain healthy weight", "Regular exercise to improve insulin resistance"),
        ("Dengue", "A mosquito-borne viral disease occurring in tropical and subtropical areas.", "High", "General Medicine", "General Physician", "7-14 Days", "Hydration, Pain relievers, Blood transfusion (if severe)", "Paracetamol (Avoid Aspirin/Ibuprofen)", "Papaya leaf extract, Coconut water, ORS", "Oily/Fried foods, Spicy foods", "Use mosquito repellents, Eliminate standing water", "Rest completely, Monitor platelet count"),
        ("Malaria", "A disease caused by a plasmodium parasite, transmitted by the bite of infected mosquitoes.", "High", "General Medicine", "General Physician", "7-10 Days", "Antimalarial drugs, Hospitalization if severe", "Artemisinin, Chloroquine", "Fresh fruits, Easy to digest foods", "High fiber foods (hard to digest), Junk food", "Use mosquito nets, Antimalarial prophylaxis", "Keep surroundings clean and dry"),
        ("Typhoid", "A bacterial disease spread through contaminated food and water or close contact.", "High", "General Medicine", "General Physician", "1-2 Weeks", "Antibiotics, Fluid replacement", "Ciprofloxacin, Azithromycin", "Boiled water, Soft bland diet (Porridge)", "Raw vegetables, Spicy foods, High fiber", "Drink safe water, Wash hands before eating", "Ensure proper sanitation"),
        ("Diabetes Mellitus", "A group of diseases that result in too much sugar in the blood.", "Medium", "General Medicine", "Endocrinologist", "Chronic Management", "Insulin therapy, Oral hypoglycemics, Diet control", "Metformin, Insulin, Glimepiride", "Whole grains, Non-starchy vegetables", "Sugary drinks, Refined carbs, Trans fats", "Regular blood sugar monitoring", "Daily exercise, Weight management")
    ]
    
    cursor.executemany('''
        INSERT INTO diseases (name, description, severity, department, specialist, recovery_time, 
                              treatment_options, medicines, diet_to_eat, diet_to_avoid, 
                              preventive_measures, lifestyle_changes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', diseases_data)

    # -------------------------------------------------------------------------
    # SEED 3: ENHANCED HOSPITALS DATA (20 Hospitals with Real Coordinates)
    # -------------------------------------------------------------------------
    hospitals_data = [
        ("Breach Candy Hospital", "Mumbai", "Maharashtra", "400026", "Cardiology, General Medicine, General Surgery", 4.8, "60 A, Bhulabhai Desai Marg, Breach Candy, Mumbai", "+91 22 2366 7788", "info@breachcandyhospital.org", "https://www.breachcandyhospital.org", "24/7", 1, "Star Health, ICICI Lombard, HDFC ERGO, Government Schemes", "https://www.google.com/maps/search/?api=1&query=18.9712,72.8054", 18.9712, 72.8054, "ICU, Blood Bank, 24x7 Pharmacy", "Private", 5000, ""),
        ("KEM Hospital", "Mumbai", "Maharashtra", "400012", "All Departments", 4.2, "Acharya Donde Marg, Parel, Mumbai", "+91 22 2410 7000", "contact@kem.edu", "https://www.kem.edu", "24/7", 1, "Government Schemes, CGHS, ECHS", "https://www.google.com/maps/search/?api=1&query=19.0004,72.8426", 19.0004, 72.8426, "ICU, Blood Bank, Trauma Center", "Government", 500, ""),
        ("Kokilaben Dhirubhai Ambani Hospital", "Mumbai", "Maharashtra", "400053", "Neurology, Orthopedics, Oncology", 4.7, "Rao Saheb Achutrao Patwardhan Marg, Four Bungalows, Andheri West, Mumbai", "+91 22 3099 9999", "info@kokilabenhospital.com", "https://www.kokilabenhospital.com", "24/7", 1, "Star Health, ICICI Lombard, HDFC ERGO, Government Schemes", "https://www.google.com/maps/search/?api=1&query=19.1308,72.8268", 19.1308, 72.8268, "Robotic Surgery, NICU, Advanced Imaging", "Private", 6000, ""),
        ("Tata Memorial Hospital", "Mumbai", "Maharashtra", "400012", "Oncology, General Medicine", 4.8, "Dr E Borges Road, Parel, Mumbai", "+91 22 2417 7000", "msoffice@tmc.gov.in", "https://tmc.gov.in", "24/7", 1, "Government Schemes, CGHS, ECHS", "https://www.google.com/maps/search/?api=1&query=19.0048,72.8435", 19.0048, 72.8435, "Cancer Care, ICU, Research Center", "Government", 1000, ""),
        
        ("AIIMS Delhi", "Delhi", "Delhi", "110029", "All Departments", 4.9, "Sri Aurobindo Marg, Ansari Nagar, New Delhi", "+91 11 2658 8500", "director@aiims.edu", "https://www.aiims.edu", "24/7", 1, "Government Schemes, CGHS, ECHS", "https://www.google.com/maps/search/?api=1&query=28.5672,77.2100", 28.5672, 77.2100, "Research Center, Multi-specialty, ICU", "Government", 200, ""),
        ("Max Super Speciality Hospital", "Delhi", "Delhi", "110017", "Cardiology, Oncology, Orthopedics", 4.6, "1, 2, Press Enclave Marg, Saket, New Delhi", "+91 11 2651 5050", "info.saket@maxhealthcare.com", "https://www.maxhealthcare.in", "24/7", 1, "Star Health, ICICI Lombard, HDFC ERGO, Government Schemes", "https://www.google.com/maps/search/?api=1&query=28.5274,77.2130", 28.5274, 77.2130, "Advanced ICU, Transplant Center", "Private", 5500, ""),
        ("Safdarjung Hospital", "Delhi", "Delhi", "110029", "General Medicine, Orthopedics, Gynecology", 4.1, "Ansari Nagar East, near to AIIMS Metro Station, New Delhi", "+91 11 2616 5060", "ms.sjh@nic.in", "http://www.vmmc-sjh.nic.in", "24/7", 1, "Government Schemes, CGHS, ECHS", "https://www.google.com/maps/search/?api=1&query=28.5685,77.2066", 28.5685, 77.2066, "Trauma Center, Blood Bank, Burns Ward", "Government", 300, ""),
        ("Medanta The Medicity", "Delhi", "Delhi", "122001", "All Departments", 4.7, "CH Baktawar Singh Rd, Sector 38, Gurugram", "+91 124 414 1414", "info@medanta.org", "https://www.medanta.org", "24/7", 1, "Star Health, ICICI Lombard, HDFC ERGO, Government Schemes", "https://www.google.com/maps/search/?api=1&query=28.4395,77.0422", 28.4395, 77.0422, "Air Ambulance, ICU, Transplant Center", "Private", 6500, ""),
        ("Sir Ganga Ram Hospital", "Delhi", "Delhi", "110060", "All Departments", 4.5, "Rajinder Nagar, New Delhi", "+91 11 2575 0000", "gangaram@sgrh.com", "https://www.sgrh.com", "24/7", 1, "Star Health, ICICI Lombard, HDFC ERGO, Government Schemes", "https://www.google.com/maps/search/?api=1&query=28.6379,77.1890", 28.6379, 77.1890, "Multi-specialty, ICU, Blood Bank", "Private", 4500, ""),
        
        ("Narayana Institute of Cardiac Sciences", "Bangalore", "Karnataka", "560099", "Cardiology", 4.8, "258/A, Bommasandra Industrial Area, Hosur Road, Bangalore", "+91 80 7122 2222", "info@narayanahealth.org", "https://www.narayanahealth.org", "24/7", 1, "Star Health, ICICI Lombard, HDFC ERGO, Government Schemes", "https://www.google.com/maps/search/?api=1&query=12.8340,77.6746", 12.8340, 77.6746, "Advanced Cath Labs, Cardiac ICU", "Private", 4500, ""),
        ("Victoria Hospital", "Bangalore", "Karnataka", "560002", "General Medicine, General Surgery", 3.9, "Fort Road, Near City Market, Bangalore", "+91 80 2670 1150", "contact@victoriahospital.in", "https://victoriahospital.in", "24/7", 1, "Government Schemes, CGHS, ECHS", "https://www.google.com/maps/search/?api=1&query=12.9573,77.5730", 12.9573, 77.5730, "Trauma Center, Regional Burn Center", "Government", 400, ""),
        ("Manipal Hospital", "Bangalore", "Karnataka", "560017", "Oncology, Orthopedics, Neurology", 4.5, "98, HAL Old Airport Road, Kodihalli, Bangalore", "+91 80 2502 4444", "info@manipalhospitals.com", "https://www.manipalhospitals.com", "24/7", 1, "Star Health, ICICI Lombard, HDFC ERGO, Government Schemes", "https://www.google.com/maps/search/?api=1&query=12.9616,77.6474", 12.9616, 77.6474, "Robotic Surgery, Comprehensive Cancer Care", "Private", 5000, ""),
        ("NIMHANS", "Bangalore", "Karnataka", "560029", "Psychiatry, Neurology", 4.9, "Hosur Road, Lakkasandra, Wilson Garden, Bangalore", "+91 80 2699 5000", "dirstaff@nimhans.ac.in", "https://nimhans.ac.in", "24/7", 1, "Government Schemes, CGHS, ECHS", "https://www.google.com/maps/search/?api=1&query=12.9426,77.5969", 12.9426, 77.5969, "Brain Museum, Advanced Psychiatry Wards", "Government", 300, ""),
        ("St. John's Medical College Hospital", "Bangalore", "Karnataka", "560034", "All Departments", 4.4, "Sarjapur Road, Bangalore", "+91 80 2206 5000", "sjmc.msoffice@stjohns.in", "https://www.stjohns.in", "24/7", 1, "Star Health, ICICI Lombard, HDFC ERGO, Government Schemes", "https://www.google.com/maps/search/?api=1&query=12.9285,77.6209", 12.9285, 77.6209, "Multi-specialty, NICU, Blood Bank", "Private", 3500, ""),

        ("Apollo Hospitals", "Chennai", "Tamil Nadu", "600006", "All Departments", 4.6, "21, Greams Lane, Off Greams Road, Chennai", "+91 44 2829 0200", "info@apollohospitals.com", "https://www.apollohospitals.com", "24/7", 1, "Star Health, ICICI Lombard, HDFC ERGO, Government Schemes", "https://www.google.com/maps/search/?api=1&query=13.0604,80.2496", 13.0604, 80.2496, "Proton Therapy, Organ Transplant", "Private", 5500, ""),
        ("Rajiv Gandhi Government General Hospital", "Chennai", "Tamil Nadu", "600003", "General Medicine, General Surgery", 4.1, "E.V.R Periyar Salai, Park Town, Chennai", "+91 44 2530 5000", "info@rggh.in", "http://www.mmc.ac.in", "24/7", 1, "Government Schemes, CGHS, ECHS", "https://www.google.com/maps/search/?api=1&query=13.0878,80.2785", 13.0878, 80.2785, "Trauma Center, 24x7 Pharmacy", "Government", 300, ""),
        ("CMC Vellore", "Chennai", "Tamil Nadu", "632004", "All Departments", 4.7, "Ida Scudder Road, Vellore", "+91 416 228 1000", "pro@cmcvellore.ac.in", "https://www.cmch-vellore.edu", "24/7", 1, "Star Health, ICICI Lombard, HDFC ERGO, Government Schemes", "https://www.google.com/maps/search/?api=1&query=12.9247,79.1325", 12.9247, 79.1325, "Multi-specialty, Charity Wards, ICU", "Private", 2500, ""),

        ("SSKM Hospital", "Kolkata", "West Bengal", "700020", "All Departments", 4.0, "244, Acharya Jagadish Chandra Bose Road, Bhowanipore, Kolkata", "+91 33 2223 1589", "msvp_ipgmer@wbhealth.gov.in", "https://www.ipgmer.gov.in", "24/7", 1, "Government Schemes, CGHS, ECHS", "https://www.google.com/maps/search/?api=1&query=22.5396,88.3426", 22.5396, 88.3426, "ICU, Trauma Center", "Government", 300, ""),
        ("Fortis Hospital", "Kolkata", "West Bengal", "700107", "Cardiology, Orthopedics", 4.4, "730, Anandapur, E.M. Bypass Road, Kolkata", "+91 33 6628 4444", "contactus.kolkata@fortishealthcare.com", "https://www.fortishealthcare.com", "24/7", 1, "Star Health, ICICI Lombard, HDFC ERGO, Government Schemes", "https://www.google.com/maps/search/?api=1&query=22.5125,88.3992", 22.5125, 88.3992, "Cardiac ICU, Dialysis Center", "Private", 4800, ""),
        ("Ruby General Hospital", "Kolkata", "West Bengal", "700107", "General Medicine, Cardiology", 4.3, "Kasba Golpark, E.M. Bypass, Kolkata", "+91 33 6606 3636", "ruby@rubyhospital.com", "https://www.rubygeneralhospital.com", "24/7", 1, "Star Health, ICICI Lombard, HDFC ERGO, Government Schemes", "https://www.google.com/maps/search/?api=1&query=22.5085,88.3895", 22.5085, 88.3895, "24x7 Emergency, ICU", "Private", 3500, "")
    ]
    
    cursor.executemany('''
        INSERT INTO hospitals (name, city, state, pincode, department, rating, address, contact, email, website, working_hours, emergency_available, insurance_accepted, google_maps, latitude, longitude, facilities, hospital_type, est_base_cost, image_url)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', hospitals_data)

    conn.commit()
    conn.close()
    print("Database seeded successfully.")

if __name__ == '__main__':
    init_db()
    seed_data()
