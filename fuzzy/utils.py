import csv
import os

def load_rules(csv_path=None):
    """
    Membaca rancangan aturan fuzzy dari file CSV.
    Mengembalikan list of dictionary berisi aturan-aturan.
    """
    if csv_path is None:
        # Mengatur path default relatif terhadap folder project
        current_dir = os.path.dirname(os.path.abspath(__file__))
        csv_path = os.path.join(current_dir, '..', 'data', 'rules.csv')
        csv_path = os.path.abspath(csv_path)
    
    rules = []
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"File CSV aturan tidak ditemukan di: {csv_path}")
        
    with open(csv_path, mode='r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            rules.append({
                'Rule_ID': row['Rule_ID'].strip(),
                'Academic_Pressure': row['Academic_Pressure'].strip() if row['Academic_Pressure'].strip() else None,
                'Social_Support': row['Social_Support'].strip() if row['Social_Support'].strip() else None,
                'Daily_Study_Hours': row['Daily_Study_Hours'].strip() if row['Daily_Study_Hours'].strip() else None,
                'Screen_Time_Hours': row['Screen_Time_Hours'].strip() if row['Screen_Time_Hours'].strip() else None,
                'Daily_Sleep_Hours': row['Daily_Sleep_Hours'].strip() if row['Daily_Sleep_Hours'].strip() else None,
                'Burnout_Level': row['Burnout_Level'].strip()
            })
    return rules
