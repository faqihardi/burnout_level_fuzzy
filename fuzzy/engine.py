from .membership import (
    get_ap_membership, get_ss_membership, get_dsh_membership,
    get_sth_membership, get_dsl_membership, get_z_rendah, get_z_tinggi
)
from .utils import load_rules

def calculate_burnout(ap_val, ss_val, dsh_val, sth_val, dsl_val, rules_csv_path=None):
    """
    Menghitung tingkat burnout mahasiswa menggunakan metode Fuzzy Tsukamoto.
    
    Parameter:
    - ap_val (float): Academic Pressure (1-10)
    - ss_val (float): Social Support (1-10)
    - dsh_val (float): Daily Study Hours (1-10)
    - sth_val (float): Screen Time Hours (1-12)
    - dsl_val (float): Daily Sleep Hours (1-9)
    - rules_csv_path (str): Path ke file CSV aturan (opsional)
    
    Mengembalikan dictionary berisi skor akhir, detail tiap rule, dan nilai fuzzifikasi.
    """
    # 1. Fuzzifikasi: Menghitung derajat keanggotaan untuk masing-masing variabel
    mu_ap = get_ap_membership(ap_val)
    mu_ss = get_ss_membership(ss_val)
    mu_dsh = get_dsh_membership(dsh_val)
    mu_sth = get_sth_membership(sth_val)
    mu_dsl = get_dsl_membership(dsl_val)
    
    # Mapping nama kolom di CSV ke dictionary hasil fuzzifikasi
    membership_map = {
        'Academic_Pressure': mu_ap,
        'Social_Support': mu_ss,
        'Daily_Study_Hours': mu_dsh,
        'Screen_Time_Hours': mu_sth,
        'Daily_Sleep_Hours': mu_dsl
    }
    
    # 2. Muat aturan dari CSV
    rules = load_rules(rules_csv_path)
    
    sum_alpha_z = 0.0
    sum_alpha = 0.0
    rule_results = []
    
    # 3. Proses Inferensi (Tsukamoto)
    for rule in rules:
        alphas = []
        
        # Evaluasi antecedents (kondisi/input)
        for col_name, mu_dict in membership_map.items():
            category = rule[col_name]
            if category: # Jika kolom tidak kosong pada CSV aturan
                # Ambil derajat keanggotaan untuk kategori tersebut
                val = mu_dict.get(category, 0.0)
                alphas.append(val)
        
        # Nilai alpha-predicate (minimum dari seluruh antecedent)
        if alphas:
            alpha = min(alphas)
        else:
            alpha = 0.0
            
        # Hitung nilai Z konsekuen berdasarkan fungsi monoton output
        consequent = rule['Burnout_Level']
        if consequent == 'Tinggi':
            z = get_z_tinggi(alpha)
        elif consequent == 'Rendah':
            z = get_z_rendah(alpha)
        else:
            z = 0.0
            
        sum_alpha_z += alpha * z
        sum_alpha += alpha
        
        rule_results.append({
            'Rule_ID': rule['Rule_ID'],
            'alpha': alpha,
            'z': z,
            'consequent': consequent
        })
        
    # 4. Defuzzifikasi (Weighted Average)
    if sum_alpha == 0.0:
        # Fallback jika tidak ada aturan yang terpicu (alpha semua rule = 0)
        # Defaults ke nilai tengah/aman (misal 50.0 atau 0.0)
        burnout_score = 0.0
    else:
        burnout_score = sum_alpha_z / sum_alpha
        
    return {
        'score': burnout_score,
        'sum_alpha': sum_alpha,
        'rules_evaluated': rule_results,
        'memberships': {
            'ap': mu_ap,
            'ss': mu_ss,
            'dsh': mu_dsh,
            'sth': mu_sth,
            'dsl': mu_dsl
        }
    }
