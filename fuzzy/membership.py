import numpy as np
import skfuzzy as fuzz

# Universe of discourse (Semesta Pembicaraan)
# Menggunakan step 0.1 agar kurva mulus saat diplot
X_AP = np.arange(1, 10.1, 0.1)     # Academic Pressure (1-10)
X_SS = np.arange(1, 10.1, 0.1)     # Social Support (1-10)
X_DSH = np.arange(1, 10.1, 0.1)    # Daily Study Hours (1-10)
X_STH = np.arange(1, 12.1, 0.1)    # Screen Time Hours (1-12)
X_DSL = np.arange(1, 9.1, 0.1)     # Daily Sleep Hours (1-9)
X_BO = np.arange(0, 100.1, 0.1)    # Burnout Level (0-100) - Output

# Parameter Himpunan Keanggotaan
AP_PARAMS = {
    "Rendah": [1, 1, 3, 5],       # trapmf
    "Sedang": [3, 5.5, 8],        # trimf
    "Tinggi": [6, 8, 10, 10]      # trapmf
}

SS_PARAMS = {
    "Rendah": [1, 1, 3, 5],       # trapmf
    "Sedang": [3, 5.5, 8],        # trimf
    "Tinggi": [6, 8, 10, 10]      # trapmf
}

DSH_PARAMS = {
    "Rendah": [1, 1, 2, 4],       # trapmf
    "Sedang": [2, 5, 8],          # trimf
    "Tinggi": [6, 8, 10, 10]      # trapmf
}

STH_PARAMS = {
    "Rendah": [1, 1, 3, 6],       # trapmf
    "Sedang": [3, 6, 9],          # trimf
    "Tinggi": [6, 9, 12, 12]      # trapmf
}

DSL_PARAMS = {
    "Kurang": [1, 1, 3, 5],       # trapmf
    "Cukup": [3, 5.5, 8],         # trimf
    "Banyak": [7, 8, 9, 9]        # trapmf
}

# --- Fungsi Output Monoton (Tsukamoto) ---

def get_z_rendah(alpha):
    """
    Himpunan Rendah: Monoton turun dari 70 ke 0.
    Jika alpha = 1 -> z = 0
    Jika alpha = 0 -> z = 70
    Rumus: alpha = (70 - z) / 70  =>  z = 70 - (70 * alpha)
    """
    return 70.0 - (70.0 * alpha)

def get_z_tinggi(alpha):
    """
    Himpunan Tinggi: Monoton naik dari 30 ke 100.
    Jika alpha = 1 -> z = 100
    Jika alpha = 0 -> z = 30
    Rumus: alpha = (z - 30) / 70  =>  z = 30 + (70 * alpha)
    """
    return 30.0 + (70.0 * alpha)

# --- Fungsi Fuzzifikasi (Mendapatkan Derajat Keanggotaan) ---

def get_ap_membership(val):
    rendah = fuzz.interp_membership(X_AP, fuzz.trapmf(X_AP, AP_PARAMS["Rendah"]), val)
    sedang = fuzz.interp_membership(X_AP, fuzz.trimf(X_AP, AP_PARAMS["Sedang"]), val)
    tinggi = fuzz.interp_membership(X_AP, fuzz.trapmf(X_AP, AP_PARAMS["Tinggi"]), val)
    return {"Rendah": rendah, "Sedang": sedang, "Tinggi": tinggi}

def get_ss_membership(val):
    rendah = fuzz.interp_membership(X_SS, fuzz.trapmf(X_SS, SS_PARAMS["Rendah"]), val)
    sedang = fuzz.interp_membership(X_SS, fuzz.trimf(X_SS, SS_PARAMS["Sedang"]), val)
    tinggi = fuzz.interp_membership(X_SS, fuzz.trapmf(X_SS, SS_PARAMS["Tinggi"]), val)
    return {"Rendah": rendah, "Sedang": sedang, "Tinggi": tinggi}

def get_dsh_membership(val):
    rendah = fuzz.interp_membership(X_DSH, fuzz.trapmf(X_DSH, DSH_PARAMS["Rendah"]), val)
    sedang = fuzz.interp_membership(X_DSH, fuzz.trimf(X_DSH, DSH_PARAMS["Sedang"]), val)
    tinggi = fuzz.interp_membership(X_DSH, fuzz.trapmf(X_DSH, DSH_PARAMS["Tinggi"]), val)
    return {"Rendah": rendah, "Sedang": sedang, "Tinggi": tinggi}

def get_sth_membership(val):
    rendah = fuzz.interp_membership(X_STH, fuzz.trapmf(X_STH, STH_PARAMS["Rendah"]), val)
    sedang = fuzz.interp_membership(X_STH, fuzz.trimf(X_STH, STH_PARAMS["Sedang"]), val)
    tinggi = fuzz.interp_membership(X_STH, fuzz.trapmf(X_STH, STH_PARAMS["Tinggi"]), val)
    return {"Rendah": rendah, "Sedang": sedang, "Tinggi": tinggi}

def get_dsl_membership(val):
    kurang = fuzz.interp_membership(X_DSL, fuzz.trapmf(X_DSL, DSL_PARAMS["Kurang"]), val)
    cukup = fuzz.interp_membership(X_DSL, fuzz.trimf(X_DSL, DSL_PARAMS["Cukup"]), val)
    banyak = fuzz.interp_membership(X_DSL, fuzz.trapmf(X_DSL, DSL_PARAMS["Banyak"]), val)
    return {"Kurang": kurang, "Cukup": cukup, "Banyak": banyak}
