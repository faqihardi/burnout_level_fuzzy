import streamlit as st
import numpy as np
import skfuzzy as fuzz
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import pandas as pd
import os

# Import modular fuzzy logic engine
from fuzzy import (
    calculate_burnout, load_rules,
    X_AP, X_SS, X_DSH, X_STH, X_DSL, X_BO,
    AP_PARAMS, SS_PARAMS, DSH_PARAMS, STH_PARAMS, DSL_PARAMS
)

# --- Helper Functions untuk Plotting Output ---
def get_z_rendah_mu(z):
    if z <= 0:
        return 1.0
    elif z >= 70:
        return 0.0
    else:
        return (70.0 - z) / 70.0

def get_z_tinggi_mu(z):
    if z <= 30:
        return 0.0
    elif z >= 100:
        return 1.0
    else:
        return (z - 30.0) / 70.0

def plot_input_membership(x, params, val, title, xlabel, labels):
    fig, ax = plt.subplots(figsize=(6, 3))
    
    # Menentukan warna berdasarkan jenis label
    colors = {labels[0]: '#2ca02c', labels[1]: '#ff7f0e', labels[2]: '#d62728'}
    if 'Kurang' in labels: # Variabel tidur (Sleep Hours) memiliki arti warna berbeda
        colors = {'Kurang': '#d62728', 'Cukup': '#ff7f0e', 'Banyak': '#2ca02c'}
        
    for label, param in params.items():
        if len(param) == 4:
            y = fuzz.trapmf(x, param)
        else:
            y = fuzz.trimf(x, param)
        ax.plot(x, y, label=label, color=colors[label], linewidth=2.5)
        
    # Gambar garis vertikal indikator input user
    ax.axvline(x=val, color='blue', linestyle='--', linewidth=1.5, label=f'Input ({val})')
    
    ax.set_title(title, fontsize=10, fontweight='bold', pad=10)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel('Derajat Keanggotaan (μ)', fontsize=8)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, linestyle=':', alpha=0.6)
    
    plt.tight_layout()
    return fig

def plot_output_membership(x, val, title):
    fig, ax = plt.subplots(figsize=(8, 3.5))
    
    # Hitung nilai mu untuk seluruh sumbu x
    y_rendah = np.array([get_z_rendah_mu(z) for z in x])
    y_tinggi = np.array([get_z_tinggi_mu(z) for z in x])
    
    ax.plot(x, y_rendah, label='Rendah', color='#2ca02c', linewidth=2.5)
    ax.plot(x, y_tinggi, label='Tinggi', color='#d62728', linewidth=2.5)
    
    # Gambar garis vertikal hasil perhitungan burnout
    ax.axvline(x=val, color='blue', linestyle='--', linewidth=1.5, label=f'Output Score ({val:.2f})')
    
    ax.set_title(title, fontsize=11, fontweight='bold', pad=10)
    ax.set_xlabel('Burnout Level (0-100)', fontsize=9)
    ax.set_ylabel('Derajat Keanggotaan (μ)', fontsize=9)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, linestyle=':', alpha=0.6)
    
    plt.tight_layout()
    return fig

def main():
    # --- Konfigurasi Halaman ---
    st.set_page_config(
        page_title="SPK Penentuan Burnout Mahasiswa",
        page_icon="🎓",
        layout="wide"
    )

    # --- CSS Kustom untuk Tampilan Premium (Aesthetics) ---
    st.markdown("""
        <style>
        .main-title {
            font-size: 38px;
            font-weight: 800;
            color: #1E3A8A;
            text-align: center;
            margin-bottom: 5px;
        }
        .subtitle {
            font-size: 18px;
            color: #4B5563;
            text-align: center;
            margin-bottom: 30px;
        }
        .card {
            background-color: rgba(30, 58, 138, 0.08);
            color: inherit;
            padding: 20px;
            border-radius: 12px;
            border-left: 6px solid #1E3A8A;
            margin-bottom: 20px;
            border: 1px solid rgba(30, 58, 138, 0.15);
        }
        .card h3 {
            color: inherit !important;
        }
        .sidebar-header {
            font-size: 20px;
            font-weight: 700;
            color: #1E3A8A;
            margin-bottom: 15px;
        }
        </style>
    """, unsafe_allow_html=True)

    # --- Judul Aplikasi ---
    st.markdown('<div class="main-title">Sistem Pendukung Keputusan Penentuan Tingkat Burnout Mahasiswa</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Menggunakan Metode Fuzzy Tsukamoto (Studi Kasus: Dataset Student Mental Health & Burnout)</div>', unsafe_allow_html=True)

    # --- Sidebar Input Variabel ---
    with st.sidebar:
        st.markdown('<div class="sidebar-header">📥 Input Variabel Mahasiswa</div>', unsafe_allow_html=True)
        st.markdown("Geser slider di bawah ini sesuai dengan kondisi mahasiswa yang ingin dievaluasi:")
        
        ap_val = st.slider("1. Academic Pressure Score (1 - 10)", min_value=1.0, max_value=10.0, value=5.0, step=0.1)
        ss_val = st.slider("2. Social Support Score (1 - 10)", min_value=1.0, max_value=10.0, value=5.0, step=0.1)
        dsh_val = st.slider("3. Daily Study Hours (1 - 10 Jam)", min_value=1.0, max_value=10.0, value=4.0, step=0.1)
        sth_val = st.slider("4. Screen Time Hours (1 - 12 Jam)", min_value=1.0, max_value=12.0, value=6.0, step=0.1)
        dsl_val = st.slider("5. Daily Sleep Hours (1 - 9 Jam)", min_value=1.0, max_value=9.0, value=7.0, step=0.1)
        
        st.markdown("---")
        btn_hitung = st.button("🔮 ANALISIS TINGKAT BURNOUT", use_container_width=True)

    # --- Tampilan Awal Sebelum Tombol Ditekan ---
    if not btn_hitung:
        col1, col2 = st.columns([2, 1])
        with col1:
            st.markdown("""
            <div class="card">
                <h3>Selamat Datang di Sistem Pendukung Keputusan Burnout Mahasiswa</h3>
                <p>Aplikasi ini dirancang untuk mendiagnosis tingkat kejenuhan belajar (burnout) mahasiswa berdasarkan 5 parameter penting:</p>
                <ul>
                    <li><b>Academic Pressure:</b> Tingkat tekanan akademik yang dirasakan.</li>
                    <li><b>Social Support:</b> Ketersediaan dukungan sosial dari keluarga/teman.</li>
                    <li><b>Daily Study Hours:</b> Durasi jam belajar mandiri per hari.</li>
                    <li><b>Screen Time Hours:</b> Durasi interaksi dengan layar digital per hari.</li>
                    <li><b>Daily Sleep Hours:</b> Waktu tidur harian mahasiswa.</li>
                </ul>
                <p>Silakan sesuaikan data input pada panel sebelah kiri lalu tekan tombol <b>"Analisis Tingkat Burnout"</b> untuk memulai perhitungan logika fuzzy.</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Tampilkan 5 rules pertama sebagai contoh
            st.subheader("Sampel Aturan Fuzzy (Rules)")
            rules_df = pd.DataFrame(load_rules()[:10])
            st.dataframe(rules_df, use_container_width=True, hide_index=True)
            
        with col2:
            st.info("💡 **Info Metode:** Sistem ini menggunakan **Fuzzy Tsukamoto** di mana setiap aturan (rule) menghasilkan output tersendiri secara monoton naik atau turun, kemudian digabungkan menggunakan teknik *Weighted Average*.")
            # Gambar visualisasi dekoratif/informasi
            st.image("https://images.unsplash.com/photo-1517486808906-6ca8b3f04846?auto=format&fit=crop&q=80&w=800", caption="Burnout Akademik Mahasiswa")

    # --- Proses Komputasi & Visualisasi Hasil ---
    else:
        # Panggil engine fuzzy Tsukamoto
        results = calculate_burnout(ap_val, ss_val, dsh_val, sth_val, dsl_val)
        score = results['score']
        m_ap = results['memberships']['ap']
        m_ss = results['memberships']['ss']
        m_dsh = results['memberships']['dsh']
        m_sth = results['memberships']['sth']
        m_dsl = results['memberships']['dsl']
        
        # --- Bagian Ringkasan Hasil (Gauge Chart & Summary Card) ---
        st.subheader("📊 Hasil Keputusan Sistem")
        
        col_res1, col_res2 = st.columns([1, 2])
        
        with col_res1:
            # Gauge Chart menggunakan Plotly
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=score,
                domain={'x': [0, 1], 'y': [0, 1]},
                gauge={
                    'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#1E3A8A"},
                    'bar': {'color': "#1E3A8A"},
                    'bgcolor': "white",
                    'borderwidth': 2,
                    'bordercolor': "gray",
                    'steps': [
                        {'range': [0, 30], 'color': '#d4edda'},   # Rendah (Hijau)
                        {'range': [30, 70], 'color': '#fff3cd'},  # Sedang (Kuning)
                        {'range': [70, 100], 'color': '#f8d7da'}  # Tinggi (Merah)
                    ]
                }
            ))
            fig_gauge.update_layout(height=280, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_gauge, use_container_width=True)
            
        with col_res2:
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(f"### Skor Akhir Burnout: **{score:.2f} / 100**")
            
            # Klasifikasi hasil berdasarkan 3 interval rentang skor akhir
            if score >= 70:
                st.error("🚨 **Kategori: TINGKAT BURNOUT TINGGI**")
                st.markdown("""
                **Rekomendasi Tindakan:**
                1. **Kurangi Beban Kerja Akademik:** Segera diskusikan dengan dosen wali atau atur prioritas tugas.
                2. **Batasi Screen Time:** Kurangi waktu bermain gadget di luar kebutuhan kuliah.
                3. **Tingkatkan Waktu Tidur:** Targetkan tidur minimal 7-8 jam per hari secara konsisten.
                4. **Cari Dukungan Profesional:** Sangat disarankan menghubungi konselor kampus atau psikolog segera.
                """)
            elif score >= 30:
                st.warning("⚠️ **Kategori: TINGKAT BURNOUT SEDANG**")
                st.markdown("""
                **Rekomendasi Tindakan:**
                1. **Ambil Waktu Istirahat:** Anda mulai merasakan gejala kejenuhan. Jadwalkan waktu relaksasi secara rutin.
                2. **Perbaiki Pola Tidur:** Kurangi waktu interaksi dengan layar dan pastikan tidur 7-8 jam per hari.
                3. **Evaluasi Gaya Hidup:** Tinjau kembali prioritas akademik dan keseimbangan kehidupan sosial Anda.
                """)
            else:
                st.success("✅ **Kategori: TINGKAT BURNOUT RENDAH (Aman)**")
                st.markdown("""
                **Rekomendasi Tindakan:**
                1. **Pertahankan Rutinitas:** Pola tidur, waktu belajar, dan manajemen stres Anda saat ini sudah sangat baik.
                2. **Evaluasi Berkala:** Tetap pantau kesehatan mental Anda selama masa ujian berlangsung.
                3. **Teruskan Bersosialisasi:** Jaga kualitas dukungan sosial Anda untuk mencegah kejenuhan di masa mendatang.
                """)
                
        # --- Tab Detail Visualisasi ---
        tab1, tab2, tab3 = st.tabs([
            "📈 Visualisasi Fungsi Keanggotaan (Fuzzifikasi)",
            "📋 Aturan Fuzzy Aktif (Inferensi)",
            "📁 Data Semua Aturan (Rules)"
        ])
        
        with tab1:
            st.write("Berikut adalah visualisasi kurva derajat keanggotaan untuk masing-masing variabel input dan output. Garis putus-putus biru merepresentasikan nilai input Anda saat ini:")
            
            # Buat grid plot 2x3 menggunakan Streamlit columns
            col_plot1, col_plot2, col_plot3 = st.columns(3)
            with col_plot1:
                fig1 = plot_input_membership(X_AP, AP_PARAMS, ap_val, "Academic Pressure", "Skor (1-10)", ["Rendah", "Sedang", "Tinggi"])
                st.pyplot(fig1)
                
                fig4 = plot_input_membership(X_STH, STH_PARAMS, sth_val, "Screen Time Hours", "Jam (1-12)", ["Rendah", "Sedang", "Tinggi"])
                st.pyplot(fig4)
                
            with col_plot2:
                fig2 = plot_input_membership(X_SS, SS_PARAMS, ss_val, "Social Support Score", "Skor (1-10)", ["Rendah", "Sedang", "Tinggi"])
                st.pyplot(fig2)
                
                fig5 = plot_input_membership(X_DSL, DSL_PARAMS, dsl_val, "Daily Sleep Hours", "Jam (1-9)", ["Kurang", "Cukup", "Banyak"])
                st.pyplot(fig5)
                
            with col_plot3:
                fig3 = plot_input_membership(X_DSH, DSH_PARAMS, dsh_val, "Daily Study Hours", "Jam (1-10)", ["Rendah", "Sedang", "Tinggi"])
                st.pyplot(fig3)
                
            st.markdown("---")
            st.write("**Fungsi Keanggotaan Output Monoton (Fuzzy Tsukamoto)**")
            fig_out = plot_output_membership(X_BO, score, "Output: Burnout Level")
            st.pyplot(fig_out)

        with tab2:
            st.write("Di bawah ini adalah daftar aturan-aturan (rules) yang **aktif / berkontribusi** dalam perhitungan tingkat burnout mahasiswa ini (aturan yang memiliki nilai α-predicate > 0):")
            
            # Saring rules yang aktif
            active_rules = [r for r in results['rules_evaluated'] if r['alpha'] > 0]
            if active_rules:
                active_rules_df = pd.DataFrame(active_rules)
                active_rules_df = active_rules_df.sort_values(by='alpha', ascending=False)
                # Format dataframe agar lebih bagus dibaca
                active_rules_df.columns = ['ID Aturan', 'Derajat Kebenaran (α)', 'Nilai Z Konsekuen', 'Konsekuen (Burnout)']
                st.dataframe(active_rules_df, use_container_width=True, hide_index=True)
            else:
                st.warning("Tidak ada aturan yang aktif. Periksa kembali parameter input Anda.")
                
        with tab3:
            st.write("Daftar seluruh aturan fuzzy yang dimuat dari file `data/rules.csv`:")
            all_rules = load_rules()
            st.dataframe(pd.DataFrame(all_rules), use_container_width=True, hide_index=True)

if __name__ == "__main__":
    main()