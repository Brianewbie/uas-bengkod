import os
from html import escape
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Prediksi Keinginan Pindah Kerja — UAS Bengkel Koding DS",
    page_icon=":material/analytics:",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best_model_pipeline.joblib")
META_PATH = os.path.join(BASE_DIR, "model_metadata.json")

@st.cache_resource
def load_model_and_metadata():
    model = joblib.load(MODEL_PATH)
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


def build_presets(city_ipk_map: dict) -> dict:
    default_city_low = "K21" if "K21" in city_ipk_map else list(city_ipk_map.keys())[0]
    default_city_high = "K103" if "K103" in city_ipk_map else list(city_ipk_map.keys())[0]
    return {
        "Default (Median Peserta)": {
            "kode_kota": default_city_high,
            "indeks_pembangunan_kota": float(city_ipk_map.get(default_city_high, 0.92)),
            "jenis_kelamin": "Laki-laki",
            "jarak_rumah_ke_kantor_km": 30.0,
            "pendidikan": "S1",
            "jurusan": "STEM",
            "status_kuliah": "Tidak kuliah",
            "sertifikasi_it": "Tidak Ada",
            "kegiatan_ekstrakurikuler": "Olahraga",
            "pengalaman_relevan": "Ada",
            "lama_pengalaman_thn": 8.0,
            "jeda_pindah_kerja_thn": 1.0,
            "ukuran_perusahaan": "50-99",
            "tipe_perusahaan": "Swasta (PT)",
            "estimasi_gaji_bulanan_juta": 18.0,
            "persentase_kenaikan_gaji": 11.5,
            "skor_kepuasan_kerja": 70.0,
            "sumber_info": "LinkedIn",
            "skor_tes_awal": 62.0,
            "jam_pelatihan": 48.0,
            "jumlah_modul_selesai": 6.0,
            "akses_lamaran_linkedin": "Kadang"
        },
        "Profil Risiko Tinggi (Aktif Cari Kerja)": {
            "kode_kota": default_city_low,
            "indeks_pembangunan_kota": float(city_ipk_map.get(default_city_low, 0.624)),
            "jenis_kelamin": "Laki-laki",
            "jarak_rumah_ke_kantor_km": 42.0,
            "pendidikan": "S1",
            "jurusan": "STEM",
            "status_kuliah": "Kuliah penuh waktu",
            "sertifikasi_it": "Data Science Bootcamp",
            "kegiatan_ekstrakurikuler": "Seni",
            "pengalaman_relevan": "Tidak ada",
            "lama_pengalaman_thn": 2.0,
            "jeda_pindah_kerja_thn": 0.0,
            "ukuran_perusahaan": "Tidak Diketahui",
            "tipe_perusahaan": "Tidak Diketahui",
            "estimasi_gaji_bulanan_juta": 7.2,
            "persentase_kenaikan_gaji": 1.8,
            "skor_kepuasan_kerja": 38.0,
            "sumber_info": "LinkedIn",
            "skor_tes_awal": 68.0,
            "jam_pelatihan": 56.0,
            "jumlah_modul_selesai": 7.0,
            "akses_lamaran_linkedin": "Sering"
        },
        "Profil Loyal / Risiko Rendah": {
            "kode_kota": default_city_high,
            "indeks_pembangunan_kota": float(city_ipk_map.get(default_city_high, 0.92)),
            "jenis_kelamin": "Perempuan",
            "jarak_rumah_ke_kantor_km": 12.0,
            "pendidikan": "S2",
            "jurusan": "STEM",
            "status_kuliah": "Tidak kuliah",
            "sertifikasi_it": "Tidak Ada",
            "kegiatan_ekstrakurikuler": "Relawan",
            "pengalaman_relevan": "Ada",
            "lama_pengalaman_thn": 15.0,
            "jeda_pindah_kerja_thn": 4.0,
            "ukuran_perusahaan": "1000-4999",
            "tipe_perusahaan": "Swasta (PT)",
            "estimasi_gaji_bulanan_juta": 29.5,
            "persentase_kenaikan_gaji": 16.5,
            "skor_kepuasan_kerja": 85.0,
            "sumber_info": "Website kampus",
            "skor_tes_awal": 74.0,
            "jam_pelatihan": 64.0,
            "jumlah_modul_selesai": 8.0,
            "akses_lamaran_linkedin": "Tidak Pernah"
        }
    }


def explain_individual_factors(row_dict: dict) -> tuple[list[str], list[str]]:
    risk_factors = []
    retention_factors = []

    if row_dict["akses_lamaran_linkedin"] == "Sering":
        risk_factors.append("Frekuensi akses lowongan LinkedIn **Sering** (indikator aktif mencari peluang baru).")
    elif row_dict["akses_lamaran_linkedin"] == "Tidak Pernah":
        retention_factors.append("Tidak pernah mengakses lowongan kerja di LinkedIn.")

    if row_dict["skor_kepuasan_kerja"] < 55:
        risk_factors.append(f"Skor kepuasan kerja relatif rendah (**{row_dict['skor_kepuasan_kerja']:.1f}/90**).")
    elif row_dict["skor_kepuasan_kerja"] >= 72:
        retention_factors.append(f"Skor kepuasan kerja tinggi (**{row_dict['skor_kepuasan_kerja']:.1f}/90**).")

    if row_dict["indeks_pembangunan_kota"] < 0.72:
        risk_factors.append(f"Indeks pembangunan kota rendah (**{row_dict['indeks_pembangunan_kota']:.3f}**) memicu mobilitas karier.")
    elif row_dict["indeks_pembangunan_kota"] >= 0.88:
        retention_factors.append(f"Berdomisili di kota dengan indeks pembangunan tinggi (**{row_dict['indeks_pembangunan_kota']:.3f}**).")

    if row_dict["persentase_kenaikan_gaji"] < 5.0:
        risk_factors.append(f"Persentase kenaikan gaji rendah (**{row_dict['persentase_kenaikan_gaji']:.1f}%**).")
    elif row_dict["persentase_kenaikan_gaji"] >= 12.0:
        retention_factors.append(f"Kenaikan gaji kompetitif (**{row_dict['persentase_kenaikan_gaji']:.1f}%**).")

    if row_dict["ukuran_perusahaan"] == "Tidak Diketahui" or row_dict["tipe_perusahaan"] == "Tidak Diketahui":
        risk_factors.append("Belum terikat pada perusahaan formal saat ini (`Tidak Diketahui`).")
    else:
        retention_factors.append(f"Bekerja aktif pada institusi **{row_dict['tipe_perusahaan']}** (skala **{row_dict['ukuran_perusahaan']}**).")

    if row_dict["pengalaman_relevan"] == "Tidak ada":
        risk_factors.append("Belum memiliki pengalaman relevan (*career switcher* menuju bidang Data Science).")
    else:
        retention_factors.append("Sudah memiliki pengalaman relevan di bidangnya.")

    if row_dict["status_kuliah"] == "Kuliah penuh waktu":
        risk_factors.append("Sedang menempuh **Kuliah penuh waktu** dan mempersiapkan karier baru.")

    return risk_factors, retention_factors


DATA_PATH = os.path.join(BASE_DIR, "UAS_DS_BENGKOD.csv")
TARGET = "ingin_pindah_kerja"


@st.cache_data
def overview_data(path, modified_ns):
    """Gunakan waktu modifikasi sebagai kunci cache saat CSV diganti."""
    raw = pd.read_csv(path)
    unique = raw.drop(columns="id_peserta").drop_duplicates()
    groups = pd.DataFrame({
        TARGET: unique[TARGET],
        "Lowongan LinkedIn": unique["akses_lamaran_linkedin"].str.strip().str.capitalize(),
        "Kepuasan kerja": pd.cut(unique["skor_kepuasan_kerja"],
                                [-np.inf, 55, 72, np.inf], right=False,
                                labels=["Di bawah 55", "55 hingga <72", "72 ke atas"]),
        "Pengalaman relevan": unique["pengalaman_relevan"].str.strip().str.capitalize()
    })
    return len(raw), int(raw[TARGET].sum()), groups, raw.head(10).copy()


def count_id(n):
    return f"{n:,}".replace(",", ".")


def percent_id(value):
    return f"{value:.2%}".replace(".", ",")


def class_chart(total, positive):
    rate = positive / total
    st.html(f"""
        <div class="class-ring" style="background:conic-gradient(#08796f {rate:.6%}, #203f59 0)">
          <div><strong>{percent_id(rate)}</strong><small>Ingin pindah</small></div>
        </div>
        <div class="chart-line"><span><i></i>Ingin pindah</span>
          <b>{count_id(positive)} · {percent_id(rate)}</b></div>
        <div class="chart-line"><span><i style="background:#203f59"></i>Tidak ingin pindah</span>
          <b>{count_id(total-positive)} · {percent_id(1-rate)}</b></div>
    """)


def show_overview():
    if not os.path.isfile(DATA_PATH):
        st.warning("Salin UAS_DS_BENGKOD.csv ke folder aplikasi untuk melihat ringkasan.")
        return
    total, positive, groups, preview = overview_data(DATA_PATH, os.stat(DATA_PATH).st_mtime_ns)
    with st.expander("Informasi dataset dan pratinjau 10 baris pertama", expanded=False):
        stats = [
            ("Baris awal", total),
            ("Kolom awal", len(preview.columns)),
            ("Profil unik", len(groups)),
            ("Fitur model", len(meta["feature_order"])),
        ]
        for col, (label, value) in zip(st.columns(4), stats):
            col.metric(label, count_id(value))
        st.caption(f"Sebanyak {count_id(total - len(groups))} baris duplikat dihapus "
                   "dengan membandingkan semua kolom kecuali ID peserta.")
        st.dataframe(preview, hide_index=True, width="stretch", height=390)
        st.caption("Tabel menampilkan data asli sebelum pembersihan. Geser ke kanan untuk melihat seluruh kolom.")
    with st.expander("Sebelum dan sesudah preprocessing"):
        comparison = pd.DataFrame([
            ("Jumlah baris", count_id(total), count_id(len(groups))),
            ("Fitur prediktor", str(len(preview.columns) - 1), str(len(meta["feature_order"]))),
            ("Duplikat tanpa ID", count_id(total - len(groups)), "0"),
            ("Status pengajuan resign", "Digunakan sebagai fitur", "Dihapus untuk mencegah kebocoran data"),
            ("Ketidakseimbangan kelas", "Belum ditangani", "SMOTE hanya pada data latih"),
        ], columns=["Aspek", "Sebelum", "Sesudah"])
        st.table(comparison, hide_index=True)
        st.caption("Jumlah baris dihitung sebelum SMOTE. Jumlah fitur tidak mencakup target dan dihitung sebelum encoding.")
    left, right = st.columns([1, 1.4])
    with left.container(border=True, key="panel_target"):
        section(1, "Minat pindah kerja")
        st.caption("Label aktual setelah duplikat dihapus")
        class_chart(len(groups), int(groups[TARGET].sum()))
    with right.container(border=True, key="panel_segments"):
        section(2, "Minat pindah per kelompok")
        options = list(groups.columns[1:])
        field = st.segmented_control("Kelompok peserta", options, default=options[0],
                                     label_visibility="collapsed") or options[0]
        summary = groups.groupby(field, observed=True)[TARGET].agg(["size", "mean"])
        if field == options[0]:
            summary = summary.reindex(["Tidak pernah", "Kadang", "Sering"]).dropna()
            st.caption("Frekuensi melihat lowongan di LinkedIn")
        elif field == options[1]:
            st.caption("Skor kepuasan kerja")
        else:
            st.caption("Pengalaman kerja yang relevan di bidang data atau IT")
        for name, row in summary.iterrows():
            rate = row["mean"]
            st.html(f"""
                <div class="chart-line"><span>{escape(str(name))} · {count_id(int(row['size']))} profil</span>
                    <b>{percent_id(rate)}</b></div>
                <div class="rate-track"><div style="width:{rate:.6%}"></div></div>
            """)
        st.caption("Batang menunjukkan persentase yang ingin pindah di setiap kelompok.")
    st.caption(f"Data awal · {count_id(positive)} dari {count_id(total)} baris ({percent_id(positive/total)}) "
               "berlabel ingin pindah. Grafik menggunakan data setelah deduplikasi tanpa ID peserta.")


# ==================== MAIN UI ====================
if not os.path.exists(MODEL_PATH) or not os.path.exists(META_PATH):
    st.error("File `best_model_pipeline.joblib` atau `model_metadata.json` belum ditemukan. Jalankan Notebook terlebih dahulu.")
    st.stop()

model, meta = load_model_and_metadata()
city_ipk_map = meta["city_ipk_map"]
presets = build_presets(city_ipk_map)

st.html("""
<style>
.stMainBlockContainer {max-width: 1180px; padding: 4.4rem 3rem 4rem;}
.mast {display:flex; align-items:center; gap:16px;}
.stMain .mast h1, .stMain .section-title h2 {padding:0 !important; margin:0 !important;}
.mark {display:flex; align-items:end; justify-content:center; gap:4px;
       background:#10364b; border-radius:12px; padding:14px; height:54px; width:54px; flex:none;}
.mark i {width:6px; background:#72dfcd; border-radius:2px;}
.mark i:first-child {height:40%}
.mark i:nth-child(2) {height:70%}
.mark i:last-child {height:100%; background:white;}
.mast h1 {font-size:1.95rem; letter-spacing:-.04em; padding:0; line-height:1.18;}
.stMain .mast p {color:#50667a; font-size:.94rem; margin:5px 0 0;}
.stTabs [role="tablist"] {gap:1.8rem;}
.stTabs [role="tab"] p {font-weight:600; font-size:.96rem;}
.stTabs [role="tabpanel"] {padding-top:1.35rem;}
[class*="st-key-panel_"] {background:white; padding:1.35rem 1.55rem; border-radius:12px;}
.section-title {display:flex; align-items:center; gap:12px;}
.section-title span {font-size:.84rem; font-weight:650; color:#08796f; letter-spacing:.06em;
                     border-right:1px solid #ccdce1; padding-right:12px;}
.section-title h2 {font-size:1.18rem; padding:0; letter-spacing:-.02em;}
.stMain h3 {font-size:1.25rem; letter-spacing:-.02em;}
.stMain [data-testid="stWidgetLabel"] p {font-weight:500;}
.stMain [data-baseweb="select"] > div, .stMain [data-baseweb="input"] {background:#f8fafc;}
.stMain [data-testid="stBaseButton-primary"] {padding:.58rem 1.6rem;}


.class-ring, .class-ring div {display:grid; place-content:center; border-radius:50%; text-align:center;}
.class-ring {width:164px; height:164px; margin:0 auto 18px;}
.class-ring div {width:128px; height:128px; background:white; color:#50667a;}
.class-ring strong {font-size:1.55rem; color:#172f46;}
.chart-line {display:flex; justify-content:space-between; gap:6px; flex-wrap:wrap;}
.chart-line {font-size:.92rem; padding:4px 0;}
.chart-line i {display:inline-block; width:10px; height:10px; border-radius:3px; background:#08796f; margin-right:8px;}
.rate-track {background:#edf2f5; height:10px; margin-top:5px; border-radius:5px;}
.rate-track div {background:#08796f; height:100%; border-radius:5px;}
.eval-name,.eval-note,.eval-legend,.eval-metrics {color:#50667a; font-size:.91rem;}
.eval-metrics {display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-top:16px;}
.eval-metrics strong {display:block;color:#172f46;font-size:1.65rem;letter-spacing:-.04em;}
.eval-metrics div:last-child strong {color:#08796f;}
.eval-grid {display:grid;grid-template-columns:1.25fr 1fr;gap:16px;}
.eval-box {background:white;border:1px solid #d9e3e9;border-radius:12px;padding:1.35rem 1.55rem;}
.eval-legend,.eval-note {margin-top:14px;}
.eval-legend {display:flex;gap:12px;flex-wrap:wrap;font-size:.84rem;}
.eval-legend i {display:inline-block;width:10px;height:10px;margin-right:5px;border-radius:2px;}
.eval-group {margin-top:12px;font-size:.91rem;}
.eval-bar,.eval-feature {display:grid;align-items:center;gap:12px;font-variant-numeric:tabular-nums;}
.eval-bar {grid-template-columns:1fr 4rem;font-size:.83rem;text-align:right;}
.eval-bar div {background:#f0f4f7;border-radius:3px;}
.eval-bar i {display:block;height:9px;border-radius:3px;}
.eval-matrix {display:grid;grid-template-columns:auto 1fr 1fr;text-align:center;align-items:center;gap:6px;margin-top:14px;font-size:.85rem;}
.eval-matrix b {background:#edf2f5;padding:12px 0;border-radius:6px;font-size:1.35rem;}
.eval-matrix small {display:block;font-weight:500;font-size:.75rem;}
.eval-matrix .correct {background:#08796f;color:white;}
.eval-feature {grid-template-columns:12rem 1fr 4.5rem;font-size:.93rem;}
.eval-feature b {text-align:right;}
.eval-feature .rate-track {margin:0;}
@media (max-width: 900px) {
  .eval-grid {grid-template-columns:1fr;}
  .eval-box {padding:1rem;}
}
@media (max-width: 600px) {
  .eval-metrics {grid-template-columns:repeat(2,1fr);}
  .eval-feature {grid-template-columns:1fr auto;gap:6px;}
  .eval-feature .rate-track {grid-column:1/-1;grid-row:2;}
}
@media (max-width: 760px) {
  [data-testid="stHorizontalBlock"]:has(.class-ring) {flex-direction:column;}
  [data-testid="stHorizontalBlock"]:has(.class-ring) > [data-testid="stColumn"] {width:100%; flex:auto;}


  .stMainBlockContainer {padding:4rem 1rem 3rem;}
  .mast h1 {font-size:1.45rem;}
  .stMain .mast p {font-size:.85rem;}
  .mark {display:none;}
  .stTabs [role="tablist"] {gap:1rem;}
  [class*="st-key-panel_"] {padding:1rem;}
}
</style>
""")

def section(number, title):
    st.html(f'<div class="section-title"><span>{number}</span><h2>{title}</h2></div>')


st.html("""
    <div class="mast">
      <div class="mark" aria-hidden="true"><i></i><i></i><i></i></div>
      <div><h1>Prediksi pindah kerja</h1>
      <p>Analisis minat pindah kerja peserta pelatihan Data Science</p></div>
    </div>
""")


def reset_prediction():
    # ID baru membuat Streamlit memakai nilai awal tanpa mengubah filter Dataset.
    st.session_state.form_id += 1


form_id = st.session_state.setdefault("form_id", 0)
threshold = 0.50

tab_overview, tab_pred, tab_eval = st.tabs(["Dataset", "Prediksi", "Evaluasi Model"])

with tab_overview:
    show_overview()

# ==================== TAB 2: PREDIKSI INDIVIDU ====================
with tab_pred:
    with st.container(border=True, key="panel_profile"):
        title, example = st.columns([1.6, 1], vertical_alignment="center")
        with title:
            section(1, "Profil peserta")
        examples = {f"Contoh · {name}": values for name, values in presets.items()}
        selected_preset = example.selectbox(
            "Profil contoh", list(examples), key=f"{form_id}:selected_preset", index=0, label_visibility="collapsed"
        )
        pvals = examples[selected_preset]
        profile_id = f"{form_id}:{selected_preset}"
        st.caption("Pilih profil contoh, lalu sesuaikan nilainya. Model menggunakan semua 22 isian.")
        t5, w8, w1 = st.columns(3)
        with t5:
            li_opts = ["Tidak Pernah", "Kadang", "Sering"]
            akses_lamaran_linkedin = st.selectbox(
                "Lihat lowongan LinkedIn", key=f"{profile_id}:akses_lamaran_linkedin", options=li_opts, index=li_opts.index(pvals["akses_lamaran_linkedin"])
            )
        with w8:
            skor_kepuasan_kerja = st.slider(
                "Kepuasan kerja (30–90)", key=f"{profile_id}:skor_kepuasan_kerja", min_value=30.0, max_value=90.0,
                value=float(pvals["skor_kepuasan_kerja"]), step=0.5
            )
        with w1:
            rel_opts = ["Ada", "Tidak ada"]
            pengalaman_relevan = st.selectbox(
                "Pengalaman relevan", key=f"{profile_id}:pengalaman_relevan", options=rel_opts, index=rel_opts.index(pvals["pengalaman_relevan"])
            )

    with st.expander("Periksa atau ubah 19 isian lainnya"):
        st.markdown("**Domisili dan identitas**")
        col_city, col_ipk, col_jk = st.columns(3)
        city_options = sorted(list(city_ipk_map.keys()))
        default_city_idx = city_options.index(pvals["kode_kota"]) if pvals["kode_kota"] in city_options else 0

        with col_city:
            kode_kota = st.selectbox("Kode kota", key=f"{profile_id}:kode_kota", options=city_options, index=default_city_idx)
        suggested_ipk = float(city_ipk_map.get(kode_kota, pvals["indeks_pembangunan_kota"]))
        with col_ipk:
            indeks_pembangunan_kota = st.number_input(
                "Indeks pembangunan kota", key=f"{profile_id}:indeks_pembangunan_kota:{kode_kota}",
                min_value=0.40, max_value=1.00, value=round(suggested_ipk, 3), step=0.005, format="%.3f",
                help="Otomatis terisi sesuai median kota terpilih, namun tetap dapat disesuaikan."
            )
        with col_jk:
            jk_opts = ["Laki-laki", "Perempuan", "Lainnya", "Tidak Diketahui"]
            jenis_kelamin = st.selectbox("Jenis kelamin", key=f"{profile_id}:jenis_kelamin", options=jk_opts, index=jk_opts.index(pvals["jenis_kelamin"]))

        st.markdown("**Pendidikan dan kegiatan**")
        e1, e2, e3 = st.columns(3)
        with e1:
            pend_opts = ["SD", "SMA", "S1", "S2", "S3", "Tidak Diketahui"]
            pendidikan = st.selectbox("Pendidikan terakhir", key=f"{profile_id}:pendidikan", options=pend_opts, index=pend_opts.index(pvals["pendidikan"]))
        with e2:
            jur_opts = ["STEM", "Bisnis", "Humaniora", "Seni", "Lainnya", "Tanpa jurusan", "Tidak Diketahui"]
            jurusan = st.selectbox("Jurusan", key=f"{profile_id}:jurusan", options=jur_opts, index=jur_opts.index(pvals["jurusan"]))
        with e3:
            kul_opts = ["Tidak kuliah", "Kuliah paruh waktu", "Kuliah penuh waktu", "Tidak Diketahui"]
            status_kuliah = st.selectbox("Status kuliah", key=f"{profile_id}:status_kuliah", options=kul_opts, index=kul_opts.index(pvals["status_kuliah"]))
        e4, e5 = st.columns(2)
        with e4:
            cert_opts = meta["feature_schema"]["sertifikasi_it"]["options"]
            cert_idx = cert_opts.index(pvals["sertifikasi_it"]) if pvals["sertifikasi_it"] in cert_opts else 0
            sertifikasi_it = st.selectbox("Sertifikasi IT", key=f"{profile_id}:sertifikasi_it", options=cert_opts, index=cert_idx)
        with e5:
            eks_opts = ["Tidak Ada", "Olahraga", "Seni", "Relawan"]
            kegiatan_ekstrakurikuler = st.selectbox(
                "Ekstrakurikuler", key=f"{profile_id}:kegiatan_ekstrakurikuler", options=eks_opts, index=eks_opts.index(pvals["kegiatan_ekstrakurikuler"])
            )

        st.markdown("**Pekerjaan dan penghasilan**")
        w2, w3 = st.columns(2)
        with w2:
            lama_pengalaman_thn = st.slider(
                "Pengalaman kerja (tahun)", key=f"{profile_id}:lama_pengalaman_thn", help="0 untuk kurang dari setahun, 21 untuk lebih dari 20 tahun.", min_value=0.0, max_value=21.0,
                value=float(pvals["lama_pengalaman_thn"]), step=1.0
            )
        with w3:
            jeda_pindah_kerja_thn = st.slider(
                "Jeda pindah kerja (tahun)", key=f"{profile_id}:jeda_pindah_kerja_thn", help="0 jika belum pernah pindah, 5 untuk lebih dari 4 tahun.", min_value=0.0, max_value=5.0,
                value=float(pvals["jeda_pindah_kerja_thn"]), step=1.0
            )
        w4, w5, w6 = st.columns(3)
        with w4:
            uk_opts = ["<10", "10-49", "50-99", "100-500", "500-999", "1000-4999", "5000-9999", "10000+", "Tidak Diketahui"]
            ukuran_perusahaan = st.selectbox(
                "Jumlah karyawan", key=f"{profile_id}:ukuran_perusahaan", options=uk_opts, index=uk_opts.index(pvals["ukuran_perusahaan"])
            )

        with w5:
            tp_opts = ["Swasta (PT)", "Startup berpendanaan", "Startup tahap awal", "Sektor publik", "LSM", "Lainnya", "Tidak Diketahui"]
            tipe_perusahaan = st.selectbox(
                "Jenis perusahaan", key=f"{profile_id}:tipe_perusahaan", options=tp_opts, index=tp_opts.index(pvals["tipe_perusahaan"])
            )
        with w6:
            estimasi_gaji_bulanan_juta = st.number_input(
                "Gaji bulanan (juta Rp)", key=f"{profile_id}:estimasi_gaji_bulanan_juta", min_value=1.0, max_value=50.0,
                value=float(pvals["estimasi_gaji_bulanan_juta"]), step=0.5
            )
        w7, col_jarak = st.columns(2)
        with w7:
            persentase_kenaikan_gaji = st.slider(
                "Kenaikan gaji (%)", key=f"{profile_id}:persentase_kenaikan_gaji", min_value=0.0, max_value=20.0,
                value=float(pvals["persentase_kenaikan_gaji"]), step=0.2
            )
        with col_jarak:
            jarak_rumah_ke_kantor_km = st.slider(
                "Jarak ke kantor (km)", key=f"{profile_id}:jarak_rumah_ke_kantor_km", min_value=1.0, max_value=60.0,
                value=float(pvals["jarak_rumah_ke_kantor_km"]), step=1.0
            )

        st.markdown("**Pelatihan**")
        t1, t2, t3 = st.columns(3)
        with t1:
            src_opts = ["LinkedIn", "Instagram", "Teman", "Website kampus", "Iklan", "Tidak Diketahui"]
            sumber_info = st.selectbox("Sumber informasi pelatihan", key=f"{profile_id}:sumber_info", options=src_opts, index=src_opts.index(pvals["sumber_info"]))
        with t2:
            skor_tes_awal = st.number_input(
                "Skor tes awal (0–100)", key=f"{profile_id}:skor_tes_awal", min_value=0.0, max_value=100.0,
                value=float(pvals["skor_tes_awal"]), step=1.0
            )
        with t3:
            jam_pelatihan = st.number_input(
                "Durasi pelatihan (jam)", key=f"{profile_id}:jam_pelatihan", min_value=1.0, max_value=336.0,
                value=float(pvals["jam_pelatihan"]), step=2.0
            )
        jumlah_modul_selesai = st.number_input(
            "Modul selesai", key=f"{profile_id}:jumlah_modul_selesai", min_value=0, max_value=45,
            value=int(pvals["jumlah_modul_selesai"]), step=1
        )

    note, reset, action = st.columns([2, 1, 1.2], vertical_alignment="center")
    note.caption(f"{meta['best_model_name']} · Ambang keputusan {threshold:.0%}")
    reset.button("Reset", on_click=reset_prediction, width="stretch",
                 help="Kembalikan profil dan semua isian ke nilai awal.")
    predict_clicked = action.button("Jalankan prediksi", type="primary", width="stretch")

    if predict_clicked:
        input_record = {
            "kode_kota": kode_kota,
            "indeks_pembangunan_kota": float(indeks_pembangunan_kota),
            "jenis_kelamin": jenis_kelamin,
            "pengalaman_relevan": pengalaman_relevan,
            "status_kuliah": status_kuliah,
            "pendidikan": pendidikan,
            "jurusan": jurusan,
            "lama_pengalaman_thn": float(lama_pengalaman_thn),
            "ukuran_perusahaan": ukuran_perusahaan,
            "tipe_perusahaan": tipe_perusahaan,
            "jeda_pindah_kerja_thn": float(jeda_pindah_kerja_thn),
            "jam_pelatihan": float(jam_pelatihan),
            "sumber_info": sumber_info,
            "skor_tes_awal": float(skor_tes_awal),
            "jumlah_modul_selesai": int(jumlah_modul_selesai),
            "skor_kepuasan_kerja": float(skor_kepuasan_kerja),
            "persentase_kenaikan_gaji": float(persentase_kenaikan_gaji),
            "jarak_rumah_ke_kantor_km": float(jarak_rumah_ke_kantor_km),
            "kegiatan_ekstrakurikuler": kegiatan_ekstrakurikuler,
            "akses_lamaran_linkedin": akses_lamaran_linkedin,
            "estimasi_gaji_bulanan_juta": float(estimasi_gaji_bulanan_juta),
            "sertifikasi_it": sertifikasi_it
        }
        input_df = pd.DataFrame([input_record])[meta["feature_order"]]

        proba_move = float(model.predict_proba(input_df)[0, 1])
        pred_label = int(proba_move >= threshold)

        with st.container(border=True, key="panel_result"):
            st.caption("HASIL PREDIKSI")
            st.subheader("Cenderung ingin pindah kerja" if pred_label == 1 else "Cenderung bertahan")
            st.metric("Peluang ingin pindah", percent_id(proba_move))
            st.html(f"""
                <div style="position:relative;background:#dde8ed;border-radius:5px;height:10px">
                  <div style="width:{proba_move:.6%};background:#08796f;height:100%;border-radius:5px"></div>
                  <div style="position:absolute;top:-4px;left:{threshold:.2%};height:18px;border-left:2px solid #132e47"></div>
                </div>
            """)
            comparison = "mencapai atau melebihi" if pred_label else "di bawah"
            st.caption(f"Probabilitas {comparison} ambang {threshold:.0%} (garis vertikal).")
            with st.expander("Lihat indikator profil dan data masukan"):
                st.caption("Indikator berikut dirangkum dari profil peserta berdasarkan aturan sederhana.")
                risk_list, ret_list = explain_individual_factors(input_record)
                fcol1, fcol2 = st.columns(2)
                with fcol1:
                    st.markdown("#### Dorongan untuk pindah")
                    if risk_list:
                        for item in risk_list:
                            st.markdown(f"- {item}")
                    else:
                        st.info("Tidak ditemukan indikator pendorong pindah kerja yang menonjol.")
                with fcol2:
                    st.markdown("#### Alasan untuk bertahan")
                    if ret_list:
                        for item in ret_list:
                            st.markdown(f"- {item}")
                    else:
                        st.info("Tidak ditemukan faktor penahan loyalitas yang dominan.")

                st.dataframe(input_df, width="stretch")

# ==================== TAB 3: EVALUASI MODEL ====================
with tab_eval:
    experiments = pd.DataFrame(meta["all_9_models"])
    best = experiments.loc[
        (experiments["Skenario"] == meta["best_model_scenario"])
        & (experiments["Algoritma"] == meta["best_model_algorithm"])
    ].iloc[0]
    metrics = {"Akurasi": "Accuracy", "Presisi": "Precision",
               "Recall": "Recall", "F1-score": "F1-Score"}

    with st.container(border=True, key="panel_performance"):
        section(1, "Performa model terbaik")
        scores = "".join(
            f"<div>{label}<strong>{percent_id(best[key])}</strong></div>"
            for label, key in metrics.items()
        )
        st.html(f"""
            <div class="eval-name">{escape(best['Algoritma'])} · {escape(best['Skenario'].split('. ', 1)[-1])}</div>
            <div class="eval-metrics">{scores}</div>
        """)

    scenarios = experiments["Skenario"].unique()
    colors = ["#9eb2c2", "#254a65", "#08796f"]
    legend = "".join(
        f'<span><i style="background:{color}"></i>{escape(label)}</span>'
        for label, color in zip(["Direct", "Preprocessing", "Tuning"], colors)
    )
    groups = []
    for algorithm, rows in experiments.groupby("Algoritma", sort=False):
        values = rows.set_index("Skenario")["F1-Score"]
        bars = "".join(
            f'<div class="eval-bar" title="{escape(scenario)}">'
            f'<div><i style="width:{values[scenario]:.6%};background:{color}"></i></div>'
            f'<span>{percent_id(values[scenario])}</span></div>'
            for scenario, color in zip(scenarios, colors)
        )
        groups.append(f'<div class="eval-group"><b>{escape(algorithm)}</b>{bars}</div>')

    (tn, fp), (fn, tp) = best["Confusion Matrix"]
    st.html(f"""
        <div class="eval-grid">
          <div class="eval-box">
            <div class="section-title"><span>2</span><h2>Perbandingan F1-score</h2></div>
            <div class="eval-legend">{legend}</div>
            {''.join(groups)}
          </div>
          <div class="eval-box">
            <div class="section-title"><span>3</span><h2>Confusion matrix</h2></div>
            <div class="eval-note">{escape(best['Model'])} · {count_id(tn+fp+fn+tp)} data uji</div>
            <div class="eval-matrix">
              <span></span><span>Prediksi<br>bertahan</span><span>Prediksi<br>pindah</span>
              <span>Aktual<br>bertahan</span>
              <b class="correct">{count_id(tn)}<small>TN</small></b><b>{count_id(fp)}<small>FP</small></b>
              <span>Aktual<br>pindah</span>
              <b>{count_id(fn)}<small>FN</small></b><b class="correct">{count_id(tp)}<small>TP</small></b>
            </div>
            <div class="eval-note">{count_id(tp)} dari {count_id(tp+fn)} peserta yang ingin pindah berhasil dikenali.</div>
          </div>
        </div>
    """)
    st.caption("Skor Direct Modeling dipengaruhi duplikasi dan kebocoran data dari status pengajuan resign. "
               "Setelah data dibersihkan, Random Forest hasil tuning mencatat F1-score tertinggi.")

    with st.container(border=True, key="panel_features"):
        section(4, "Lima fitur paling berpengaruh")
        st.caption("Kontribusi relatif berdasarkan permutation importance pada data uji.")
        names = {"akses_lamaran_linkedin": "Akses lowongan LinkedIn",
                 "skor_kepuasan_kerja": "Kepuasan kerja", "kode_kota": "Kode kota",
                 "indeks_pembangunan_kota": "Indeks pembangunan kota",
                 "ukuran_perusahaan": "Ukuran perusahaan"}
        top = sorted(meta["feature_importance"], key=lambda r: r["Kontribusi Relatif (%)"], reverse=True)[:5]
        for row in top:
            value = row["Kontribusi Relatif (%)"] / 100
            label = names.get(row["Fitur"], row["Fitur"].replace("_", " ").capitalize())
            st.html(f'<div class="eval-feature"><span>{escape(label)}</span>'
                    f'<div class="rate-track"><div style="width:{value:.6%}"></div></div>'
                    f'<b>{percent_id(value)}</b></div>')

    with st.expander("Lihat detail hasil pengujian 9 model"):
        detail = experiments[["Skenario", "Algoritma", *metrics.values()]].copy()
        for key in metrics.values():
            detail[key] = detail[key].map(percent_id)
        st.dataframe(detail.rename(columns={v: k for k, v in metrics.items()}),
                     hide_index=True, width="stretch")
