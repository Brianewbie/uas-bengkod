import os
from html import escape
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

st.set_page_config(
    page_title="Prediksi Keinginan Pindah Kerja — UAS Bengkel Koding DS",
    page_icon=":material/analytics:",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best_model_pipeline.joblib")
META_PATH = os.path.join(BASE_DIR, "model_metadata.json")

FEATURE_DESCRIPTIONS = {
    "kode_kota": "Kode kota domisili peserta pelatihan (K1 s.d. K180).",
    "indeks_pembangunan_kota": "Indeks pembangunan kota asal peserta dalam skala 0.0 – 1.0.",
    "jenis_kelamin": "Jenis kelamin peserta pelatihan.",
    "pengalaman_relevan": "Apakah peserta memiliki pengalaman kerja relevan di bidang Data/IT.",
    "status_kuliah": "Status perkuliahan peserta saat mengikuti pelatihan.",
    "pendidikan": "Jenjang pendidikan formal terakhir peserta (SD, SMA, S1, S2, S3).",
    "jurusan": "Bidang disiplin ilmu pendidikan peserta.",
    "lama_pengalaman_thn": "Total pengalaman kerja peserta dalam satuan tahun (0 = <1 tahun, 21 = >20 tahun).",
    "ukuran_perusahaan": "Jumlah karyawan pada perusahaan tempat bekerja saat ini ('Tidak Diketahui' jika belum bekerja).",
    "tipe_perusahaan": "Kategori institusi perusahaan tempat bekerja saat ini.",
    "jeda_pindah_kerja_thn": "Selisih tahun antara pekerjaan sebelumnya dan pekerjaan saat ini (0 = Belum pernah, 5 = >4 tahun).",
    "jam_pelatihan": "Total jam pelatihan yang telah diselesaikan peserta.",
    "sumber_info": "Kanal informasi tempat peserta mengetahui program pelatihan.",
    "skor_tes_awal": "Nilai tes seleksi/awal peserta (skala 0 – 100).",
    "jumlah_modul_selesai": "Jumlah modul materi pelatihan yang berhasil diselesaikan.",
    "skor_kepuasan_kerja": "Indeks kepuasan kerja peserta di pekerjaan saat ini (skala 30 – 90).",
    "persentase_kenaikan_gaji": "Persentase kenaikan gaji terakhir yang diterima peserta (0% – 20%).",
    "jarak_rumah_ke_kantor_km": "Jarak tempuh rumah peserta menuju kantor saat ini (km).",
    "kegiatan_ekstrakurikuler": "Aktivitas organisasi/ekstrakurikuler yang diikuti peserta.",
    "akses_lamaran_linkedin": "Frekuensi peserta membuka halaman lowongan kerja di LinkedIn.",
    "estimasi_gaji_bulanan_juta": "Estimasi pendapatan gaji bulanan saat ini (dalam juta Rupiah).",
    "sertifikasi_it": "Sertifikasi bidang IT / Data yang telah dimiliki peserta."
}


@st.cache_resource
def load_model_and_metadata():
    model = joblib.load(MODEL_PATH)
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


def clean_batch_dataframe(df_in: pd.DataFrame, feature_order: list) -> pd.DataFrame:
    """Membersihkan input CSV mentah (termasuk format asli UAS_DS_BENGKOD.csv) agar siap diprediksi pipeline."""
    dfc = df_in.copy()
    placeholders = {"?", "-", "tidak diisi", "nan", "none", ""}
    num_raw = dfc.select_dtypes(include=[np.number]).columns

    for c in dfc.columns:
        if c not in num_raw:
            s = dfc[c].astype(str).str.strip()
            mask_null = dfc[c].isna() | s.str.lower().isin(placeholders)
            dfc[c] = s.where(~mask_null, np.nan)

    if "kode_kota" in dfc.columns:
        dfc["kode_kota"] = dfc["kode_kota"].astype(str).str.strip().str.upper().replace({"NAN": np.nan})
    if "jenis_kelamin" in dfc.columns:
        dfc["jenis_kelamin"] = dfc["jenis_kelamin"].str.capitalize()
    if "status_kuliah" in dfc.columns:
        dfc["status_kuliah"] = dfc["status_kuliah"].str.lower().map({
            "tidak kuliah": "Tidak kuliah",
            "kuliah penuh waktu": "Kuliah penuh waktu",
            "kuliah paruh waktu": "Kuliah paruh waktu"
        })
    if "pendidikan" in dfc.columns:
        dfc["pendidikan"] = dfc["pendidikan"].str.upper()
    if "jurusan" in dfc.columns:
        dfc["jurusan"] = dfc["jurusan"].str.lower().map({
            "stem": "STEM", "humaniora": "Humaniora", "lainnya": "Lainnya",
            "bisnis": "Bisnis", "seni": "Seni", "tanpa jurusan": "Tanpa jurusan"
        })
    if "ukuran_perusahaan" in dfc.columns:
        dfc["ukuran_perusahaan"] = dfc["ukuran_perusahaan"].replace({"Oct-49": "10-49"})
    if "sumber_info" in dfc.columns:
        dfc["sumber_info"] = dfc["sumber_info"].str.lower().map({
            "linkedin": "LinkedIn", "instagram": "Instagram", "teman": "Teman",
            "website kampus": "Website kampus", "iklan": "Iklan"
        })
    if "lama_pengalaman_thn" in dfc.columns and not pd.api.types.is_numeric_dtype(dfc["lama_pengalaman_thn"]):
        dfc["lama_pengalaman_thn"] = pd.to_numeric(
            dfc["lama_pengalaman_thn"].astype(str).str.replace(" tahun", "", regex=False).replace({">20": "21", "<1": "0"}),
            errors="coerce"
        )
    if "jeda_pindah_kerja_thn" in dfc.columns and not pd.api.types.is_numeric_dtype(dfc["jeda_pindah_kerja_thn"]):
        dfc["jeda_pindah_kerja_thn"] = pd.to_numeric(
            dfc["jeda_pindah_kerja_thn"].astype(str).replace({"Belum pernah": "0", ">4": "5"}),
            errors="coerce"
        )
    if "indeks_pembangunan_kota" in dfc.columns:
        dfc["indeks_pembangunan_kota"] = pd.to_numeric(dfc["indeks_pembangunan_kota"], errors="coerce")
        dfc.loc[dfc["indeks_pembangunan_kota"] > 1.0, "indeks_pembangunan_kota"] /= 10.0
    if "jam_pelatihan" in dfc.columns:
        dfc["jam_pelatihan"] = pd.to_numeric(dfc["jam_pelatihan"], errors="coerce")
        dfc.loc[(dfc["jam_pelatihan"] <= 0) | (dfc["jam_pelatihan"] > 336), "jam_pelatihan"] = np.nan
    if "skor_tes_awal" in dfc.columns:
        dfc["skor_tes_awal"] = pd.to_numeric(dfc["skor_tes_awal"], errors="coerce")
        dfc.loc[(dfc["skor_tes_awal"] > 100) | (dfc["skor_tes_awal"] < 0), "skor_tes_awal"] = np.nan
    if "estimasi_gaji_bulanan_juta" in dfc.columns:
        dfc["estimasi_gaji_bulanan_juta"] = pd.to_numeric(dfc["estimasi_gaji_bulanan_juta"], errors="coerce")
        dfc.loc[dfc["estimasi_gaji_bulanan_juta"] <= 0, "estimasi_gaji_bulanan_juta"] = np.nan

    for col in feature_order:
        if col not in dfc.columns:
            dfc[col] = np.nan
    return dfc[feature_order]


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
    return len(raw), int(raw[TARGET].sum()), groups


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
    total, positive, groups = overview_data(DATA_PATH, os.stat(DATA_PATH).st_mtime_ns)
    st.write(f"Dari **{count_id(total)} baris**, tersisa **{count_id(len(groups))} profil unik** "
             f"setelah menghapus {count_id(total-len(groups))} duplikat.")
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


def batch_charts(probas, preds, threshold):
    with st.container(border=True, key="panel_batch_classes"):
        st.subheader(f"{count_id(int(preds.sum()))} dari {count_id(len(preds))} peserta diprediksi ingin pindah")
        st.caption(f"Ambang keputusan {threshold:.0%}")
        class_chart(len(preds), int(preds.sum()))
    with st.expander("Lihat sebaran probabilitas"):
        st.caption("Jumlah peserta menurut probabilitas ingin pindah kerja")
        counts, _ = np.histogram(probas, bins=10, range=(0, 1))
        bars = "".join(
            f'<div><small>{count_id(n)}</small><i style="height:{150*n/counts.max():.2f}px"></i></div>'
            for n in counts
        )
        ticks = "".join(f"<span>{i}%</span>" for i in range(0, 101, 20))
        st.html(f"""
            <div class="score-chart">{bars}<em style="left:{threshold:.2%}"></em></div>
            <div class="score-axis">{ticks}</div>
        """)
        st.caption(f"Setiap batang mencakup 10 poin persentase. Garis putus-putus menandai ambang {threshold:.0%}.")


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
.chart-line, .score-axis {display:flex; justify-content:space-between; gap:6px; flex-wrap:wrap;}
.chart-line {font-size:.92rem; padding:4px 0;}
.chart-line i {display:inline-block; width:10px; height:10px; border-radius:3px; background:#08796f; margin-right:8px;}
.rate-track {background:#edf2f5; height:10px; margin-top:5px; border-radius:5px;}
.rate-track div {background:#08796f; height:100%; border-radius:5px;}
.score-chart {display:flex; position:relative; height:185px; border-bottom:1px solid #cad7de;}
.score-chart div {width:10%; align-self:flex-end; text-align:center; font-size:clamp(.7rem,1.1vw,.96rem);}
.score-chart i {display:block; background:#08796f; margin:4px 8% 0; border-radius:4px 4px 0 0;}
.score-chart em {position:absolute; height:100%; border-left:2px dashed #203f59;}
.score-axis {font-size:.8rem; color:#50667a; margin-top:6px;}
@media (max-width: 760px) {
  [data-testid="stHorizontalBlock"]:has(.class-ring),
  [data-testid="stHorizontalBlock"]:has(.mast) {flex-direction:column;}
  [data-testid="stHorizontalBlock"]:has(.class-ring) > [data-testid="stColumn"],
  [data-testid="stHorizontalBlock"]:has(.mast) > [data-testid="stColumn"] {width:100%; flex:auto;}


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
    st.html(f'<div class="section-title"><span>{number:02}</span><h2>{title}</h2></div>')


heading, settings = st.columns([3, 1], vertical_alignment="center")
with heading:
    st.html("""
    <div class="mast">
      <div class="mark" aria-hidden="true"><i></i><i></i><i></i></div>
      <div><h1>Prediksi pindah kerja</h1>
      <p>Analisis minat pindah kerja peserta pelatihan Data Science</p></div>
    </div>
    """)
with settings:
    with st.popover("Pengaturan model", icon=":material/tune:", width="stretch"):
        st.write(f"**{meta['best_model_name']}**")
        threshold = st.slider(
            "Ambang keputusan", min_value=0.20, max_value=0.80, value=0.50, step=0.05,
            help="Berlaku untuk prediksi individu dan CSV. Nilai 0,50 berarti 50%."
        )
bm = meta["best_metrics"]

tab_overview, tab_pred, tab_batch, tab_eval = st.tabs([
    "Ringkasan", "Individu", "Unggah CSV", "Model"
])

with tab_overview:
    show_overview()

# ==================== TAB 1: PREDIKSI INDIVIDU ====================
with tab_pred:
    with st.container(border=True, key="panel_profile"):
        title, example = st.columns([1.6, 1], vertical_alignment="center")
        with title:
            section(1, "Profil peserta")
        examples = {f"Contoh · {name}": values for name, values in presets.items()}
        selected_preset = example.selectbox(
            "Profil contoh", list(examples), index=0, label_visibility="collapsed"
        )
        pvals = examples[selected_preset]
        st.caption("Pilih profil contoh, lalu sesuaikan nilainya. Model menggunakan semua 22 isian.")
        t5, w8, w1 = st.columns(3)
        with t5:
            li_opts = ["Tidak Pernah", "Kadang", "Sering"]
            akses_lamaran_linkedin = st.selectbox(
                "Lihat lowongan LinkedIn", options=li_opts, index=li_opts.index(pvals["akses_lamaran_linkedin"])
            )
        with w8:
            skor_kepuasan_kerja = st.slider(
                "Kepuasan kerja (30–90)", min_value=30.0, max_value=90.0,
                value=float(pvals["skor_kepuasan_kerja"]), step=0.5
            )
        with w1:
            rel_opts = ["Ada", "Tidak ada"]
            pengalaman_relevan = st.selectbox(
                "Pengalaman relevan", options=rel_opts, index=rel_opts.index(pvals["pengalaman_relevan"])
            )

    with st.expander("Periksa atau ubah 19 isian lainnya"):
        st.markdown("**Domisili dan identitas**")
        col_city, col_ipk, col_jk = st.columns(3)
        city_options = sorted(list(city_ipk_map.keys()))
        default_city_idx = city_options.index(pvals["kode_kota"]) if pvals["kode_kota"] in city_options else 0

        with col_city:
            kode_kota = st.selectbox("Kode kota", options=city_options, index=default_city_idx)
        suggested_ipk = float(city_ipk_map.get(kode_kota, pvals["indeks_pembangunan_kota"]))
        with col_ipk:
            indeks_pembangunan_kota = st.number_input(
                "Indeks pembangunan kota",
                min_value=0.40, max_value=1.00, value=round(suggested_ipk, 3), step=0.005, format="%.3f",
                help="Otomatis terisi sesuai median kota terpilih, namun tetap dapat disesuaikan."
            )
        with col_jk:
            jk_opts = ["Laki-laki", "Perempuan", "Lainnya", "Tidak Diketahui"]
            jenis_kelamin = st.selectbox("Jenis kelamin", options=jk_opts, index=jk_opts.index(pvals["jenis_kelamin"]))

        st.markdown("**Pendidikan dan kegiatan**")
        e1, e2, e3 = st.columns(3)
        with e1:
            pend_opts = ["SD", "SMA", "S1", "S2", "S3", "Tidak Diketahui"]
            pendidikan = st.selectbox("Pendidikan terakhir", options=pend_opts, index=pend_opts.index(pvals["pendidikan"]))
        with e2:
            jur_opts = ["STEM", "Bisnis", "Humaniora", "Seni", "Lainnya", "Tanpa jurusan", "Tidak Diketahui"]
            jurusan = st.selectbox("Jurusan", options=jur_opts, index=jur_opts.index(pvals["jurusan"]))
        with e3:
            kul_opts = ["Tidak kuliah", "Kuliah paruh waktu", "Kuliah penuh waktu", "Tidak Diketahui"]
            status_kuliah = st.selectbox("Status kuliah", options=kul_opts, index=kul_opts.index(pvals["status_kuliah"]))
        e4, e5 = st.columns(2)
        with e4:
            cert_opts = meta["feature_schema"]["sertifikasi_it"]["options"]
            cert_idx = cert_opts.index(pvals["sertifikasi_it"]) if pvals["sertifikasi_it"] in cert_opts else 0
            sertifikasi_it = st.selectbox("Sertifikasi IT", options=cert_opts, index=cert_idx)
        with e5:
            eks_opts = ["Tidak Ada", "Olahraga", "Seni", "Relawan"]
            kegiatan_ekstrakurikuler = st.selectbox(
                "Ekstrakurikuler", options=eks_opts, index=eks_opts.index(pvals["kegiatan_ekstrakurikuler"])
            )

        st.markdown("**Pekerjaan dan penghasilan**")
        w2, w3 = st.columns(2)
        with w2:
            lama_pengalaman_thn = st.slider(
                "Pengalaman kerja (tahun)", help="0 untuk kurang dari setahun, 21 untuk lebih dari 20 tahun.", min_value=0.0, max_value=21.0,
                value=float(pvals["lama_pengalaman_thn"]), step=1.0
            )
        with w3:
            jeda_pindah_kerja_thn = st.slider(
                "Jeda pindah kerja (tahun)", help="0 jika belum pernah pindah, 5 untuk lebih dari 4 tahun.", min_value=0.0, max_value=5.0,
                value=float(pvals["jeda_pindah_kerja_thn"]), step=1.0
            )
        w4, w5, w6 = st.columns(3)
        with w4:
            uk_opts = ["<10", "10-49", "50-99", "100-500", "500-999", "1000-4999", "5000-9999", "10000+", "Tidak Diketahui"]
            ukuran_perusahaan = st.selectbox(
                "Jumlah karyawan", options=uk_opts, index=uk_opts.index(pvals["ukuran_perusahaan"])
            )

        with w5:
            tp_opts = ["Swasta (PT)", "Startup berpendanaan", "Startup tahap awal", "Sektor publik", "LSM", "Lainnya", "Tidak Diketahui"]
            tipe_perusahaan = st.selectbox(
                "Jenis perusahaan", options=tp_opts, index=tp_opts.index(pvals["tipe_perusahaan"])
            )
        with w6:
            estimasi_gaji_bulanan_juta = st.number_input(
                "Gaji bulanan (juta Rp)", min_value=1.0, max_value=50.0,
                value=float(pvals["estimasi_gaji_bulanan_juta"]), step=0.5
            )
        w7, col_jarak = st.columns(2)
        with w7:
            persentase_kenaikan_gaji = st.slider(
                "Kenaikan gaji (%)", min_value=0.0, max_value=20.0,
                value=float(pvals["persentase_kenaikan_gaji"]), step=0.2
            )
        with col_jarak:
            jarak_rumah_ke_kantor_km = st.slider(
                "Jarak ke kantor (km)", min_value=1.0, max_value=60.0,
                value=float(pvals["jarak_rumah_ke_kantor_km"]), step=1.0
            )

        st.markdown("**Pelatihan**")
        t1, t2, t3 = st.columns(3)
        with t1:
            src_opts = ["LinkedIn", "Instagram", "Teman", "Website kampus", "Iklan", "Tidak Diketahui"]
            sumber_info = st.selectbox("Sumber informasi pelatihan", options=src_opts, index=src_opts.index(pvals["sumber_info"]))
        with t2:
            skor_tes_awal = st.number_input(
                "Skor tes awal (0–100)", min_value=0.0, max_value=100.0,
                value=float(pvals["skor_tes_awal"]), step=1.0
            )
        with t3:
            jam_pelatihan = st.number_input(
                "Durasi pelatihan (jam)", min_value=1.0, max_value=336.0,
                value=float(pvals["jam_pelatihan"]), step=2.0
            )
        jumlah_modul_selesai = st.number_input(
            "Modul selesai", min_value=0, max_value=45,
            value=int(pvals["jumlah_modul_selesai"]), step=1
        )

    note, action = st.columns([2, 1], vertical_alignment="center")
    note.caption(f"{meta['best_model_name']} · Ambang keputusan {threshold:.0%}")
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

# ==================== TAB 2: PREDIKSI MASSAL ====================
with tab_batch:
    st.subheader("Prediksi beberapa peserta")
    st.caption("Gunakan contoh CSV atau unggah data peserta dengan susunan kolom yang sama.")
    sample_df = pd.DataFrame([presets["Profil Risiko Tinggi (Aktif Cari Kerja)"], presets["Profil Loyal / Risiko Rendah"]])
    st.download_button(
        "Unduh contoh CSV",
        data=sample_df.to_csv(index=False).encode("utf-8"),
        file_name="template_peserta_pelatihan.csv",
        mime="text/csv"
    )

    uploaded_csv = st.file_uploader("Pilih file CSV peserta:", type=["csv"])
    if uploaded_csv is not None:
        try:
            raw_batch = pd.read_csv(uploaded_csv)
        except pd.errors.EmptyDataError:
            raw_batch = pd.DataFrame()
        if raw_batch.empty:
            st.warning("CSV kosong. Tambahkan setidaknya satu baris peserta.")
    if uploaded_csv is not None and not raw_batch.empty:
        clean_batch = clean_batch_dataframe(raw_batch, meta["feature_order"])
        probas = model.predict_proba(clean_batch)[:, 1]
        preds = (probas >= threshold).astype(int)

        result_batch = raw_batch.copy()
        result_batch["probabilitas_pindah_kerja"] = np.round(probas, 4)
        result_batch["prediksi_ingin_pindah_kerja"] = preds
        result_batch["keterangan_prediksi"] = np.where(preds == 1, "Ingin Pindah Kerja", "Tidak Ingin Pindah")

        batch_charts(probas, preds, threshold)
        with st.expander("Lihat rincian prediksi (maksimal 100 baris)"):
            st.dataframe(result_batch.head(100), width="stretch")
        st.download_button(
            "Unduh hasil prediksi",
            data=result_batch.to_csv(index=False).encode("utf-8"),
            file_name="hasil_prediksi_pindah_kerja.csv",
            mime="text/csv",
            type="primary"
        )

# ==================== TAB 3: PERBANDINGAN 9 MODEL ====================
with tab_eval:
    with st.container(border=True, key="panel_model"):
        st.subheader("Random Forest setelah tuning")
        st.write("Model ini memiliki F1 tertinggi pada data yang sudah dibersihkan. "
                 "Skor awal dipengaruhi oleh data duplikat dan informasi pengajuan resign.")
        for col, (label, key) in zip(st.columns(4), [
            ("F1-score", "f1_score"), ("Akurasi", "accuracy"),
            ("Presisi", "precision"), ("Recall", "recall")
        ]):
            col.metric(label, percent_id(bm[key]))
    with st.container(border=True, key="panel_features"):
        st.subheader("Tiga fitur paling berpengaruh")
        st.caption("Kontribusi relatif berdasarkan permutation importance pada data uji.")
        names = {"akses_lamaran_linkedin": "Akses lowongan LinkedIn",
                 "skor_kepuasan_kerja": "Kepuasan kerja", "kode_kota": "Kode kota"}
        for row in meta["feature_importance"][:3]:
            value = row["Kontribusi Relatif (%)"] / 100
            label = names.get(row["Fitur"], row["Fitur"].replace("_", " ").capitalize())
            st.html(f'<div class="chart-line"><span>{escape(label)}</span><b>{percent_id(value)}</b></div>'
                    f'<div class="rate-track"><div style="width:{value:.6%}"></div></div>')
    with st.expander("Bandingkan sembilan eksperimen dan lihat confusion matrix"):
        res_df = pd.DataFrame(meta["all_9_models"])
        res_table = res_df.drop(columns=["Confusion Matrix"]).copy()
        res_table["Validitas Data"] = np.where(
            res_table["Skenario"] == "1. Direct Modeling",
            "Ada kebocoran data",
            "Setelah pembersihan"
        )
        st.dataframe(
            res_table.style.format({
                "Accuracy": "{:.4f}", "Precision": "{:.4f}", "Recall": "{:.4f}", "F1-Score": "{:.4f}"
            }),
            width="stretch"
        )

        col_chart, col_cm = st.columns([1.45, 1.0])
        with col_chart:
            fig_cmp, ax_cmp = plt.subplots(figsize=(7.5, 4.3))
            sns.barplot(
                data=res_table, x="Algoritma", y="F1-Score", hue="Skenario",
                palette=["#afbec9", "#254a65", "#08796f"], ax=ax_cmp
            )
            ax_cmp.set_ylim(0, 1.12)
            ax_cmp.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=8, ncol=3)
            ax_cmp.set_xlabel("")
            sns.despine(ax=ax_cmp)
            ax_cmp.set_title("Perbandingan F1-Score di Seluruh 9 Model", fontweight="bold")
            for container in ax_cmp.containers:
                ax_cmp.bar_label(container, fmt="%.3f", fontsize=8)
            plt.tight_layout()
            st.pyplot(fig_cmp)
            plt.close(fig_cmp)

        with col_cm:
            best_entry = next(
                (
                    r for r in meta["all_9_models"]
                    if r["Skenario"] == meta["best_model_scenario"] and r["Algoritma"] == meta["best_model_algorithm"]
                ),
                meta["all_9_models"][-1]
            )
            cm_best = np.array(best_entry["Confusion Matrix"])
            fig_cm, ax_cm = plt.subplots(figsize=(4.8, 4.1))
            sns.heatmap(
                cm_best, annot=True, fmt="d", cmap=sns.light_palette("#08796f", as_cmap=True), cbar=False, ax=ax_cm,
                xticklabels=["Pred 0 (Tetap)", "Pred 1 (Pindah)"],
                yticklabels=["Aktual 0 (Tetap)", "Aktual 1 (Pindah)"],
                annot_kws={"size": 12, "weight": "bold"}
            )
            ax_cm.set_title(f"Confusion Matrix — {meta['best_model_name']}", fontweight="bold", fontsize=10.5)
            ax_cm.set_xlabel("Prediksi")
            ax_cm.set_ylabel("Aktual")
            plt.tight_layout()
            st.pyplot(fig_cm)
            plt.close(fig_cm)
    with st.expander("Lihat kamus fitur dan kolom yang dihapus"):
        st.markdown("#### Kamus 22 fitur")
        dict_rows = [
            {"No": idx + 1, "Nama Fitur": col, "Tipe": meta["feature_schema"][col]["type"], "Penjelasan": FEATURE_DESCRIPTIONS.get(col, "-")}
            for idx, col in enumerate(meta["feature_order"])
        ]
        st.dataframe(pd.DataFrame(dict_rows), width="stretch", hide_index=True)

        st.markdown("#### Fitur yang dikeluarkan")
        st.markdown(
            "- **`id_peserta`**: Nomor identitas unik peserta (tidak memiliki pola generalisasi prediktif).\n"
            "- **`tanggal_daftar`**: Tanggal administrasi pendaftaran pelatihan (distribusi target seragam ~25% sepanjang waktu).\n"
            "- **`kode_departemen_asal`**: Kode unit ber-kardinalitas sangat tinggi (14.944 kode acak) yang memicu *overfitting*.\n"
            "- **`sudah_ajukan_resign`**: Dihapus karena merupakan **Target / Data Leakage** (*post-decision event* setelah peserta memutuskan pindah kerja)."
        )
