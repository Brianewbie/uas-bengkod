# Prediksi Keinginan Pindah Kerja Peserta Pelatihan — UAS Bengkel Koding Data Science (Ganjil 2026/2027)

Capstone project Ujian Akhir Semester (UAS) mata kuliah **Bengkel Koding — Peminatan Data Science** Universitas Dian Nuswantoro (UDINUS). Proyek ini membangun model *Machine Learning* untuk memprediksi apakah seorang peserta pelatihan sedang mencari pekerjaan baru (`ingin_pindah_kerja`: `1` = Ya, `0` = Tidak) serta men-*deploy* model terbaik ke **Streamlit Cloud**.

## Struktur Repositori
- `UAS_Bengkod_DS_Prediksi_Pindah_Kerja.ipynb` — Notebook lengkap mencakup **EDA**, **Direct Modeling**, **Modeling dengan Preprocessing (ImbPipeline + SMOTE)**, **Hyperparameter Tuning (Stratified 5-Fold CV)** pada 3 algoritma (**Logistic Regression**, **Decision Tree**, **Random Forest**), **Perbandingan 9 Model**, **Feature Importance**, dan ekspor model.
- `best_model_pipeline.joblib` — *Full Pipeline* model terbaik (mencakup seluruh tahap imputasi, encoding, scaling, dan estimator hasil tuning).
- `model_metadata.json` — Metadata skema fitur, metrik evaluasi 9 model, pemetaan `kode_kota` ke `indeks_pembangunan_kota`, serta bobot *feature importance*.
- `app.py` — Aplikasi web interaktif berbasis **Streamlit** (mendukung prediksi individu, preset uji cepat, prediksi massal CSV, visualisasi perbandingan 9 model, dan interpretasi fitur).
- `UAS_DS_BENGKOD.csv` — Dataset awal (25.000 rekaman, 27 kolom).
- `requirements.txt` — Daftar dependensi Python untuk lokal maupun **Streamlit Cloud**.

## Cara Menjalankan Aplikasi Secara Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Cara Deploy ke Streamlit Cloud
1. Buat repository baru di GitHub, lalu *push* seluruh isi folder `uas_project/` ini ke branch `main`.
2. Buka [share.streamlit.io](https://share.streamlit.io) dan login menggunakan akun GitHub.
3. Klik **Create app** / **New app**, pilih repository GitHub tersebut, branch `main`, dan isi **Main file path** dengan `app.py`.
4. Klik **Deploy!** — Streamlit Cloud otomatis menginstal `requirements.txt` dan memuat `best_model_pipeline.joblib`.
