# Prediksi Risiko Stroke

Model klasifikasi risiko stroke dengan Naive Bayes, dilengkapi pengelompokan pasien dengan K-Means dan aplikasi prediksi Streamlit. Tugas besar mata kuliah Penambangan Data, Telkom University, 2025, dikerjakan tim empat orang.

> Proyek ini untuk belajar dan bukan alat diagnosis.

## Data

[Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) dari Kaggle, 5.110 baris. Setelah baris tanpa nilai BMI dibuang, tersisa 4.909 baris, dan hanya 209 di antaranya kasus stroke.

## Hasil

Diuji pada 982 baris yang tidak dipakai saat pelatihan, 53 di antaranya kasus stroke:

| Ukuran | Nilai |
|---|---|
| Recall kasus stroke | 0,94 |
| Presisi kasus stroke | 0,10 |
| Akurasi | 0,56 |
| AUC | 0,82 |

Model menemukan 50 dari 53 kasus stroke, tetapi juga salah menandai 429 orang yang tidak stroke. Jadi model ini peka, tetapi terlalu sering memberi peringatan yang keliru.

Pengelompokan K-Means terbaik menghasilkan dua kelompok dengan silhouette score 0,24. Artinya, batas antarkelompoknya lemah.

## Keterbatasan

- Data stroke jauh lebih sedikit daripada data bukan stroke. Penyeimbangan data dicoba di notebook, tetapi tidak dipakai pada model akhir.
- Angka evaluasi di aplikasi sedikit berbeda dari tabel di atas, karena dihitung dari seluruh data, termasuk data pelatihan.

## Isi repo

| Berkas | Isi |
|---|---|
| `Stroke_Classification_Model_Final.ipynb` | Eksplorasi data, pelatihan, dan evaluasi |
| `stroke_app_full.py` | Aplikasi Streamlit |
| `naive_bayes_stroke_model.pkl`, `model_features.pkl` | Model dan daftar fiturnya |
| `healthcare-dataset-stroke-data.csv` | Data |

## Cara menjalankan

```bash
git clone https://github.com/rai3X/TUGAS-BESAR-PENAMBANGAN-DATA-KELOMPOK-7.git
cd TUGAS-BESAR-PENAMBANGAN-DATA-KELOMPOK-7
pip install -r requirements.txt
streamlit run stroke_app_full.py
```

## Lanjutan

Pada 2026 saya mengerjakan topik ini lagi sendiri dan membandingkan Logistic Regression, Naive Bayes, dan Random Forest: [Final Project Upskilling](https://github.com/rai3X/FINAL-PROJECT-UPSKILLING-RAIHAN-TRI-DARMA).
