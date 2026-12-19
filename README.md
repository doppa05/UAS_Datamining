# FP-DM-D-08 – Clustering Pola Kualitas Udara Harian DKI Jakarta (ISPU 2010–2020)

## Isi folder
| File | Keterangan |
|---|---|
| `FP-DM-D-08-DATASET.csv` | Dataset mentah ISPU DKI Jakarta (`ispu_dki_all.csv` dari Kaggle, sumber DLH DKI Jakarta) |
| `FP-DM-D-08-KODEPROGRAM.ipynb` | Proses lengkap CRISP-DM: Data Understanding, Data Preparation, Modeling (K-Means, k = 5; pembanding Agglomerative Ward), Evaluation. Menghasilkan folder `figures/` dan tiga file CSV hasil di bawah |
| `app.py` | Aplikasi Streamlit: EDA dan hasil clustering |
| `hasil_cluster.csv` | Data 2010–2020 setelah preparation + label cluster (output notebook, dibaca `app.py`) |
| `evaluasi_k.csv` | Metrik K-Means untuk k = 2–10 (output notebook) |
| `perbandingan_model.csv` | Metrik K-Means vs Agglomerative (output notebook) |
| `requirements.txt` | Paket untuk deploy Streamlit |
| `FP-DM-D-08-REPORT.docx` | Laporan BAB I–V (simpan sebagai PDF sebelum dikumpulkan) |

## Cara menjalankan
1. `pip install pandas numpy scikit-learn matplotlib streamlit jupyter`
2. Jalankan seluruh sel `FP-DM-D-08-KODEPROGRAM.ipynb` (membuat ulang `figures/` dan file CSV hasil).
3. `streamlit run app.py`
