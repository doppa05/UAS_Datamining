"""Streamlit: EDA dan hasil clustering ISPU DKI Jakarta.
Data hasil dibuat oleh FP-DM-D-08-KODEPROGRAM.ipynb (hasil_cluster.csv, evaluasi_k.csv, perbandingan_model.csv)."""
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Clustering ISPU Jakarta", layout="wide")
FITUR = ["pm10", "so2", "co", "o3", "no2"]
URUT_KAT = ["BAIK", "SEDANG", "TIDAK SEHAT", "SANGAT TIDAK SEHAT", "BERBAHAYA"]


@st.cache_data
def muat():
    raw = pd.read_csv("FP-DM-D-08-DATASET.csv", parse_dates=["tanggal"])
    hasil = pd.read_csv("hasil_cluster.csv", parse_dates=["tanggal"])
    eval_k = pd.read_csv("evaluasi_k.csv")
    banding = pd.read_csv("perbandingan_model.csv", index_col=0)
    return raw, hasil, eval_k, banding


raw, hasil, eval_k, banding = muat()

st.title("Clustering Pola Kualitas Udara Harian DKI Jakarta")
st.caption("Data: ISPU DKI Jakarta (DLH DKI / Portal Satu Data Jakarta, via Kaggle). Task: Cluster Analysis (K-Means, k = 5).")

tab1, tab2, tab3, tab4 = st.tabs(["1. EDA", "2. Data Preparation", "3. Pemilihan k & Evaluasi", "4. Hasil Cluster"])

with tab1:
    st.subheader("Gambaran data mentah")
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah hari", f"{len(raw):,}")
    c2.metric("Periode", f"{raw.tanggal.min():%Y-%m-%d} s/d {raw.tanggal.max():%Y-%m-%d}")
    c3.metric("Kolom", raw.shape[1])
    st.dataframe(raw.head(20), width="stretch")

    st.markdown("**Persentase missing value per kolom**")
    st.bar_chart((raw.isna().mean() * 100).round(2).rename("persen missing"))

    st.markdown("**Distribusi kategori ISPU dan polutan kritis**")
    a, b = st.columns(2)
    a.bar_chart(raw["categori"].value_counts())
    b.bar_chart(raw["critical"].value_counts())

    st.markdown("**Rata-rata sub-indeks polutan per tahun**")
    st.line_chart(raw.groupby(raw.tanggal.dt.year.astype(str))[FITUR + ["pm25"]].mean())
    st.info("Mulai 2021 O3 turun tajam, SO2 dan NO2 naik, dan PM2.5 baru tercatat: indikasi perubahan metode "
            "perhitungan ISPU. Karena itu clustering hanya memakai data 2010–2020.")

    st.markdown("**Tren harian satu polutan**")
    pol = st.selectbox("Pilih polutan", FITUR + ["pm25", "max"])
    st.line_chart(raw.set_index("tanggal")[pol])

    st.markdown("**Korelasi antar polutan**")
    st.dataframe(raw[FITUR].corr().round(2).style.background_gradient(cmap="coolwarm", vmin=-1, vmax=1))

with tab2:
    st.subheader("Langkah Data Preparation")
    st.markdown("""
| Langkah | Keputusan |
|---|---|
| Hapus baris `TIDAK ADA DATA` | 4 baris, semua polutan kosong |
| Batasi periode 2010–2020 | Hindari perubahan skala mulai 2021 |
| Tidak memakai `pm25` | Kosong total sebelum 2021 |
| Tidak memakai `max`, `critical`, `categori` sebagai fitur | Turunan dari polutan, hanya untuk interpretasi |
| Imputasi | Interpolasi waktu (maks. 7 hari), sisa median |
| Outlier | Dipertahankan (kejadian polusi nyata) |
| Scaling | StandardScaler |
""")
    c1, c2 = st.columns(2)
    c1.metric("Baris dipakai untuk clustering", f"{len(hasil):,}")
    c2.metric("Fitur", ", ".join(f.upper() for f in FITUR))
    st.dataframe(hasil[FITUR].describe().round(2), width="stretch")

with tab3:
    st.subheader("Pemilihan jumlah cluster")
    a, b, c = st.columns(3)
    a.markdown("Elbow (inertia)"); a.line_chart(eval_k.set_index("k")["inertia"])
    b.markdown("Silhouette ↑"); b.line_chart(eval_k.set_index("k")["silhouette"])
    c.markdown("Davies-Bouldin ↓"); c.line_chart(eval_k.set_index("k")["davies_bouldin"])
    st.dataframe(eval_k.round(3), width="stretch")
    st.markdown("**Dipilih k = 5**: Davies-Bouldin terendah dan silhouette hampir sama dengan nilai tertinggi.")
    st.subheader("Perbandingan model (k = 5)")
    st.dataframe(banding, width="stretch")

with tab4:
    st.subheader("Profil tiap cluster")
    tahun = st.slider("Rentang tahun", 2010, 2020, (2010, 2020))
    h = hasil[hasil.tanggal.dt.year.between(*tahun)]
    profil = h.groupby("nama_cluster")[FITUR + ["max"]].mean().round(1)
    profil["jumlah_hari"] = h["nama_cluster"].value_counts()
    st.dataframe(profil, width="stretch")
    st.bar_chart(profil[FITUR])

    st.markdown("**Kategori ISPU dalam tiap cluster (%)**")
    st.dataframe(pd.crosstab(h.nama_cluster, h.categori, normalize="index")
                 .reindex(columns=URUT_KAT, fill_value=0).mul(100).round(1), width="stretch")

    a, b = st.columns(2)
    a.markdown("**Proporsi cluster per tahun**")
    a.bar_chart(pd.crosstab(h.tanggal.dt.year.astype(str), h.nama_cluster, normalize="index"))
    b.markdown("**Proporsi cluster per bulan**")
    b.bar_chart(pd.crosstab(h.tanggal.dt.month, h.nama_cluster, normalize="index"))

    st.markdown("**Cek satu tanggal**")
    tgl = st.date_input("Tanggal", value=h.tanggal.max().date(), min_value=h.tanggal.min().date(), max_value=h.tanggal.max().date())
    baris = h[h.tanggal.dt.date == tgl]
    if len(baris):
        st.dataframe(baris[["tanggal", "stasiun"] + FITUR + ["categori", "critical", "nama_cluster"]], width="stretch")
    else:
        st.warning("Tidak ada data pada tanggal ini.")

    st.subheader("Interpretasi singkat")
    st.markdown("""
- **Relatif bersih**: tipe terbanyak; dominan pada musim hujan (Desember–Januari).
- **Tinggi PM10**: meningkat pada musim kemarau (Juni–Agustus).
- **Tinggi CO & NO2**: tipe emisi pembakaran/kendaraan; dominan pada 2010 lalu menurun.
- **Tinggi O3**: hampir seluruhnya TIDAK SEHAT/SANGAT TIDAK SEHAT; puncak Oktober–November.
- **Tinggi SO2**: muncul sejak 2015–2016 dan menjadi tipe terbesar pada 2017.
- Empat cluster selain O3 sama-sama didominasi kategori SEDANG walau polutan penyebabnya berbeda.
""")
