# K2-SML

Repositori ini menghimpun dokumentasi dan implementasi lengkap dua penelitian terapan bidang **Statistical Machine Learning (SML)** dan **Regresi Nonparametrik (RNP)** yang dikerjakan secara menyeluruh dari prapemrosesan data, eksplorasi statistik, pemodelan multi-algoritma, validasi objektif, hingga pelaporan visual siap presentasi:

1. **Proyek 1 — Tugas Besar Statistical Machine Learning (SML — Kelompok 2):**  
   *Analisis Klasterisasi Indikator Kesejahteraan Masyarakat Kabupaten/Kota di Pulau Kalimantan Menggunakan Hierarchical Clustering dan K-Means* (`Code_SML_Kelompok_2.ipynb`, Python / Google Colab).
2. **Proyek 2 — Tugas Besar Regresi Nonparametrik (RNP — Kelompok 3):**  
   *Analisis dan Prediksi Konsentrasi PM2.5 di Beijing Menggunakan OLS, Ridge, LASSO, GAM, GAM Berpenalti, GAM Interaksi, dan GAM AR(1)* (`KODINGAN_TUBES_RNP_FINAL_FIX.Rmd` & `KODINGAN_TUBES_RNP_FINAL_FIX.html`, R / R Markdown).

---

## Daftar Isi

- [Isi Repositori](#isi-repositori)
- [Bagian A — Tugas Besar Statistical Machine Learning (SML)](#bagian-a--tugas-besar-statistical-machine-learning-sml)
  - [A.1 Gambaran Umum & Dataset](#a1-gambaran-umum--dataset)
  - [A.2 Struktur Notebook & Output](#a2-struktur-notebook--output)
  - [A.3 Alur Kerja Analisis (Pipeline SML)](#a3-alur-kerja-analisis-pipeline-sml)
  - [A.4 Landasan Perhitungan Matematis SML](#a4-landasan-perhitungan-matematis-sml)
  - [A.5 Hasil Penelitian Lengkap per Provinsi](#a5-hasil-penelitian-lengkap-per-provinsi)
  - [A.6 Keunggulan & Cara Menjalankan (SML)](#a6-keunggulan--cara-menjalankan-sml)
- [Bagian B — Tugas Besar Regresi Nonparametrik (RNP)](#bagian-b--tugas-besar-regresi-nonparametrik-rnp)
  - [B.1 Gambaran Umum & Dataset](#b1-gambaran-umum--dataset)
  - [B.2 Struktur R Markdown & Laporan HTML](#b2-struktur-r-markdown--laporan-html)
  - [B.3 Alur Kerja Analisis (Pipeline RNP)](#b3-alur-kerja-analisis-pipeline-rnp)
  - [B.4 Landasan Perhitungan Matematis RNP](#b4-landasan-perhitungan-matematis-rnp)
  - [B.5 Hasil Penelitian Lengkap Pemodelan PM2.5 Beijing](#b5-hasil-penelitian-lengkap-pemodelan-pm25-beijing)
  - [B.6 Keunggulan & Cara Menjalankan (RNP)](#b6-keunggulan--cara-menjalankan-rnp)

---

## Isi Repositori

```text
K2-SML/
├── README.md                            # Dokumentasi lengkap alur, perhitungan, dan hasil kedua penelitian
├── Code_SML_Kelompok_2.ipynb            # Notebook Python analisis klasterisasi kesejahteraan Kalimantan (43 cell)
├── KODINGAN_TUBES_RNP_FINAL_FIX.Rmd     # Sumber R Markdown analisis regresi nonparametrik PM2.5 Beijing (13 bagian)
└── KODINGAN_TUBES_RNP_FINAL_FIX.html    # Laporan HTML interaktif hasil knit Rmd (lengkap dengan grafik & tabel)
```

| File | Bahasa / Format | Proyek | Deskripsi Singkat |
| :--- | :---: | :---: | :--- |
| [README.md](./README.md) | Markdown | SML & RNP | Dokumentasi menyeluruh struktur repo, alur kerja, rumus matematis, serta rekap hasil kedua proyek |
| [Code_SML_Kelompok_2.ipynb](./Code_SML_Kelompok_2.ipynb) | Python (Jupyter / Colab) | SML (Kelompok 2) | Klasterisasi 56 kab/kota di 5 provinsi Kalimantan dengan Hierarchical (4 *linkage*) & K-Means (`k-means++`), lengkap dengan seluruh output & grafik |
| [KODINGAN_TUBES_RNP_FINAL_FIX.Rmd](./KODINGAN_TUBES_RNP_FINAL_FIX.Rmd) | R (R Markdown) | RNP (Kelompok 3) | Pemodelan prediksi $\text{PM}_{2.5}$ Beijing (41.757 observasi bersih, 2010–2014) membandingkan OLS, OLS-9, Ridge, LASSO, GAM, GAM Berpenalti, GAM Interaksi, dan GAM AR(1) |
| [KODINGAN_TUBES_RNP_FINAL_FIX.html](./KODINGAN_TUBES_RNP_FINAL_FIX.html) | HTML Interaktif | RNP (Kelompok 3) | Hasil *render* siap baca dari `.Rmd` dengan daftar isi mengambang (*floating TOC*), fitur *code folding*, tabel `kable`, serta seluruh visualisasi & diagnostik |

---

# Bagian A — Tugas Besar Statistical Machine Learning (SML)

**Analisis Klasterisasi Indikator Kesejahteraan Masyarakat Kabupaten/Kota di Pulau Kalimantan Menggunakan Hierarchical Clustering dan K-Means** (*Kelompok 2*)

## A.1 Gambaran Umum & Dataset

Penelitian ini memetakan karakteristik kesejahteraan masyarakat pada tingkat kabupaten/kota di seluruh **Pulau Kalimantan** menggunakan dataset `DATA TUBES SML.xlsx` berukuran **56 observasi × 8 kolom** dengan kelengkapan data **100% (0 missing value)** yang tersebar pada **5 provinsi**:

- **Kalimantan Barat** (14 kabupaten/kota)
- **Kalimantan Tengah** (14 kabupaten/kota)
- **Kalimantan Selatan** (13 kabupaten/kota)
- **Kalimantan Timur** (10 kabupaten/kota)
- **Kalimantan Utara** (5 kabupaten/kota)

Pemodelan dilakukan secara terstruktur **per provinsi** dengan membandingkan dua paradigma klasterisasi utama (*Hierarchical Agglomerative Clustering* dan *K-Means Clustering*) serta dievaluasi menggunakan 3 metrik validasi internal (**Silhouette Score**, **Davies-Bouldin Index**, **Calinski-Harabasz Index**) dan 1 metrik keselarasan eksternal (**Adjusted Rand Index**).

### Daftar Variabel SML

| Nama Kolom | Peran | Deskripsi Indikator | Satuan |
| :--- | :--- | :--- | :---: |
| `kab_kota` | Identitas | Nama Kabupaten/Kota di Pulau Kalimantan | Teks |
| `provinsi` | Pengelompokan | Nama Provinsi (5 provinsi di Pulau Kalimantan) | Teks |
| `kemiskinan` | Variabel Klastering | Persentase penduduk miskin | Persen (%) |
| `tpt` | Variabel Klastering | Tingkat Pengangguran Terbuka | Persen (%) |
| `ipm` | Variabel Klastering | Indeks Pembangunan Manusia | Indeks |
| `air_minum` | Variabel Klastering | Persentase rumah tangga dengan akses air minum layak | Persen (%) |
| `sanitasi` | Variabel Klastering | Persentase rumah tangga dengan akses sanitasi layak | Persen (%) |
| `hunian` | Variabel Klastering | Persentase rumah tangga dengan akses hunian layak | Persen (%) |

### Rata-rata 6 Indikator per Provinsi

| Provinsi | Jumlah Kab/Kota | Kemiskinan (%) | TPT (%) | IPM | Air Minum (%) | Sanitasi (%) | Hunian (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Kalimantan Barat** | 14 | 6,47 | 4,45 | 71,57 | 82,85 | 79,85 | 72,19 |
| **Kalimantan Tengah** | 14 | 5,11 | 3,81 | 74,52 | 78,77 | 83,23 | 64,78 |
| **Kalimantan Selatan** | 13 | 3,90 | 3,96 | 75,47 | 78,17 | 87,48 | 64,96 |
| **Kalimantan Timur** | 10 | 6,06 | 4,94 | 77,98 | 83,33 | 89,88 | 71,67 |
| **Kalimantan Utara** | 5 | 5,54 | 3,78 | 74,02 | 89,32 | 89,14 | 76,39 |

---

## A.2 Struktur Notebook & Output

Notebook `Code_SML_Kelompok_2.ipynb` disusun secara modular dalam **7 bagian utama (43 cell)**:

| Bagian | Rentang Cell | Fokus Aktivitas | Output Utama |
| :--- | :---: | :--- | :--- |
| **1. Import Data** | Cell 0–1 | Unggah dataset Excel/CSV di Google Colab & inspeksi dimensi serta kolom | Pratinjau `df.head()` & daftar variabel |
| **2. Preprocessing** | Cell 2–3 | Pembersihan nama kolom, konversi format desimal Indonesia, imputasi median, standardisasi Z-score | `X_imputed` & `X_scaled` |
| **3. EDA** | Cell 4–13 | Statistik deskriptif, histogram 6 indikator, boxplot Z-score, scatterplot regresi, heatmap korelasi | `histogram_eda.png`, `boxplot_eda.png`, `scatterplot_eda.png`, `heatmap_korelasi.png` |
| **4. Hierarchical Clustering** | Cell 14–26 | Matriks jarak Euclidean, perbandingan 4 *linkage* (AC), dendrogram, evaluasi $K$, keanggotaan, profil 6 variabel, heatmap klaster | Grafik dendrogram, barplot profil, heatmap profil, & `REKAP_HIERARCHICAL_WARD_KALIMANTAN.xlsx` |
| **5. K-Means Clustering** | Cell 27–38 | Evaluasi $K$ (Elbow WCSS & Silhouette), centroid Z-score, jarak ke centroid, iterasi & WCSS akhir, keanggotaan, profil 6 variabel | Grafik Elbow & Silhouette, tabel centroid, jarak centroid, & barplot profil |
| **6. Evaluasi Model** | Cell 39–40 | Perhitungan seragam Silhouette, DBI, CHI, dan Adjusted Rand Index (ARI) untuk kedua metode | Tabel evaluasi gabungan & tabel ARI per provinsi |
| **7. Perbandingan Hasil** | Cell 41–42 | Visualisasi perbandingan metrik per provinsi, rekap metode unggul, dan ekspor laporan evaluasi | Grafik perbandingan 3 metrik & `EVALUASI_HIERARCHICAL_VS_KMEANS.xlsx` |

---

## A.3 Alur Kerja Analisis (Pipeline SML)

```mermaid
flowchart TD
    A["1. Import Dataset<br/>DATA TUBES SML.xlsx (56 Kab/Kota x 8 Kolom)"] --> B["2. Preprocessing Data<br/>Konversi Desimal Indonesia, Imputasi Median, Standardisasi Z-Score"]
    B --> C["3. Exploratory Data Analysis (EDA)<br/>Statistik Deskriptif, Histogram, Boxplot, Scatterplot, Heatmap Korelasi"]
    C --> D["4. Pemisahan Data per Provinsi<br/>5 Provinsi Kalimantan (Kalbar, Kalteng, Kalsel, Kaltim, Kaltara)"]
    D --> E1["5A. Hierarchical Clustering<br/>Matriks Jarak Euclidean -> 4 Linkage & AC -> Dendrogram"]
    D --> E2["5B. K-Means Clustering<br/>k-means++ (n_init=20) -> Elbow (WCSS) & Silhouette"]
    E1 --> F1["Penentuan K Optimal (K = 2..4)<br/>Keanggotaan & Profil 6 Variabel"]
    E2 --> F2["Penentuan K Optimal (K = 2..4)<br/>Centroid Z-Score, Jarak Centroid, Iterasi & Profil"]
    F1 --> G["6. Evaluasi Komparatif per Provinsi<br/>Silhouette, DBI, CHI, & Adjusted Rand Index (ARI)"]
    F2 --> G
    G --> H["7. Visualisasi Perbandingan & Ekspor Laporan<br/>Grafik PNG 300 DPI & Rekap Excel (.xlsx)"]
```

---

## A.4 Landasan Perhitungan Matematis SML

### 1. Standardisasi Z-Score (`StandardScaler`)
Menyamakan skala seluruh indikator ($\mu = 0$, $\sigma = 1$) agar kontribusi tiap variabel seimbang dalam perhitungan jarak:

$$z_{ij} = \frac{x_{ij} - \mu_j}{\sigma_j}$$

### 2. Koefisien Korelasi Pearson
Mengukur arah dan kekuatan hubungan linear antarindikator kesejahteraan:

$$r_{uv} = \frac{\sum_{i=1}^{n} (x_{iu} - \bar{x}_u)(x_{iv} - \bar{x}_v)}{\sqrt{\sum_{i=1}^{n} (x_{iu} - \bar{x}_u)^2} \sqrt{\sum_{i=1}^{n} (x_{iv} - \bar{x}_v)^2}}$$

### 3. Jarak Euclidean & 4 Metode *Linkage* Hierarchical Clustering
Kedekatan antar kabupaten/kota pada ruang 6 dimensi Z-score:

$$d(\mathbf{z}_i, \mathbf{z}_k) = \sqrt{\sum_{j=1}^{6} (z_{ij} - z_{kj})^2}$$

Kriteria penggabungan klaster $A$ dan $B$:
- **Single Linkage:** $D_{\text{single}}(A, B) = \min_{i \in A,\; k \in B} d(\mathbf{z}_i, \mathbf{z}_k)$
- **Complete Linkage:** $D_{\text{complete}}(A, B) = \max_{i \in A,\; k \in B} d(\mathbf{z}_i, \mathbf{z}_k)$
- **Average Linkage (UPGMA):** $D_{\text{average}}(A, B) = \frac{1}{|A|\,|B|} \sum_{i \in A} \sum_{k \in B} d(\mathbf{z}_i, \mathbf{z}_k)$
- **Ward Linkage (Minimum Variance):** $D_{\text{ward}}(A, B) = \sqrt{\frac{2\,|A|\,|B|}{|A| + |B|}} \,\|\bar{\mathbf{z}}_A - \bar{\mathbf{z}}_B\|_2$

### 4. Agglomerative Coefficient (AC — Definisi AGNES)
Mengukur kekuatan struktur pengelompokan dendrogram untuk memilih *linkage* terbaik per provinsi:

$$\text{AC} = \frac{1}{n} \sum_{i=1}^{n} \left(1 - \frac{h_{\text{first}}(i)}{h_{\text{last}}}\right)$$

### 5. K-Means Clustering & Fungsi Objektif WCSS
Dengan `init='k-means++'`, `n_init=20`, `max_iter=300`, `tol=1e-4`, `random_state=42`, K-Means meminimalkan *Within-Cluster Sum of Squares* (WCSS):

$$\text{WCSS} = \sum_{k=1}^{K} \sum_{\mathbf{z}_i \in C_k} \|\mathbf{z}_i - \boldsymbol{\mu}_k\|_2^2$$

melalui iterasi penugasan jarak centroid terdekat dan pembaruan centroid $\boldsymbol{\mu}_k^{(t+1)} = \frac{1}{|C_k^{(t)}|} \sum_{\mathbf{z}_i \in C_k^{(t)}} \mathbf{z}_i$.

### 6. Metrik Evaluasi Klasterisasi
- **Silhouette Score** (semakin tinggi semakin baik, $[-1, 1]$):
  $$s(i) = \frac{b(i) - a(i)}{\max\{a(i),\, b(i)\}}, \qquad \text{Silhouette} = \frac{1}{n} \sum_{i=1}^{n} s(i)$$
- **Davies-Bouldin Index — DBI** (semakin rendah semakin baik, $\ge 0$):
  $$\text{DBI} = \frac{1}{K} \sum_{i=1}^{K} \max_{j \neq i} \left( \frac{S_i + S_j}{M_{ij}} \right)$$
- **Calinski-Harabasz Index — CHI** (semakin tinggi semakin baik):
  $$\text{CHI} = \frac{\text{SSB} / (K - 1)}{\text{SSW} / (n - K)}$$
- **Adjusted Rand Index — ARI** (semakin mendekati 1 semakin selaras antar-metode):
  $$\text{ARI} = \frac{\sum_{i,j} \binom{n_{ij}}{2} - \left[\sum_i \binom{a_i}{2} \sum_j \binom{b_j}{2}\right] / \binom{n}{2}}{\frac{1}{2}\left[\sum_i \binom{a_i}{2} + \sum_j \binom{b_j}{2}\right] - \left[\sum_i \binom{a_i}{2} \sum_j \binom{b_j}{2}\right] / \binom{n}{2}}$$

---

## A.5 Hasil Penelitian Lengkap per Provinsi

### Statistik Deskriptif ($n = 56$) & Korelasi Pearson

| Variabel | Mean | Std. Dev | Variance | Min | Q1 (25%) | Median (50%) | Q3 (75%) | Max |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `kemiskinan` (%) | 5,38 | 1,92 | 3,68 | 1,97 | 4,21 | 4,99 | 6,24 | 10,51 |
| `tpt` (%) | 4,20 | 1,41 | 2,00 | 2,09 | 3,11 | 4,01 | 4,95 | 7,91 |
| `ipm` (indeks) | 74,58 | 3,90 | 15,21 | 67,60 | 71,78 | 74,50 | 75,83 | 83,53 |
| `air_minum` (%) | 81,41 | 12,64 | 159,76 | 50,10 | 73,47 | 82,48 | 90,95 | 100,00 |
| `sanitasi` (%) | 85,09 | 9,29 | 86,22 | 63,05 | 78,94 | 87,40 | 92,44 | 97,91 |
| `hunian` (%) | 68,94 | 14,58 | 212,50 | 26,47 | 59,39 | 70,34 | 80,29 | 95,85 |

| Variabel | `kemiskinan` | `tpt` | `ipm` | `air_minum` | `sanitasi` | `hunian` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `kemiskinan` | 1,00 | -0,20 | -0,49 | -0,38 | -0,37 | -0,31 |
| `tpt` | -0,20 | 1,00 | 0,54 | 0,45 | 0,41 | 0,44 |
| `ipm` | -0,49 | 0,54 | 1,00 | 0,41 | **0,63** | 0,45 |
| `air_minum` | -0,38 | 0,45 | 0,41 | 1,00 | 0,52 | **0,90** |
| `sanitasi` | -0,37 | 0,41 | **0,63** | 0,52 | 1,00 | **0,67** |
| `hunian` | -0,31 | 0,44 | 0,45 | **0,90** | **0,67** | 1,00 |

### Perbandingan Agglomerative Coefficient (AC) & Linkage Terbaik

| Provinsi | Single | Average | Complete | Ward | Linkage Terpilih | AC Tertinggi | $K$ Optimal |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Kalimantan Barat** | 0,4057 | 0,5889 | 0,7329 | **0,7772** | **Ward** | **0,7772** | 2 |
| **Kalimantan Tengah** | 0,5137 | 0,6556 | 0,7106 | **0,7584** | **Ward** | **0,7584** | 2 |
| **Kalimantan Selatan** | 0,4437 | 0,6146 | 0,7320 | **0,7626** | **Ward** | **0,7626** | 2 |
| **Kalimantan Timur** | 0,6508 | 0,7352 | 0,7707 | **0,7718** | **Ward** | **0,7718** | 2 |
| **Kalimantan Utara** | 0,2158 | 0,2710 | **0,2937** | 0,2908 | **Complete** | **0,2937** | 2 |

### Keanggotaan & Profil 6 Variabel — Hierarchical Clustering

| Provinsi | Klaster | Jml | Kemiskinan | TPT | IPM | Air Minum | Sanitasi | Hunian | Anggota Kabupaten/Kota |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Kalimantan Barat** | 1 | 5 | 7,96 | 2,61 | 69,72 | 68,01 | 72,97 | 56,23 | Kapuas Hulu, Landak, Melawi, Sekadau, Sintang |
| **Kalimantan Barat** | 2 | 9 | 5,64 | 5,47 | 72,60 | 91,09 | 83,66 | 81,06 | Bengkayang, Kayong Utara, Ketapang, Kubu Raya, Mempawah, Pontianak, Sambas, Sanggau, Singkawang |
| **Kalimantan Tengah** | 1 | 6 | 5,60 | 3,22 | 73,29 | 71,01 | 74,82 | 55,81 | Barito Selatan, Gunung Mas, Kapuas, Murung Raya, Pulang Pisau, Seruyan |
| **Kalimantan Tengah** | 2 | 8 | 4,75 | 4,25 | 75,45 | 84,60 | 89,54 | 71,51 | Barito Timur, Barito Utara, Katingan, Kotawaringin Barat, Kotawaringin Timur, Lamandau, Palangka Raya, Sukamara |
| **Kalimantan Selatan** | 1 | 7 | 3,37 | 3,88 | 74,20 | 70,71 | 81,89 | 52,98 | Banjar, Barito Kuala, Hulu Sungai Selatan, Kotabaru, Tanah Bumbu, Tanah Laut, Tapin |
| **Kalimantan Selatan** | 2 | 6 | 4,52 | 4,06 | 76,96 | 86,89 | 93,99 | 78,95 | Balangan, Banjarbaru, Banjarmasin, Hulu Sungai Tengah, Hulu Sungai Utara, Tabalong |
| **Kalimantan Timur** | 1 | 9 | 5,61 | 5,18 | 78,70 | 87,02 | 92,24 | 76,69 | Balikpapan, Berau, Bontang, Kutai Barat, Kutai Kartanegara, Kutai Timur, Paser, Penajam Paser Utara, Samarinda |
| **Kalimantan Timur** | 2 | 1 | 10,09 | 2,84 | 71,53 | 50,10 | 68,72 | 26,47 | Mahakam Ulu |
| **Kalimantan Utara** | 1 | 4 | 5,60 | 4,08 | 75,06 | 88,16 | 91,84 | 77,52 | Bulungan, Malinau, Tana Tidung, Tarakan |
| **Kalimantan Utara** | 2 | 1 | 5,27 | 2,61 | 69,87 | 93,96 | 78,38 | 71,86 | Nunukan |

### Konvergensi & Profil 6 Variabel — K-Means Clustering

Seluruh model K-Means konvergen sangat cepat hanya dalam **2–4 iterasi** (WCSS akhir: Kalbar `50,8862` [4 iterasi], Kalteng `26,7618` [2], Kalsel `32,2557` [2], Kaltim `32,0125` [2], Kaltara `6,8506` [2]).

| Provinsi | Klaster | Jml | Kemiskinan | TPT | IPM | Air Minum | Sanitasi | Hunian | Anggota Kabupaten/Kota |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Kalimantan Barat** | 1 | 9 | 7,49 | 3,38 | 69,87 | 76,27 | 75,52 | 64,10 | Bengkayang, Kapuas Hulu, Kayong Utara, Ketapang, Landak, Melawi, Sanggau, Sekadau, Sintang |
| **Kalimantan Barat** | 2 | 5 | 4,63 | 6,37 | 74,63 | 94,68 | 87,63 | 86,77 | Kubu Raya, Mempawah, Pontianak, Sambas, Singkawang |
| **Kalimantan Tengah** | 1 | 4 | 4,30 | 4,67 | 76,28 | 93,16 | 91,31 | 77,93 | Katingan, Kotawaringin Barat, Palangka Raya, Sukamara |
| **Kalimantan Tengah** | 2 | 10 | 5,44 | 3,46 | 73,82 | 73,02 | 80,00 | 59,52 | Barito Selatan, Barito Timur, Barito Utara, Gunung Mas, Kapuas, Kotawaringin Timur, Lamandau, Murung Raya, Pulang Pisau, Seruyan |
| **Kalimantan Selatan** | 1 | 8 | 4,14 | 3,78 | 76,44 | 84,65 | 92,18 | 76,15 | Balangan, Banjarbaru, Banjarmasin, Hulu Sungai Selatan, Hulu Sungai Tengah, Hulu Sungai Utara, Tabalong, Tapin |
| **Kalimantan Selatan** | 2 | 5 | 3,51 | 4,25 | 73,92 | 67,82 | 79,96 | 47,06 | Banjar, Barito Kuala, Kotabaru, Tanah Bumbu, Tanah Laut |
| **Kalimantan Timur** | 1 | 9 | 5,61 | 5,18 | 78,70 | 87,02 | 92,24 | 76,69 | Balikpapan, Berau, Bontang, Kutai Barat, Kutai Kartanegara, Kutai Timur, Paser, Penajam Paser Utara, Samarinda |
| **Kalimantan Timur** | 2 | 1 | 10,09 | 2,84 | 71,53 | 50,10 | 68,72 | 26,47 | Mahakam Ulu |
| **Kalimantan Utara** | 1 | 4 | 5,60 | 4,08 | 75,06 | 88,16 | 91,84 | 77,52 | Bulungan, Malinau, Tana Tidung, Tarakan |
| **Kalimantan Utara** | 2 | 1 | 5,27 | 2,61 | 69,87 | 93,96 | 78,38 | 71,86 | Nunukan |

### Perbandingan Evaluasi Hierarchical vs K-Means

| Provinsi | Metode | $K$ | Silhouette ↑ | DBI ↓ | CHI ↑ | ARI | Sorotan Hasil |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Kalimantan Barat** | Hierarchical (Ward) | 2 | 0,3287 | **0,9051** | 10,0420 | 0,1208 | Hierarchical unggul pada DBI; K-Means unggul pada Silhouette & CHI |
| **Kalimantan Barat** | **K-Means** | 2 | **0,3389** | 0,9206 | **11,1431** | | Memisahkan kawasan perkotaan/pesisir maju (Pontianak, Singkawang, Kubu Raya, Mempawah, Sambas) dengan tajam |
| **Kalimantan Tengah** | Hierarchical (Ward) | 2 | 0,3130 | 1,0206 | 9,1224 | 0,1267 | Kedua metode memetakan keseimbangan klaster wilayah yang rapi |
| **Kalimantan Tengah** | **K-Means** | 2 | **0,3290** | **0,9827** | **9,2571** | | K-Means unggul konsisten di seluruh metrik (Silhouette, DBI, CHI) |
| **Kalimantan Selatan** | Hierarchical (Ward) | 2 | 0,2990 | 1,0943 | 7,9978 | 0,4348 | Keselarasan moderat antar metode (`ARI = 0,4348`) |
| **Kalimantan Selatan** | **K-Means** | 2 | **0,3319** | **1,0489** | **8,6789** | | K-Means unggul konsisten di seluruh metrik (Silhouette, DBI, CHI) |
| **Kalimantan Timur** | **Hierarchical (Ward)** | 2 | **0,5156** | **0,2875** | **8,7901** | **1,0000** | **Konsisten 100% identik** — pemisahan paling tegas se-Kalimantan (`Silhouette = 0,5156`, `DBI = 0,2875`) |
| **Kalimantan Timur** | **K-Means** | 2 | **0,5156** | **0,2875** | **8,7901** | | Seragam mengidentifikasi **Mahakam Ulu** sebagai wilayah prioritas khusus dengan profil tersendiri |
| **Kalimantan Utara** | **Hierarchical (Complete)** | 2 | **0,1727** | **0,5335** | **1,9025** | **1,0000** | **Konsisten 100% identik** antara Hierarchical Complete dan K-Means |
| **Kalimantan Utara** | **K-Means** | 2 | **0,1727** | **0,5335** | **1,9025** | | Seragam memetakan **Nunukan** sebagai wilayah berkarakteristik khusus dibanding 4 daerah lainnya |

---

## A.6 Keunggulan & Cara Menjalankan (SML)

- **Keunggulan Utama:** Pipeline otomatis dari parsing format desimal Indonesia hingga ekspor grafik PNG 300 DPI dan rekap Excel multi-sheet; analisis kontekstual berbasis provinsi; komparasi dua paradigma klasterisasi (4 *linkage* hierarki vs `k-means++`) dengan 4 metrik evaluasi objektif.
- **Dependensi Python:** `pandas`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, `openpyxl`.
- **Cara Menjalankan:** Buka [Code_SML_Kelompok_2.ipynb](./Code_SML_Kelompok_2.ipynb) di **Google Colab**, unggah `DATA TUBES SML.xlsx` pada cell pertama, lalu jalankan seluruh cell secara berurutan.

---

# Bagian B — Tugas Besar Regresi Nonparametrik (RNP)

**Analisis Konsentrasi $\text{PM}_{2.5}$ di Beijing Menggunakan OLS, Ridge, LASSO, GAM, GAM Berpenalti, GAM Interaksi, dan GAM AR(1)** (*Kelompok 3*)

## B.1 Gambaran Umum & Dataset

Penelitian ini membangun dan membandingkan model prediksi titik konsentrasi polutan udara $\text{PM}_{2.5}$ ($\mu\text{g/m}^3$) berdasarkan kondisi meteorologi dan siklus waktu pengamatan menggunakan **Beijing PM2.5 Data (UCI Machine Learning Repository, 2010–2014)** (`PRSA_data_2010.1.1-2014.12.31.csv`).

- **Skala Data:** Dari 43.824 baris observasi per jam (13 kolom), data dibersihkan secara ketat terhadap baris respons kosong tanpa imputasi buatan dan diurutkan secara kronologis hingga menghasilkan **41.757 observasi bersih** bebas duplikasi waktu (2010: `8.091`; 2011: `8.032`; 2012: `8.295`; 2013: `8.678`; 2014: `8.661`).
- **Pendekatan Pemodelan Komprehensif:** Membandingkan **5 model utama** pada himpunan prediktor tersaring yang seragam (`OLS`, `GAM`, `Ridge`, `LASSO`, `GAM_Penalti`), dilengkapi **2 model pembanding strategis** (`OLS_9` dengan seluruh 9 prediktor serta `GAM_Interaksi` dengan interaksi tensor tekanan udara dan angin), serta **1 pengembangan lanjutan** berbasis koreksi autokorelasi `GAM_Penalti_AR1` menggunakan `mgcv::bam()`.

### Kamus Variabel Dataset Beijing $\text{PM}_{2.5}$

| Variabel | Keterangan | Satuan | Peran |
| :--- | :--- | :---: | :---: |
| `pm2.5` | Konsentrasi partikulat halus $\text{PM}_{2.5}$ | $\mu\text{g/m}^3$ | **Respons** |
| `DEWP` | Suhu titik embun (*Dew Point*) | °C | Prediktor |
| `TEMP` | Suhu udara | °C | Prediktor |
| `PRES` | Tekanan udara permukaan | hPa | Prediktor |
| `cbwd` | Arah angin gabungan (`cv`, `NE`, `NW`, `SE`) | Kategori (4 level) | Prediktor |
| `Iws` | Kecepatan angin kumulatif | m/s kumulatif | Prediktor |
| `Is` | Jam salju kumulatif | Jam | Prediktor |
| `Ir` | Jam hujan kumulatif | Jam | Prediktor |
| `month` | Bulan pengamatan | 1–12 | Prediktor (Siklik) |
| `hour` | Jam pengamatan | 0–23 | Prediktor (Siklik) |
| `year`, `day` | Tahun & hari dalam bulan | Indeks waktu | Pengurutan kronologis |
| `No` | Nomor urut baris | – | ID |

### Pembagian Data Kronologis (*Time-Aware Split*)

Urutan waktu dipertahankan penuh untuk mencegah kebocoran informasi masa depan (*no temporal leakage*):

| Skema Split | Periode | Jumlah Observasi | Proporsi (%) | Peran |
| :--- | :---: | :---: | :---: | :--- |
| **Latih Awal** | 2010–2012 | 24.418 | 58,48% | Eksplorasi, penyaringan VIF & concurvity, serta *expanding-window* 10-fold CV |
| **Validasi** | 2013 | 8.678 | 20,78% | Validasi internal seluruh model & penentuan $\lambda$ akhir Ridge dan LASSO |
| **Pengembangan (Latih Akhir)** | 2010–2013 | 33.096 | 79,26% | Estimasi parameter final seluruh model |
| **Uji Akhir** | 2014 | 8.661 | 20,74% | Evaluasi performa prediksi pada skala asli ($\mu\text{g/m}^3$) |

---

## B.2 Struktur R Markdown & Laporan HTML

Kedua file (`KODINGAN_TUBES_RNP_FINAL_FIX.Rmd` dan `KODINGAN_TUBES_RNP_FINAL_FIX.html`) terstruktur dalam **13 bagian berurutan** dengan format laporan HTML profesional (*floating table of contents*, tema `readable`, penomoran bagian otomatis, serta *code folding*):

| Bagian | Judul Bagian | Ringkasan Aktivitas & Output |
| :---: | :--- | :--- |
| **1** | Data dan Tujuan Penelitian | Memuat CSV, kamus 13 variabel, pembersihan `na.omit`, pengurutan kronologis & indeks `POSIXct` |
| **2** | Pembagian dan Transformasi Data | Split kronologis (2010–2012 / 2013 / 2014), histogram perbandingan `pm2.5` vs `log1p(pm2.5)` |
| **3** | Eksplorasi | Statistik deskriptif, matriks korelasi, kurva *smoothing* GAM 8 prediktor numerik, boxplot `cbwd`, pola rata-rata bulanan & harian |
| **4** | OLS dan Penyaringan Prediktor | Eliminasi bertahap berbasis VIF (`GVIF^(1/Df)` > 5) dan *Observed Concurvity* (> 0,8), estimasi `model_ols` (6 prediktor) & `model_ols9` (9 prediktor) |
| **5** | GAM & GAM Interaksi | Estimasi `GAM` (`tp` + `cc`, REML), visualisasi kurva *smooth*, `gam.check`, concurvity, serta `GAM_Interaksi` dengan `ti(PRES, Iws)` + plot kontur `vis.gam` |
| **6** | Ridge dan LASSO | *Expanding-window* 10-fold CV berbasis waktu (151 grid $\lambda$ dari $10^2$ hingga $10^{-8}$), kurva CV MSE, validasi $\lambda_{\min}$ vs $\lambda_{1\text{se}}$ di 2013, jalur koefisien & seleksi variabel LASSO |
| **7** | GAM Berpenalti | Estimasi `gam(..., select = TRUE, method = "REML")`, verifikasi konvergensi, identifikasi *smooth* aktif ($\text{EDF} > 0,5$), dan komparasi seleksi fitur LASSO vs GAM Berpenalti |
| **8** | Validasi Tahun 2013 | Perbandingan RMSE dan MAE skala asli seluruh 7 model pada data validasi 2013 |
| **9** | Evaluasi Uji Tahun 2014 | Perbandingan komprehensif RMSE, MAE, jumlah variabel aktif, dan EDF (termasuk EDF Ridge via SVD) pada data uji 2014 |
| **10** | Pemeriksaan Asumsi & Diagnostik | Grafik 4-panel diagnostik (Residual vs Fitted, Q-Q, Scale-Location, ACF hingga lag 168 jam), residual terhadap prediktor, skewness/kurtosis, varians antarmusim & antarjam |
| **11** | Percobaan Tambahan: GAM AR(1) | Estimasi dua tahap $\hat{\rho}$ berjarak 1 jam dengan reset `AR.start`, pemodelan `mgcv::bam(..., method="fREML", rho=...)`, diagnostik residual terkoreksi `std.rsd`, dan komparasi ACF & akurasi |
| **12** | Kesimpulan | Ringkasan otomatis model terbaik keseluruhan, model terbaik di antara 5 model utama, dan penurunan ACF lag-1 oleh AR(1) |
| **13** | Referensi & Reproduksibilitas | Daftar pustaka (UCI, ISLR, Wood 2017, dokumentasi `mgcv`), `set.seed(2026)`, dan `sessionInfo()` lengkap (`R 4.3.2`) |

---

## B.3 Alur Kerja Analisis (Pipeline RNP)

```mermaid
flowchart TD
    A["1. Import & Pembersihan Data<br/>Beijing PM2.5 (43.824 -> 41.757 obs bersih terurut kronologis)"] --> B["2. Time-Aware Split & Transformasi<br/>Latih Awal (2010-2012), Validasi (2013), Uji (2014) | Y = log(PM2.5 + 1)"]
    B --> C["3. Eksplorasi Data<br/>Statistik Deskriptif, Korelasi, Kurva Smooth, Pola Bulanan & Jam-an"]
    C --> D["4. Penyaringan Prediktor 2 Tahap<br/>Eliminasi VIF > 5 (TEMP) & Concurvity > 0,8 (DEWP, cbwd) -> 6 Prediktor Inti"]
    D --> E1["5A. Model Parametrik & Regularisasi<br/>OLS (6), OLS_9 (9), Ridge (L2), LASSO (L1) via 10-Fold CV Waktu"]
    D --> E2["5B. Model Nonparametrik (GAM)<br/>GAM Standar, GAM Berpenalti (select=TRUE), GAM Interaksi ti(PRES,Iws)"]
    E1 --> F["6. Validasi 2013 & Evaluasi Uji 2014<br/>Perbandingan RMSE, MAE Skala Asli, Jumlah Variabel, & EDF"]
    E2 --> F
    F --> G["7. Diagnostik Residual & Pengembangan GAM AR(1)<br/>Analisis ACF 168 Jam & Koreksi AR(1) via bam(fREML) -> ACF Lag-1 < 0,1"]
```

---

## B.4 Landasan Perhitungan Matematis RNP

### 1. Transformasi Respons & Evaluasi Skala Asli
Respons ditransformasikan secara logaritmik untuk menstabilkan rentang nilai tinggi, lalu dikembalikan ke skala asli ($\mu\text{g/m}^3$) non-negatif untuk evaluasi akurasi:

$$Y_i = \ln(\text{PM}_{2.5,i} + 1), \qquad \widehat{\text{PM}}_{2.5,i} = \max\left(\exp(\hat{Y}_i) - 1,\; 0\right)$$

$$\text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} \left(\text{PM}_{2.5,i} - \widehat{\text{PM}}_{2.5,i}\right)^2}, \qquad \text{MAE} = \frac{1}{n} \sum_{i=1}^{n} \left|\text{PM}_{2.5,i} - \widehat{\text{PM}}_{2.5,i}\right|$$

### 2. Penyaringan Multikolinearitas (VIF / GVIF) & Concurvity
Untuk prediktor numerik dan kategorik (`cbwd` dengan derajat bebas $\text{Df}$), digunakan ukuran setara *Generalized Variance Inflation Factor*:

$$\text{VIF}_{\text{setara},j} = \text{GVIF}_j^{1/\text{Df}_j}$$

Pada ruang nonparametrik, ketergantungan nonlinier antar fungsi *smooth* diukur melalui *Observed Concurvity* $\in [0, 1]$ (`mgcv::concurvity`), yang merupakan generalisasi nonlinier dari multikolinearitas.

### 3. Regresi Linear (OLS), Ridge ($L_2$), dan LASSO ($L_1$)
Model regresi linear terregularisasi (`glmnet`, prediktor terstandardisasi internal) meminimalkan fungsi objektif:

$$\min_{\beta_0, \boldsymbol{\beta}} \left\{ \frac{1}{2n} \sum_{i=1}^{n} \left(Y_i - \beta_0 - \sum_{j=1}^{p} \beta_j x_{ij}\right)^2 + \lambda \left[ \frac{1 - \alpha}{2} \|\boldsymbol{\beta}\|_2^2 + \alpha \|\boldsymbol{\beta}\|_1 \right] \right\}$$

- **OLS:** $\lambda = 0$
- **Ridge Regression:** $\alpha = 0$ (penalti $L_2$ menyusutkan koefisien secara halus) dengan **Effective Degrees of Freedom (EDF)** dihitung eksak dari *singular values* $d_j$ matriks desain terstandardisasi $\mathbf{Z}$:
  $$\text{EDF}_{\text{Ridge}} = 1 + \sum_{j=1}^{p} \frac{d_j^2}{d_j^2 + n\lambda}$$
- **LASSO Regression:** $\alpha = 1$ (penalti $L_1$ melakukan penyusutan sekaligus seleksi variabel otomatis hingga tepat nol)

Pemilihan $\lambda$ menggunakan **10-Fold Expanding-Window Time-Series CV** (tahun 2010 sebagai basis latih awal; tahun 2011–2012 dibagi 10 blok kronologis) pada 151 kandidat $\lambda \in [10^{-8}, 10^2]$ dan diverifikasi terhadap $\lambda_{\min}$ vs $\lambda_{1\text{se}}$ di tahun validasi 2013.

### 4. Generalized Additive Models (GAM), Interaksi Tensor, & Penalti Seleksi
Model GAM memodelkan hubungan nonlinear prediktor cuaca dan pola periodik waktu secara aditif:

$$Y_i = \beta_0 + f_{\text{tp}}(\text{PRES}_i) + f_{\text{tp},20}(\text{Iws}_i) + f_{\text{tp}}(\text{Is}_i) + f_{\text{tp}}(\text{Ir}_i) + f_{\text{cc},12}(\text{month}_i) + f_{\text{cc},24}(\text{hour}_i) + \varepsilon_i$$

- **Thin Plate Regression Spline (`bs = "tp"`):** basis fleksibel bebas penentuan *knot* manual untuk variabel meteorologi (`k = 20` untuk `Iws`).
- **Cyclic Cubic Regression Spline (`bs = "cc"`):** menjamin kesinambungan mulus ujung ke ujung pada variabel periodik bulan ($[0,5;\, 12,5]$) dan jam ($[0;\, 24]$).
- **Estimasi REML (*Restricted Maximum Likelihood*):** menyeimbangkan kecocokan data dan kekasaran kurva (*penalized likelihood*):
  $$\min \left\{ \sum_{i=1}^{n} \left(Y_i - \hat{Y}_i\right)^2 + \sum_{m} \lambda_m \int \left[f_m''(x)\right]^2 dx \right\}$$
- **GAM Interaksi:** menambahkan suku interaksi *tensor-product* murni `ti(PRES, Iws, bs = c("tp","tp"), k = c(5,5))` di atas efek utama untuk menangkap interaksi nonlinear antara tekanan udara dan kecepatan angin.
- **GAM Berpenalti (`select = TRUE`):** menambahkan penalti ganda (*double penalty* pada *null space* tiap *smooth*) sehingga suku yang tidak informatif dapat menyusut mendekati nol ($\text{EDF} > 0,5$ sebagai kriteria *smooth* aktif).

### 5. Pengembangan GAM AR(1) (`mgcv::bam`)
Untuk menangkap ketergantungan serial galat pengamatan per jam, model `GAM_Penalti_AR1` menerapkan struktur *Autoregressive* orde-1:

$$e_t = \rho\, e_{t-1} + u_t, \qquad |\rho| < 1$$

dengan $\hat{\rho}$ diestimasi dua tahap dari korelasi residual berjarak tepat 1 jam (`diff(waktu) == 3600`), dilengkapi penanda reset rangkaian otomatis `AR.start` di setiap celah waktu, serta estimasi efisien `fREML`.

---

## B.5 Hasil Penelitian Lengkap Pemodelan $\text{PM}_{2.5}$ Beijing

### 1. Hasil Penyaringan Prediktor 2 Tahap (Data Latih Awal 2010–2012)

| Tahap Penyaringan | Kriteria | Prediktor Dikeluarkan | Nilai Terukur | Hasil |
| :--- | :---: | :---: | :---: | :--- |
| **Tahap 1 — Multikolinearitas** | $\text{VIF}_{\text{setara}} > 5$ | `TEMP` | `5,3108` | Seluruh 8 prediktor tersisa memiliki VIF $\le 3,3454$ |
| **Tahap 2 — Concurvity Nonlinier** | *Observed Concurvity* $> 0,8$ | `DEWP`, `cbwd` | `0,8784` & `0,8463` | **6 prediktor inti bersih:** `PRES`, `Iws`, `Is`, `Ir`, `month`, `hour` (VIF akhir OLS `1,0064 – 1,0550`; *observed concurvity* $\le 0,6555$) |

### 2. Hasil Tuning $\lambda$ & Seleksi Fitur (Ridge, LASSO, dan GAM Berpenalti)

- **Ridge ($\alpha = 0$):** $\lambda_{\min} = 0,184785$ (RMSE validasi `102,9530`) dipilih sebagai $\lambda_{\text{final}}$, lebih tajam dibanding $\lambda_{1\text{se}} = 2,154435$ (`104,1484`).
- **LASSO ($\alpha = 1$):** $\lambda_{\min} = 0,046416$ (RMSE validasi `102,4994`) dipilih sebagai $\lambda_{\text{final}}$, mengungguli $\lambda_{1\text{se}} = 0,215443$ (`103,3526`).

| Prediktor Inti | Koefisien Ridge | Koefisien LASSO | Status LASSO | EDF GAM Berpenalti | Status GAM Berpenalti ($\text{EDF} > 0,5$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `PRES` | -0,011401 | -0,008196 | **Aktif** | 6,8528 | **Aktif** |
| `Iws` | -0,005687 | -0,005928 | **Aktif** | 13,9276 | **Aktif** |
| `Is` | 0,051685 | 0,001139 | **Aktif** | 5,1499 | **Aktif** |
| `Ir` | -0,036345 | -0,010860 | **Aktif** | 5,0092 | **Aktif** |
| `month` | -0,002084 | 0,000000 | Tersaring (linier) | 9,6084 | **Aktif** (pola siklik) |
| `hour` | -0,000140 | 0,000000 | Tersaring (linier) | 9,2168 | **Aktif** (pola siklik) |

Perbandingan ini memberikan wawasan berharga: pada model linear (**LASSO**), `month` dan `hour` menyusut ke nol sehingga model ramping menjadi 4 variabel cuaca murni; sedangkan pada **GAM Berpenalti**, kedua variabel waktu tersebut tetap sangat aktif ($\text{EDF} = 9,61$ dan $9,22$, $p < 2\times 10^{-16}$) karena hubungannya dengan $\text{PM}_{2.5}$ bersifat **siklik nonlinier** yang mampu ditangkap secara tepat oleh *cyclic cubic spline*.

### 3. Perbandingan Akurasi Lengkap — Validasi 2013 & Uji Akhir 2014 (Skala Asli $\mu\text{g/m}^3$)

Diurutkan berdasarkan **RMSE Uji 2014 terendah**:

| Peringkat | Model | Kelompok | RMSE Validasi 2013 | MAE Validasi 2013 | **RMSE Uji 2014** ↓ | **MAE Uji 2014** ↓ | Jml Variabel | EDF |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **`OLS_9`** | Pembanding Lengkap | **88,5832** | **55,5496** | **87,4142** | **54,4156** | 9 | 12,0000 |
| 2 | **`GAM_Interaksi`** | Pembanding Interaksi | 92,6229 | 60,4527 | **88,9857** | **58,5684** | 6 | 63,8093 |
| 3 | **`GAM`** | **Model Utama Terbaik** | 93,9270 | 61,0904 | **90,4163** | **59,5736** | 6 | 53,3441 |
| 4 | **`GAM_Penalti`** | Model Utama | 93,9340 | 61,1065 | **90,4434** | **59,5979** | 6 | 50,7646 |
| 5 | **`LASSO`** | Model Utama (Linear) | 102,4994 | 65,3051 | 97,0287 | 63,4495 | 4 | 5,0000 |
| 6 | **`OLS`** | Model Utama (Linear) | 102,6978 | 65,6796 | 97,1083 | 63,4719 | 6 | 7,0000 |
| 7 | **`Ridge`** | Model Utama (Linear) | 102,9530 | 65,6869 | 97,3567 | 63,5144 | 6 | 6,0501 |

**Sorotan Hasil Utama Evaluasi:**
- **Keunggulan Nyata Pemodelan Nonparametrik (GAM):** Pada masukan 6 prediktor yang sama, **GAM** unggul tegas di antara 5 model utama dengan RMSE uji **`90,4163`** dan MAE **`59,5736`** — menurunkan galat hingga **6,69 $\mu\text{g/m}^3$** dibandingkan OLS 6 prediktor (`97,1083`) serta menaikkan daya jelaskan model (*Adjusted $R^2$* meningkat dari `0,1548` pada OLS 6 prediktor menjadi **`0,278`** pada GAM, *Deviance explained* **`27,9%`**).
- **Efisiensi GAM Berpenalti:** `GAM_Penalti` (`select = TRUE`) mencapai akurasi yang hampir identik dengan GAM standar (`90,4434` vs `90,4163`) dengan struktur *smooth* lebih ringkas (**EDF `50,7646` vs `53,3441`**) dan konvergensi penuh (`TRUE`).
- **Dampak Positif Interaksi Tekanan–Angin (`ti(PRES, Iws)`):** Penambahan suku interaksi tensor pada `GAM_Interaksi` meningkatkan *Deviance explained* menjadi **`29,6%`** ($R^2_{\text{adj}} = 0,294$) sekaligus menurunkan RMSE uji menjadi **`88,9857`** dan MAE menjadi **`58,5684`**.
- **Kekuatan Patokan Lengkap & Seleksi Ringkas:** `OLS_9` mencatat RMSE uji terendah keseluruhan (**`87,4142`**, MAE **`54,4156`**, $R^2_{\text{adj}} = 0,4307$), mengonfirmasi nilai informatif kuat variabel suhu, titik embun, dan arah angin; sementara **LASSO** menjadi model linear 6-prediktor terbaik (`RMSE = 97,0287`) dengan kompleksitas paling ringkas (`4` variabel aktif, `EDF = 5,0000`).

### 4. Keberhasilan Pengembangan GAM AR(1) dalam Menekan Autokorelasi Residual

Dengan estimasi $\hat{\rho} = 0,931795$ (179 rangkaian kontinu pada data 2010–2013) menggunakan `mgcv::bam(..., method = "fREML", select = TRUE)`, model `GAM_Penalti_AR1` mencapai konvergensi penuh (`TRUE`) dengan struktur lebih efisien (`EDF = 38,5864`) serta menurunkan autokorelasi residual secara drastis di seluruh horizon waktu:

| Jenis Residual | ACF Lag 1 Jam | ACF Lag 24 Jam | ACF Lag 168 Jam (1 Minggu) | Penurunan ACF Lag 1 |
| :--- | :---: | :---: | :---: | :---: |
| **GAM Berpenalti (Sebelum AR(1))** | 0,931838 | 0,305897 | -0,020151 | – |
| **GAM Berpenalti AR(1) Terkoreksi (`std.rsd`)** | **0,097302** | **0,030499** | **0,005601** | **Turun 89,6% (masuk zona `< 0,1`)** |

---

## B.6 Keunggulan & Cara Menjalankan (RNP)

- **Keunggulan Utama:**
  - Mengolah dataset deret waktu per jam berskala besar (**41.757 observasi bersih**) dengan protokol validasi kronologis (*time-aware split* & *expanding-window* 10-fold CV) yang ketat.
  - Menerapkan penyaringan prediktor dua lapis (VIF + *Observed Concurvity*) untuk menjamin kestabilan estimasi parametrik maupun nonparametrik.
  - Menyajikan spektrum pemodelan lengkap (OLS, OLS-9, Ridge, LASSO, GAM, GAM Berpenalti, GAM Interaksi, hingga GAM AR(1) berbasis `bam`), lengkap dengan diagnostik visual 4-panel dan bukti penurunan autokorelasi hingga `< 0,1`.
  - Dilengkapi laporan HTML interaktif ([KODINGAN_TUBES_RNP_FINAL_FIX.html](./KODINGAN_TUBES_RNP_FINAL_FIX.html)) yang dapat langsung dibuka di browser tanpa perlu menjalankan ulang kode.
- **Dependensi Paket R (`R 4.3.2`):** `ggplot2`, `mgcv`, `glmnet`, `car`, `lmtest`, `knitr`, `rmarkdown`.
- **Cara Menggunakan:**
  1. **Melihat hasil langsung:** Unduh dan buka [KODINGAN_TUBES_RNP_FINAL_FIX.html](./KODINGAN_TUBES_RNP_FINAL_FIX.html) di browser.
  2. **Menjalankan ulang di RStudio:** Letakkan dataset UCI `PRSA_data_2010.1.1-2014.12.31.csv` pada folder yang sama dengan [KODINGAN_TUBES_RNP_FINAL_FIX.Rmd](./KODINGAN_TUBES_RNP_FINAL_FIX.Rmd), pasang paket R yang diperlukan, lalu klik **Knit to HTML**.
