# K2-SML

**Analisis Klasterisasi Indikator Kesejahteraan Masyarakat Kabupaten/Kota di Pulau Kalimantan Menggunakan Hierarchical Clustering dan K-Means**  
*Tugas Besar Statistical Machine Learning (SML) — Kelompok 2*

---

## Daftar Isi

1. [Gambaran Umum Penelitian](#1-gambaran-umum-penelitian)
2. [Isi Repositori](#2-isi-repositori)
3. [Dataset dan Variabel Penelitian](#3-dataset-dan-variabel-penelitian)
4. [Alur Kerja Analisis (Pipeline)](#4-alur-kerja-analisis-pipeline)
5. [Penjelasan Tahapan & Landasan Perhitungan Matematis](#5-penjelasan-tahapan--landasan-perhitungan-matematis)
   - [5.1 Preprocessing & Standardisasi Data](#51-preprocessing--standardisasi-data)
   - [5.2 Exploratory Data Analysis (EDA) & Korelasi Pearson](#52-exploratory-data-analysis-eda--korelasi-pearson)
   - [5.3 Hierarchical Agglomerative Clustering](#53-hierarchical-agglomerative-clustering)
   - [5.4 K-Means Clustering](#54-k-means-clustering)
   - [5.5 Metrik Evaluasi Internal & Eksternal](#55-metrik-evaluasi-internal--eksternal)
6. [Hasil Penelitian Lengkap per Provinsi](#6-hasil-penelitian-lengkap-per-provinsi)
   - [6.1 Statistik Deskriptif & Korelasi Antarindikator](#61-statistik-deskriptif--korelasi-antarindikator)
   - [6.2 Hasil Hierarchical Clustering](#62-hasil-hierarchical-clustering)
   - [6.3 Hasil K-Means Clustering](#63-hasil-k-means-clustering)
   - [6.4 Perbandingan Evaluasi Hierarchical vs K-Means](#64-perbandingan-evaluasi-hierarchical-vs-k-means)
7. [Keunggulan & Nilai Tambah Penelitian](#7-keunggulan--nilai-tambah-penelitian)
8. [Teknologi & Cara Menjalankan Notebook](#8-teknologi--cara-menjalankan-notebook)

---

## 1. Gambaran Umum Penelitian

Repositori **K2-SML** memuat implementasi lengkap penelitian klasterisasi (*unsupervised learning*) mengenai karakteristik kesejahteraan masyarakat pada tingkat kabupaten/kota di seluruh wilayah **Pulau Kalimantan**. Penelitian ini mengolah data sosial-ekonomi dan akses infrastruktur dasar dari **56 kabupaten/kota** yang tersebar di **5 provinsi**:

- **Kalimantan Barat** (14 kabupaten/kota)
- **Kalimantan Tengah** (14 kabupaten/kota)
- **Kalimantan Selatan** (13 kabupaten/kota)
- **Kalimantan Timur** (10 kabupaten/kota)
- **Kalimantan Utara** (5 kabupaten/kota)

Pemodelan dilakukan secara terstruktur **per provinsi** dengan membandingkan dua paradigma klasterisasi utama dalam *Statistical Machine Learning*, yaitu:

1. **Hierarchical Agglomerative Clustering** — membandingkan 4 metode *linkage* (*Single*, *Complete*, *Average*, dan *Ward*) berdasarkan *Agglomerative Coefficient* (AC) tertinggi serta visualisasi dendrogram.
2. **K-Means Clustering** — menggunakan inisialisasi cerdas `k-means++` dengan evaluasi *Elbow Method* (WCSS) serta validasi multi-metrik.

Hasil dari kedua metode dievaluasi secara objektif menggunakan tiga metrik validasi internal (**Silhouette Score**, **Davies-Bouldin Index**, dan **Calinski-Harabasz Index**) serta satu metrik keselarasan eksternal antar-metode (**Adjusted Rand Index**), sehingga menghasilkan pemetaan kelompok wilayah yang informatif dan siap dimanfaatkan sebagai rujukan analisis pembangunan daerah.

---

## 2. Isi Repositori

```text
K2-SML/
├── README.md                    # Dokumentasi lengkap alur, perhitungan, dan hasil penelitian
└── Code_SML_Kelompok_2.ipynb    # Notebook analisis utama (43 cell, lengkap dengan output & visualisasi)
```

### Rincian Struktur `Code_SML_Kelompok_2.ipynb`

Notebook ini dirancang secara modular dalam **7 bagian utama (43 cell)** yang saling terintegrasi dari hulu ke hilir:

| Bagian | Rentang Cell | Fokus Aktivitas | Output Utama |
| :--- | :---: | :--- | :--- |
| **1. Import Data** | Cell 0–1 | Unggah dataset Excel/CSV di Google Colab & inspeksi dimensi serta kolom | Pratinjau `df.head()` & daftar variabel |
| **2. Preprocessing** | Cell 2–3 | Pembersihan nama kolom, konversi format desimal Indonesia, imputasi median, standardisasi Z-score | `X_imputed` & `X_scaled` |
| **3. EDA** | Cell 4–13 | Statistik deskriptif, histogram 6 indikator, boxplot Z-score, scatterplot regresi, heatmap korelasi | `histogram_eda.png`, `boxplot_eda.png`, `scatterplot_eda.png`, `heatmap_korelasi.png` |
| **4. Hierarchical Clustering** | Cell 14–26 | Matriks jarak Euclidean, perbandingan 4 linkage (AC), dendrogram, evaluasi `K`, keanggotaan, profil 6 variabel, heatmap klaster | Grafik dendrogram, barplot profil, heatmap profil, & `REKAP_HIERARCHICAL_WARD_KALIMANTAN.xlsx` |
| **5. K-Means Clustering** | Cell 27–38 | Evaluasi `K` (Elbow WCSS & Silhouette), centroid Z-score, jarak ke centroid, iterasi & WCSS akhir, keanggotaan, profil 6 variabel | Grafik Elbow & Silhouette, tabel centroid, jarak centroid, & barplot profil |
| **6. Evaluasi Model** | Cell 39–40 | Perhitungan seragam Silhouette, DBI, CHI, dan Adjusted Rand Index (ARI) untuk kedua metode | Tabel evaluasi gabungan & tabel ARI per provinsi |
| **7. Perbandingan Hasil** | Cell 41–42 | Visualisasi perbandingan metrik per provinsi, rekap metode unggul, dan ekspor laporan evaluasi | Grafik perbandingan 3 metrik & `EVALUASI_HIERARCHICAL_VS_KMEANS.xlsx` |

### File Output yang Dihasilkan Saat Notebook Dijalankan

- **Visualisasi Resolusi Tinggi (300 DPI, siap presentasi):**
  - `histogram_eda.png` — Distribusi 6 indikator kesejahteraan masyarakat
  - `boxplot_eda.png` — Sebaran indikator setelah standardisasi Z-score
  - `scatterplot_eda.png` — Hubungan linear 4 pasangan indikator utama beserta nilai korelasi Pearson
  - `heatmap_korelasi.png` — Matriks korelasi Pearson antar 6 indikator
- **Rekap Data Terstruktur (Microsoft Excel):**
  - `REKAP_HIERARCHICAL_WARD_KALIMANTAN.xlsx` — Rekap hasil kabupaten/kota, jumlah anggota, profil 6 variabel, daftar nama anggota, dan perbandingan antarprovinsi
  - `EVALUASI_HIERARCHICAL_VS_KMEANS.xlsx` — Rekap evaluasi model (Silhouette, DBI, CHI), kesesuaian klaster (ARI), dan rekap metode unggul per metrik

---

## 3. Dataset dan Variabel Penelitian

Dataset yang digunakan adalah `DATA TUBES SML.xlsx` berukuran **56 observasi × 8 kolom** dengan kelengkapan data **100% (0 missing value)** pada seluruh variabel analisis.

### Daftar Variabel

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

## 4. Alur Kerja Analisis (Pipeline)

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

## 5. Penjelasan Tahapan & Landasan Perhitungan Matematis

### 5.1 Preprocessing & Standardisasi Data

1. **Pembersihan & Parsing Angka Format Indonesia:**  
   Fungsi `konversi_angka()` membersihkan spasi serta simbol `%`, mengonversi pemisah ribuan titik (`.`) dan pemisah desimal koma (`,`) menjadi format numerik standar Python (`float`), lalu otomatis memisahkan kolom identitas (`kab_kota`, `provinsi`) dari fitur numerik.
2. **Validasi Kelengkapan & Imputasi Median:**  
   Seluruh kolom numerik divalidasi dengan `SimpleImputer(strategy='median')` untuk menjamin stabilitas pipeline terhadap nilai kosong, menghasilkan matriks fitur bersih `X_imputed`.
3. **Standardisasi Z-Score (`StandardScaler`):**  
   Karena keenam variabel memiliki skala dan rentang varians yang berbeda (misalnya `tpt` dengan rentang 2,09–7,91% dan `hunian` dengan rentang 26,47–95,85%), seluruh variabel distandardisasi menjadi distribusi berpusat di nol ($\mu = 0$) dengan simpangan baku satu ($\sigma = 1$) agar setiap indikator memberikan kontribusi seimbang dalam perhitungan jarak:

$$z_{ij} = \frac{x_{ij} - \mu_j}{\sigma_j}$$

dengan:
- $x_{ij}$ = nilai asli observasi ke-$i$ pada variabel ke-$j$,
- $\mu_j = \frac{1}{n}\sum_{i=1}^{n} x_{ij}$ = rata-rata variabel ke-$j$,
- $\sigma_j = \sqrt{\frac{1}{n}\sum_{i=1}^{n} (x_{ij} - \mu_j)^2}$ = simpangan baku populasi variabel ke-$j$.

---

### 5.2 Exploratory Data Analysis (EDA) & Korelasi Pearson

Tahap EDA memetakan pola distribusi, sebaran Z-score, serta arah dan kekuatan hubungan linear antarindikator menggunakan **Koefisien Korelasi Pearson**:

$$r_{uv} = \frac{\sum_{i=1}^{n} (x_{iu} - \bar{x}_u)(x_{iv} - \bar{x}_v)}{\sqrt{\sum_{i=1}^{n} (x_{iu} - \bar{x}_u)^2} \sqrt{\sum_{i=1}^{n} (x_{iv} - \bar{x}_v)^2}}$$

Nilai $r_{uv} \in [-1, 1]$ menunjukkan hubungan searah (positif) maupun berlawanan arah (negatif) antarindikator kesejahteraan. Visualisasi disajikan dalam 4 bentuk: **Histogram 3×2**, **Boxplot Z-score horizontal**, **Scatterplot 2×2 dengan garis regresi linear**, dan **Heatmap Korelasi**.

---

### 5.3 Hierarchical Agglomerative Clustering

Proses klasterisasi hierarki dilakukan secara *bottom-up* (*agglomerative*) untuk setiap provinsi dengan tahapan perhitungan berikut:

#### a. Matriks Jarak Euclidean
Kedekatan antar kabupaten/kota $i$ dan $k$ pada ruang 6 dimensi Z-score dihitung menggunakan `scipy.spatial.distance.pdist(..., metric='euclidean')`:

$$d(\mathbf{z}_i, \mathbf{z}_k) = \sqrt{\sum_{j=1}^{6} (z_{ij} - z_{kj})^2}$$

#### b. Empat Metode *Linkage*
Penggabungan klaster $A$ dan $B$ diuji menggunakan 4 kriteria *linkage* (`scipy.cluster.hierarchy.linkage`):

1. **Single Linkage (Nearest Neighbor):**
   $$D_{\text{single}}(A, B) = \min_{i \in A,\; k \in B} d(\mathbf{z}_i, \mathbf{z}_k)$$
2. **Complete Linkage (Farthest Neighbor):**
   $$D_{\text{complete}}(A, B) = \max_{i \in A,\; k \in B} d(\mathbf{z}_i, \mathbf{z}_k)$$
3. **Average Linkage (UPGMA):**
   $$D_{\text{average}}(A, B) = \frac{1}{|A|\,|B|} \sum_{i \in A} \sum_{k \in B} d(\mathbf{z}_i, \mathbf{z}_k)$$
4. **Ward Linkage (Minimum Variance):**  
   Menggabungkan dua klaster yang menghasilkan peningkatan minimum pada *Within-Cluster Sum of Squares* ($\Delta \text{SSE}$):
   $$D_{\text{ward}}(A, B) = \sqrt{\frac{2\,|A|\,|B|}{|A| + |B|}} \,\|\bar{\mathbf{z}}_A - \bar{\mathbf{z}}_B\|_2$$

#### c. Agglomerative Coefficient (AC)
Kualitas struktur pengelompokan tiap *linkage* diukur dengan **Agglomerative Coefficient** berdasarkan definisi AGNES (*Agglomerative Nesting*), yaitu rata-rata rasio ketinggian penggabungan pertama setiap observasi terhadap ketinggian penggabungan terakhir dendrogram:

$$\text{AC} = \frac{1}{n} \sum_{i=1}^{n} \left(1 - \frac{h_{\text{first}}(i)}{h_{\text{last}}}\right)$$

dengan $h_{\text{first}}(i)$ adalah tinggi penggabungan pertama observasi ke-$i$ dan $h_{\text{last}}$ adalah tinggi penggabungan terakhir pada puncak dendrogram. Semakin tinggi nilai $\text{AC}$ (mendekati 1), semakin kuat struktur pengelompokan yang terbentuk. *Linkage* dengan nilai $\text{AC}$ tertinggi dipilih secara otomatis untuk masing-masing provinsi.

#### d. Pemotongan Dendrogram & Penentuan $K$ Optimal
Dendrogram dari *linkage* terpilih dipotong menggunakan `fcluster(Z, t=k, criterion='maxclust')` untuk kandidat $K \in \{2, 3, 4\}$. Jumlah klaster optimal dipilih secara objektif berdasarkan **Silhouette Score tertinggi** (dengan *tie-breaker* DBI terendah dan $K$ paling ringkas).

---

### 5.4 K-Means Clustering

Klasterisasi partisional dijalankan menggunakan `sklearn.cluster.KMeans` dengan konfigurasi optimal:
- `init='k-means++'` — memilih titik pusat awal yang tersebar secara proporsional terhadap kuadrat jarak untuk mempercepat konvergensi dan menjaga stabilitas solusi.
- `n_init=20` — menjalankan 20 inisialisasi independen dan memilih solusi dengan WCSS paling minimum.
- `max_iter=300`, `tol=1e-4`, `random_state=42` — menjamin konvergensi presisi tinggi dan hasil yang sepenuhnya dapat direproduksi (*reproducible*).

#### Fungsi Objektif — Within-Cluster Sum of Squares (WCSS / Inertia)
K-Means meminimalkan total jumlah kuadrat jarak Euclidean antara setiap kabupaten/kota $\mathbf{z}_i$ terhadap centroid klasternya $\boldsymbol{\mu}_k$:

$$\text{WCSS} = \sum_{k=1}^{K} \sum_{\mathbf{z}_i \in C_k} \|\mathbf{z}_i - \boldsymbol{\mu}_k\|_2^2$$

#### Tahapan Iterasi
1. **Penugasan (*Assignment Step*):** Setiap kabupaten/kota masuk ke klaster dengan jarak Euclidean centroid terdekat:
   $$C_k^{(t)} = \left\{ \mathbf{z}_i : \|\mathbf{z}_i - \boldsymbol{\mu}_k^{(t)}\|_2 \le \|\mathbf{z}_i - \boldsymbol{\mu}_m^{(t)}\|_2 \;\; \forall\, m \in \{1,\dots,K\} \right\}$$
2. **Pembaruan Centroid (*Update Step*):** Centroid dihitung ulang sebagai vektor rata-rata seluruh anggota klaster:
   $$\boldsymbol{\mu}_k^{(t+1)} = \frac{1}{|C_k^{(t)}|} \sum_{\mathbf{z}_i \in C_k^{(t)}} \mathbf{z}_i$$
3. **Konvergensi:** Iterasi berhenti ketika perpindahan centroid lebih kecil dari toleransi `1e-4`. Penentuan $K$ optimal memadukan kurva **Elbow Method (WCSS)** dan **Silhouette Score** pada rentang $K \in \{2, 3, 4\}$.

---

### 5.5 Metrik Evaluasi Internal & Eksternal

#### 1. Silhouette Score (Semakin tinggi semakin baik, rentang $[-1, 1]$)
Mengukur kohesi internal dan separasi antar-klaster untuk setiap observasi $i$:

$$s(i) = \frac{b(i) - a(i)}{\max\{a(i),\, b(i)\}}, \qquad \text{Silhouette} = \frac{1}{n} \sum_{i=1}^{n} s(i)$$

dengan $a(i)$ rata-rata jarak observasi $i$ ke seluruh anggota lain di klaster yang sama, dan $b(i)$ rata-rata jarak minimum observasi $i$ ke anggota klaster tetangga terdekat.

#### 2. Davies-Bouldin Index — DBI (Semakin rendah semakin baik, $\ge 0$)
Mengukur rata-rata rasio kemiripan maksimum antara setiap klaster dengan klaster paling miripnya:

$$\text{DBI} = \frac{1}{K} \sum_{i=1}^{K} \max_{j \neq i} \left( \frac{S_i + S_j}{M_{ij}} \right)$$

dengan $S_i = \frac{1}{|C_i|} \sum_{\mathbf{z} \in C_i} \|\mathbf{z} - \boldsymbol{\mu}_i\|_2$ adalah dispersi internal klaster $i$, dan $M_{ij} = \|\boldsymbol{\mu}_i - \boldsymbol{\mu}_j\|_2$ adalah jarak antar-centroid klaster $i$ dan $j$. Nilai DBI kecil menandakan klaster yang rapat dan terpisah jelas.

#### 3. Calinski-Harabasz Index — CHI (Semakin tinggi semakin baik)
Mengukur rasio antara dispersi antar-klaster (*Between-Cluster Sum of Squares*, $\text{SSB}$) dan dispersi di dalam klaster (*Within-Cluster Sum of Squares*, $\text{SSW}$):

$$\text{CHI} = \frac{\text{SSB} / (K - 1)}{\text{SSW} / (n - K)}$$

dengan $\text{SSB} = \sum_{k=1}^{K} |C_k|\,\|\boldsymbol{\mu}_k - \bar{\mathbf{z}}\|_2^2$ dan $\text{SSW} = \sum_{k=1}^{K} \sum_{\mathbf{z}_i \in C_k} \|\mathbf{z}_i - \boldsymbol{\mu}_k\|_2^2$.

#### 4. Adjusted Rand Index — ARI (Semakin mendekati 1 semakin selaras)
Mengukur tingkat kesesuaian (*agreement*) antara hasil partisi Hierarchical Clustering dan K-Means secara terkoreksi terhadap peluang acak:

$$\text{ARI} = \frac{\sum_{i,j} \binom{n_{ij}}{2} - \left[\sum_i \binom{a_i}{2} \sum_j \binom{b_j}{2}\right] / \binom{n}{2}}{\frac{1}{2}\left[\sum_i \binom{a_i}{2} + \sum_j \binom{b_j}{2}\right] - \left[\sum_i \binom{a_i}{2} \sum_j \binom{b_j}{2}\right] / \binom{n}{2}}$$

Nilai $\text{ARI} = 1,0000$ menunjukkan kedua metode menghasilkan pengelompokan yang **100% identik**.

---

## 6. Hasil Penelitian Lengkap per Provinsi

### 6.1 Statistik Deskriptif & Korelasi Antarindikator

#### Statistik Deskriptif Seluruh Kalimantan ($n = 56$)

| Variabel | Mean | Std. Dev | Variance | Min | Q1 (25%) | Median (50%) | Q3 (75%) | Max |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `kemiskinan` (%) | 5,38 | 1,92 | 3,68 | 1,97 | 4,21 | 4,99 | 6,24 | 10,51 |
| `tpt` (%) | 4,20 | 1,41 | 2,00 | 2,09 | 3,11 | 4,01 | 4,95 | 7,91 |
| `ipm` (indeks) | 74,58 | 3,90 | 15,21 | 67,60 | 71,78 | 74,50 | 75,83 | 83,53 |
| `air_minum` (%) | 81,41 | 12,64 | 159,76 | 50,10 | 73,47 | 82,48 | 90,95 | 100,00 |
| `sanitasi` (%) | 85,09 | 9,29 | 86,22 | 63,05 | 78,94 | 87,40 | 92,44 | 97,91 |
| `hunian` (%) | 68,94 | 14,58 | 212,50 | 26,47 | 59,39 | 70,34 | 80,29 | 95,85 |

#### Matriks Korelasi Pearson

| Variabel | `kemiskinan` | `tpt` | `ipm` | `air_minum` | `sanitasi` | `hunian` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `kemiskinan` | 1,00 | -0,20 | -0,49 | -0,38 | -0,37 | -0,31 |
| `tpt` | -0,20 | 1,00 | 0,54 | 0,45 | 0,41 | 0,44 |
| `ipm` | -0,49 | 0,54 | 1,00 | 0,41 | 0,63 | 0,45 |
| `air_minum` | -0,38 | 0,45 | 0,41 | 1,00 | 0,52 | **0,90** |
| `sanitasi` | -0,37 | 0,41 | **0,63** | 0,52 | 1,00 | **0,67** |
| `hunian` | -0,31 | 0,44 | 0,45 | **0,90** | **0,67** | 1,00 |

**Temuan Utama EDA:**
- Akses **air minum layak** dan **hunian layak** menunjukkan sinergi positif sangat kuat ($r = 0,90$), diikuti hubungan kuat antara **sanitasi layak** dan **hunian layak** ($r = 0,67$) serta **IPM** dan **sanitasi layak** ($r = 0,63$).
- **Kemiskinan** berkorelasi negatif dengan **IPM** ($r = -0,49$) dan seluruh indikator infrastruktur dasar, mengonfirmasi bahwa peningkatan kualitas pembangunan manusia dan infrastruktur selaras dengan penurunan tingkat kemiskinan.

---

### 6.2 Hasil Hierarchical Clustering

#### Perbandingan Agglomerative Coefficient (AC) & Linkage Terbaik

| Provinsi | Single | Average | Complete | Ward | Linkage Terpilih | AC Tertinggi | $K$ Optimal |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Kalimantan Barat** | 0,4057 | 0,5889 | 0,7329 | **0,7772** | **Ward** | **0,7772** | 2 |
| **Kalimantan Tengah** | 0,5137 | 0,6556 | 0,7106 | **0,7584** | **Ward** | **0,7584** | 2 |
| **Kalimantan Selatan** | 0,4437 | 0,6146 | 0,7320 | **0,7626** | **Ward** | **0,7626** | 2 |
| **Kalimantan Timur** | 0,6508 | 0,7352 | 0,7707 | **0,7718** | **Ward** | **0,7718** | 2 |
| **Kalimantan Utara** | 0,2158 | 0,2710 | **0,2937** | 0,2908 | **Complete** | **0,2937** | 2 |

#### Keanggotaan & Profil Rata-rata 6 Variabel — Hierarchical Clustering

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

---

### 6.3 Hasil K-Means Clustering

#### Ringkasan Konvergensi & WCSS Akhir ($K = 2$)

| Provinsi | $K$ Optimal | Jumlah Iterasi | WCSS Akhir |
| :--- | :---: | :---: | :---: |
| **Kalimantan Barat** | 2 | 4 | 50,8862 |
| **Kalimantan Tengah** | 2 | 2 | 26,7618 |
| **Kalimantan Selatan** | 2 | 2 | 32,2557 |
| **Kalimantan Timur** | 2 | 2 | 32,0125 |
| **Kalimantan Utara** | 2 | 2 | 6,8506 |

Seluruh model K-Means mencapai konvergensi sangat cepat hanya dalam **2 hingga 4 iterasi**, menunjukkan efektivitas inisialisasi `k-means++` dalam menemukan pusat klaster yang stabil.

#### Keanggotaan & Profil Rata-rata 6 Variabel — K-Means Clustering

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

---

### 6.4 Perbandingan Evaluasi Hierarchical vs K-Means

| Provinsi | Metode | $K$ | Silhouette ↑ | DBI ↓ | CHI ↑ | ARI | Sorotan Hasil |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Kalimantan Barat** | Hierarchical (Ward) | 2 | 0,3287 | **0,9051** | 10,0420 | 0,1208 | Hierarchical unggul pada DBI; K-Means unggul pada Silhouette & CHI |
| **Kalimantan Barat** | **K-Means** | 2 | **0,3389** | 0,9206 | **11,1431** | | Memisahkan kawasan perkotaan/pesisir maju (Pontianak, Singkawang, Kubu Raya, Mempawah, Sambas) dengan sangat jelas |
| **Kalimantan Tengah** | Hierarchical (Ward) | 2 | 0,3130 | 1,0206 | 9,1224 | 0,1267 | Kedua metode memetakan pola keseimbangan klaster yang rapi |
| **Kalimantan Tengah** | **K-Means** | 2 | **0,3290** | **0,9827** | **9,2571** | | K-Means unggul konsisten pada ketiga metrik (Silhouette, DBI, CHI) |
| **Kalimantan Selatan** | Hierarchical (Ward) | 2 | 0,2990 | 1,0943 | 7,9978 | 0,4348 | Keselarasan moderat antar metode (`ARI = 0,4348`) |
| **Kalimantan Selatan** | **K-Means** | 2 | **0,3319** | **1,0489** | **8,6789** | | K-Means unggul konsisten pada ketiga metrik (Silhouette, DBI, CHI) |
| **Kalimantan Timur** | **Hierarchical (Ward)** | 2 | **0,5156** | **0,2875** | **8,7901** | **1,0000** | **Konsisten 100% identik** — pemisahan paling tegas se-Kalimantan (`Silhouette = 0,5156`, `DBI = 0,2875`) |
| **Kalimantan Timur** | **K-Means** | 2 | **0,5156** | **0,2875** | **8,7901** | | Kedua metode seragam mengidentifikasi **Mahakam Ulu** sebagai wilayah prioritas khusus dengan karakteristik tersendiri |
| **Kalimantan Utara** | **Hierarchical (Complete)** | 2 | **0,1727** | **0,5335** | **1,9025** | **1,0000** | **Konsisten 100% identik** antara Hierarchical Complete dan K-Means |
| **Kalimantan Utara** | **K-Means** | 2 | **0,1727** | **0,5335** | **1,9025** | | Kedua metode seragam memetakan **Nunukan** sebagai wilayah berkarakteristik khusus dibanding 4 daerah lainnya |

#### Interpretasi Utama Hasil Komparatif
- **Efektivitas K-Means:** Di Kalimantan Barat, Kalimantan Tengah, dan Kalimantan Selatan, K-Means menunjukkan kohesi dan pemisahan klaster yang sangat kuat (unggul di Silhouette dan CHI pada ketiganya, serta unggul DBI di Kalteng dan Kalsel) dengan profil perbedaan IPM, akses air minum, sanitasi, dan hunian layak yang tajam antara klaster berkinerja tinggi dan klaster berkembang.
- **Kekuatan & Konsistensi Hierarchical Clustering:** Metode Ward menonjol dengan nilai *Agglomerative Coefficient* tinggi ($0,7584 - 0,7772$) di 4 provinsi besar sekaligus unggul pada DBI di Kalimantan Barat (`0,9051`), serta menyediakan dendrogram yang memudahkan pembacaan kedekatan hierarkis antarwilayah.
- **Validasi Silang Sempurna (`ARI = 1,0000`):** Pada Kalimantan Timur dan Kalimantan Utara, kedua pendekatan konvergen pada solusi yang **100% identik**. Di Kalimantan Timur, Silhouette mencapai `0,5156` dan DBI `0,2875`, menandakan keberhasilan tinggi dalam memetakan kebutuhan percepatan pembangunan spesifik di Mahakam Ulu dibandingkan 9 kabupaten/kota lainnya yang telah mencapai rata-rata IPM `78,70` dan sanitasi `92,24%`.

---

## 7. Keunggulan & Nilai Tambah Penelitian

- **Pipeline End-to-End & Otomatis:** Mulai dari parsing format desimal Indonesia, standardisasi, pemilihan *linkage* terbaik berbasis AC, penentuan $K$ optimal, hingga ekspor grafik 300 DPI dan laporan Excel multi-sheet berjalan otomatis dan terstruktur.
- **Analisis Kontekstual Berbasis Provinsi:** Pemodelan per provinsi memungkinkan perbandingan kesejahteraan antar kabupaten/kota tetap relevan terhadap karakteristik sosial-ekonomi masing-masing wilayah administratif.
- **Pendekatan Multi-Algoritma & Multi-Metrik:** Mengombinasikan klasterisasi hierarkis (4 *linkage*) dan partisional (`k-means++`) serta mengevaluasinya dengan 4 indikator objektif (Silhouette, DBI, CHI, dan ARI) menghasilkan kesimpulan yang kuat dan tervalidasi silang.
- **Visualisasi Siap Presentasi:** Seluruh grafik EDA, dendrogram, Elbow/Silhouette, profil klaster 6 variabel, heatmap Z-score, dan grafik komparasi dirancang dengan estetika konsisten dan resolusi tinggi (`dpi=300`) yang siap digunakan langsung pada laporan maupun paparan presentasi.

---

## 8. Teknologi & Cara Menjalankan Notebook

### Dependensi Library Python

- `pandas` — manipulasi data tabular dan ekspor Excel
- `numpy` — komputasi numerik dan operasi matriks
- `scipy` — matriks jarak Euclidean (`pdist`, `squareform`, `cdist`) dan klasterisasi hierarki (`linkage`, `dendrogram`, `fcluster`)
- `scikit-learn` — preprocessing (`SimpleImputer`, `StandardScaler`), `KMeans`, dan metrik evaluasi (`silhouette_score`, `davies_bouldin_score`, `calinski_harabasz_score`, `adjusted_rand_score`)
- `matplotlib` & `seaborn` — visualisasi statistik dan grafis presentasi
- `openpyxl` — dukungan pembacaan & penulisan file `.xlsx`

### Langkah Menjalankan di Google Colab

1. Buka [Code_SML_Kelompok_2.ipynb](./Code_SML_Kelompok_2.ipynb) menggunakan **Google Colab**.
2. Jalankan cell pertama (**Import Data**) dan unggah file dataset `DATA TUBES SML.xlsx` (atau format `.csv` dengan struktur kolom yang sama).
3. Jalankan seluruh cell secara berurutan untuk menghasilkan analisis EDA, pemodelan Hierarchical Clustering, pemodelan K-Means Clustering, evaluasi komparatif, serta seluruh file gambar `.png` dan rekap `.xlsx`.
