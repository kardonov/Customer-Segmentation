# 🌿 Customer Segmentation Dashboard

Aplikasi **Streamlit** interaktif untuk eksplorasi dan pemodelan segmentasi pelanggan berdasarkan dataset Kaggle. Menampilkan EDA lengkap, visualisasi per gender, analisis korelasi, serta model Decision Tree — semua dalam tema **dark green**.

---

## 📋 Daftar Isi

- [Demo Tampilan](#demo-tampilan)
- [Fitur Aplikasi](#fitur-aplikasi)
- [Struktur Proyek](#struktur-proyek)
- [Instalasi & Menjalankan](#instalasi--menjalankan)
- [Dataset](#dataset)
- [Alur Analisis](#alur-analisis)
- [Model Machine Learning](#model-machine-learning)
- [Teknologi yang Digunakan](#teknologi-yang-digunakan)

---

## 🖥️ Demo Tampilan

Aplikasi terdiri dari **5 halaman navigasi** yang dapat diakses melalui sidebar:

| Halaman | Isi |
|---|---|
| 📊 Overview & EDA | KPI metrics, preview data, missing values, statistik deskriptif, distribusi gender & spending |
| 👩 Woman Analysis | Distribusi usia, profesi, work experience, dan tingkat pendidikan khusus pelanggan wanita |
| 👨 Man Analysis | Analisis serupa untuk pelanggan pria + perbandingan kelulusan antar gender |
| 🔗 Correlation | Heatmap Pearson, scatter Age vs Family Size, Age vs Work Experience |
| 🤖 ML Model | Decision Tree, classification report, feature importance, decision boundary, prediction sandbox |

---

## ✨ Fitur Aplikasi

- **Tema dark green** konsisten — background, chart, sidebar, metric cards
- **KPI metrics** di setiap halaman (total, per kategori usia, akurasi model)
- **Visualisasi interaktif** menggunakan Plotly (hover, zoom, pan)
- **Konfigurasi model dinamis** — slider untuk max depth, test size, dan random state
- **Prediction sandbox** — input Graduated & Spending Score → prediksi Age Category + probabilitas
- **Note box** berisi insight analitis di setiap visualisasi

---

## 📁 Struktur Proyek

```
customer-segmentation/
│
├── app.py               # Aplikasi Streamlit utama
├── requirements.txt     # Dependensi Python
└── README.md            # Dokumentasi ini
```

> Dataset di-*generate* secara programatik di dalam `app.py` dengan struktur identik terhadap dataset asli Kaggle (`train.csv`), sehingga tidak diperlukan file CSV eksternal.

---

## 🚀 Instalasi & Menjalankan

### 1. Clone / unduh file

```bash
# Pastikan app.py, requirements.txt, dan README.md berada dalam satu folder
cd customer-segmentation
```

### 2. Buat virtual environment (opsional tapi direkomendasikan)

```bash
python -m venv venv

# Aktivasi — Windows
venv\Scripts\activate

# Aktivasi — macOS / Linux
source venv/bin/activate
```

### 3. Install dependensi

```bash
pip install -r requirements.txt
```

### 4. Jalankan aplikasi

```bash
streamlit run app.py
```

Aplikasi akan terbuka otomatis di browser pada `http://localhost:8501`.

---

## 📦 Dataset

**Sumber:** [Kaggle — Customer Segmentation](https://www.kaggle.com/datasets/abisheksudarshan/customer-segmentation?select=train.csv)

### Struktur kolom

| Kolom | Tipe | Keterangan |
|---|---|---|
| `ID` | int | ID unik pelanggan *(di-drop saat cleaning)* |
| `Gender` | object | Male / Female |
| `Ever_Married` | object | Yes / No |
| `Age` | int | Usia pelanggan (18–89) |
| `Graduated` | object | Yes / No |
| `Profession` | object | 9 kategori profesi |
| `Work_Experience` | float | Tahun pengalaman kerja (0–14) |
| `Spending_Score` | object | Low / Average / High |
| `Family_Size` | float | Jumlah anggota keluarga (1–9) |
| `Var_1` | object | Variabel kategorikal tambahan *(di-drop saat cleaning)* |

### Statistik utama

- Total records: **2.627**
- Missing values terbanyak: `Work_Experience` (269), `Family_Size` (113)
- Gender: Male 1.424 · Female 1.203
- Spending Score dominan: **Low** (1.616 records)

---

## 🔄 Alur Analisis

### 1. Data Cleaning

```python
# Imputasi numerik dengan median
df['Work_Experience'] = df['Work_Experience'].fillna(3)
df['Family_Size']     = df['Family_Size'].fillna(3)

# Imputasi kategorik dengan modus
df['Ever_Married'] = df['Ever_Married'].fillna('Yes')
df['Graduated']    = df['Graduated'].fillna('Yes')
df['Profession']   = df['Profession'].fillna('Artist')

# Hapus kolom tidak relevan
df = df.drop(['ID', 'Var_1'], axis=1)

# Feature engineering — kategori usia
df['Age_Category'] = pd.qcut(df['Age'], q=3, labels=['Young', 'Mature', 'Older'])
```

### 2. Kategori Usia

| Label | Rentang Usia |
|---|---|
| Young | 18 – 35 |
| Mature | 36 – 48 |
| Older | 49 – 89 |

### 3. Temuan EDA

**Wanita:**
- Konsentrasi usia: 25–43 tahun
- Profesi terbanyak: Artist → Engineer
- Wanita tua menurun drastis setelah 3 tahun work experience
- Wanita mature & older paling banyak lulus universitas

**Pria:**
- Konsentrasi usia: 18–46 tahun
- Profesi terbanyak: Healthcare → Artist
- Healthcare didominasi pria muda; Artist oleh pria mature & older

**Korelasi:**
- Age ↔ Work_Experience: **−0.17**
- Age ↔ Family_Size: **−0.28**
- Semakin tua → keluarga lebih kecil, pengalaman kerja lebih rendah

---

## 🤖 Model Machine Learning

### Algoritma: Decision Tree Classifier

```python
from sklearn.tree import DecisionTreeClassifier

# Fitur yang digunakan (sesuai notebook asli)
X = df[['Graduated', 'Spending_Score']]
y = df['Age_Category']

alg   = DecisionTreeClassifier(max_depth=5, random_state=0)
model = alg.fit(X_train, y_train)
```

### Encoding

| Kolom | Mapping |
|---|---|
| `Spending_Score` | Low → 1, Average → 2, High → 3 |
| `Age_Category` | Young → 1, Mature → 2, Older → 3 |
| `Graduated` | Yes → 1, No → 0 |

### Performa (default config)

| Kelas | Precision | Recall | F1-Score |
|---|---|---|---|
| Young (1) | 0.77 | 0.52 | 0.62 |
| Mature (2) | 0.41 | 0.81 | 0.54 |
| Older (3) | 0.67 | 0.29 | 0.40 |
| **Accuracy** | | | **~0.54** |

### Insight Decision Tree

```
Spending_Score <= 1.5  →  class = Young
│
├── Graduated <= 0.5   →  class = Young (non-graduate)
│   └── Graduated > 0.5  →  class = Mature (graduate)
│
└── Spending_Score <= 2.5  →  class = Old
    └── Graduated <= 0.5   →  class = Mature
```

> Pelanggan dengan **pengeluaran rendah** cenderung **muda dan tidak lulus**. Pelanggan dengan **pengeluaran tinggi** cenderung **tua dan lulus universitas**.

---

## 🛠️ Teknologi yang Digunakan

| Library | Versi | Kegunaan |
|---|---|---|
| `streamlit` | 1.58.0 | Framework web app |
| `pandas` | 3.0.2 | Manipulasi data |
| `numpy` | 2.4.4 | Komputasi numerik |
| `plotly` | 6.7.0 | Visualisasi interaktif |
| `scikit-learn` | 1.8.0 | Machine learning |

---

## 📝 Catatan

- Dataset di-*generate* ulang dengan seed tetap (`seed=42`) sehingga hasil reproducible dan konsisten setiap kali dijalankan.
- Seluruh konfigurasi model (max depth, test size, random state) dapat diubah secara dinamis melalui UI tanpa perlu mengedit kode.
- Untuk menggunakan dataset asli dari Kaggle, ganti fungsi `generate_dataset()` di `app.py` dengan `pd.read_csv('train.csv')`.
