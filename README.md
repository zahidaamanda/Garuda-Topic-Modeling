# Project Akhir Pemrosesan Teks: Analisis Tren Topik, Domain Penerapan, dan Ragam Metode Data Science di Indonesia

Repositori ini berisi implementasi **Project Akhir Pemrosesan Teks (Text Processing)** pada notebook [`Main Code.ipynb`]. Notebook menganalisis **abstrak artikel jurnal dan prosiding yang terindeks Garuda (terbitan 2021–2025)** dengan pemodelan topik untuk menjawab empat pertanyaan penelitian:

1. Bagaimana tren dan distribusi topik penelitian Data Science di Indonesia?
2. Domain penerapan apa yang dominan?
3. Metode dan algoritma komputasional apa yang dominan?
4. Bagaimana perkembangan ketiganya dari tahun ke tahun (2021–2025)?

Tiga model pemodelan topik dibandingkan, yaitu **LDA** (Bag-of-Words), **NMF** (TF-IDF), dan **BERTopic** (sentence embedding multibahasa), dengan metrik koherensi c_v, topic diversity, persentase outlier, waktu pelatihan, dan kemurnian bahasa.

## Identitas Kelompok

- **Mata kuliah:** Pemrosesan Teks (Text Processing), Semester Gasal 2026/2027
- **Program studi:** S1 Sains Data, Universitas Negeri Surabaya
- **Kelas:** 2025G
- **Dosen pengampu:** Ulfa Siti Nuraini, S.Stat., M.Stat.
- **Kelompok:** 10
- **Anggota:**
  1. **Kezia Afiya Aulia** — 2503155403
  2. **Zahida Amanda Rahma** — 25031554033
  3. **Thessalonica Alexandra Dominique Rebecca** — 25031554084

---

## Ringkasan Isi Notebook

Notebook dibagi menjadi dua bagian yang dipisahkan jelas. **Bagian A** mengambil data dan menyimpannya ke CSV (dijalankan sekali). **Bagian B** hanya membaca CSV tersebut, sehingga hasil analisis tidak berubah setiap sel dijalankan ulang.

| Bagian | Topik | Ringkasan Implementasi |
|---|---|---|
| **Konfigurasi** | Parameter utama | 11 kata kunci, rentang tahun 2021–2025, seed `42`, parameter scraping, pre-processing, dan pemodelan; fungsi `show()` (tabel) dan `cached()` (cache hasil berat) |
| **Bagian A** | Scraping Garuda → CSV | HTTP request paralel (4 pekerja, jeda 0,6 detik) dengan `retry` dan `backoff`, cek `robots.txt`, **filter tahun 2021–2025 diterapkan saat membaca hasil pencarian** sehingga halaman detail di luar rentang tahun tidak diminta, lalu hasil disimpan ke `data/garuda_hasil_scraping.csv` |
| **Bagian B.2** | Seleksi dan pembersihan | Membaca CSV, memilih tahun 2021–2025, abstrak ≥ 30 kata, relevansi kata kunci, menghapus duplikat (ID, judul, abstrak), dan mendeteksi bahasa abstrak |
| **B.3** | EDA-1 | Dokumen per tahun, bahasa, panjang abstrak, sumber terbanyak, kategori keyword, subjek Garuda |
| **B.4** | Pre-processing | Case folding, cleaning (HTML, URL, tanda baca, angka), normalisasi, tokenisasi, stopword (Indonesia, Inggris, kata generik), stemming **Sastrawi** (Indonesia) dan lemmatization **WordNet** (Inggris); hasil disimpan ke `data/garuda_preprocessed.csv` |
| **B.5** | EDA-2 | Jumlah token sebelum dan sesudah, 15 kata dan 10 bigram terbanyak, hapax, word cloud |
| **B.6** | Feature engineering | Bag-of-Words (gensim `Dictionary`), TF-IDF, sentence embedding `paraphrase-multilingual-MiniLM-L12-v2` (di-cache) |
| **B.7** | EDA-3 | Sparsity, kata TF-IDF tertinggi, cosine similarity bahasa sama vs lintas bahasa, proyeksi UMAP, contoh tetangga terdekat |
| **B.7b** | EDA-3b | Word2Vec (CBOW) dan FastText (skip-gram, n-gram 3–6), kata terdekat, kata di luar kosakata, Jaccard dan cosine, visualisasi UMAP interaktif |
| **B.8** | Pemodelan topik | LDA dan NMF untuk K = 6–30 (langkah 2), BERTopic untuk `min_topic_size` = 10, 15, 20, 30, 40; evaluasi c_v, diversity, outlier, waktu, perplexity (LDA), kemurnian bahasa |
| **B.9** | Penetapan model terbaik | Aturan keputusan: koherensi tertinggi dengan cakupan memadai (outlier ≤ 40%); bila selisih kecil terhadap LDA (c_v ≤ 0,02 dan diversity ≤ 0,05), LDA dipilih; ada slot penilaian manual (`MANUAL_OK`) |
| **B.9b** | pyLDAvis | Visualisasi interaktif LDA terbaik → `outputs/lda_pyldavis.html` |
| **B.10** | Interpretasi | Domain dan metode diekstrak dengan kamus kata kunci (multi-label), tabel topik, heatmap topik × domain, topik × metode, dan domain × metode |
| **B.11** | Analisis tren | Proporsi topik, domain, dan metode per tahun; klasifikasi naik, turun, atau stabil (perubahan relatif ±20%, kemiringan, tau Kendall); dasbor Plotly → `outputs/dasbor_interaktif.html` |
| **B.12** | Ekspor dan ringkasan | `outputs/dokumen_topik.csv` dan tabel ringkasan hasil |

---

## Hasil Utama

Angka berikut berasal dari output notebook `Main Code.ipynb`.

### Perbandingan Model (Bagian B.8–B.9)

| Model | Konfigurasi | K | c_v | Diversity | Outlier (%) | Waktu (detik) | Kemurnian bahasa |
|---|---|---:|---:|---:|---:|---:|---:|
| LDA | K = 8 | 8 | 0,682 | 0,812 | 0,0 | 5,413 | 0,985 |
| **NMF** | **K = 16** | **16** | **0,820** | **0,850** | **0,0** | **1,319** | 0,988 |
| BERTopic | `min_topic_size` = 40 | 12 | 0,617 | 0,792 | 24,418 | 12,955 | 0,679 |
| BERTopic (K disamakan) | `min_topic_size` = 40, reduksi ke K = 8 | 7 | 0,593 | 0,729 | 24,418 | 4,487 | 0,679 |

Perplexity LDA terbaik (K = 8) adalah 118,925. **Model terbaik menurut aturan keputusan adalah NMF (K = 16)**, karena memiliki koherensi dan diversity tertinggi dengan cakupan dokumen penuh (outlier 0%). Penilaian manual (`MANUAL_OK`) belum diisi, sehingga keputusan ini masih berdasarkan metrik kuantitatif.

### Topik Hasil NMF (K = 16)

| Topik | Kata kunci | Dokumen | % | Domain dominan | Metode dominan |
|---|---|---:|---:|---|---|
| T3 | students, learning, deep, teachers, school, education | 258 | 11,78 | Pendidikan (100%) | Regresi (3%) |
| T12 | machine, forest, random, model, learning, performance | 221 | 10,09 | Pendidikan (36%) | Random Forest (61%) |
| T8 | science, review, literature, learning, articles, technology | 199 | 9,08 | Media sosial & komunikasi (41%) | Time series (10%) |
| T2 | akurasi, klasifikasi, learning, algoritma, prediksi, perbandingan | 190 | 8,67 | Pendidikan (37%) | SVM (29%) |
| T15 | cluster, means, group, mining, number, process | 178 | 8,12 | Pendidikan (26%) | K-Means / clustering (69%) |
| T5 | sentiment, text, media, social, negative, public | 175 | 7,99 | Media sosial & komunikasi (78%) | Naive Bayes (25%) |
| T11 | image, cnn, deep, network, learning, neural | 146 | 6,66 | Kesehatan (42%) | Neural network (58%) |
| T7 | pembelajaran, siswa, meningkatkan, learning, pemahaman, pendidikan | 144 | 6,57 | Pendidikan (80%) | Regresi (3%) |
| T1 | algorithm, bayes, naive, classification, accuracy, optimization | 138 | 6,30 | Kesehatan (17%) | Naive Bayes (26%) |
| T9 | means, kelompok, clustering, mining, cluster, algoritma | 115 | 5,25 | Pendidikan (35%) | K-Means / clustering (82%) |
| T13 | keamanan, algoritma, enkripsi, kriptografi, pesan, cipher | 92 | 4,20 | Keamanan & forensik (40%) | Neural network (2%) |
| T14 | sentimen, sosial, media, twitter, mining, masyarakat | 85 | 3,88 | Media sosial & komunikasi (85%) | Naive Bayes (35%) |
| T10 | penjualan, produk, transaksi, pembelian, mining, barang | 80 | 3,65 | Keuangan & bisnis (86%) | Asosiasi/Apriori (54%) |
| T4 | sales, transaction, association, product, mining, apriori | 75 | 3,42 | Keuangan & bisnis (84%) | Asosiasi/Apriori (79%) |
| T16 | security, encryption, algorithm, secure, encrypted, cryptographic | 58 | 2,65 | Keamanan & forensik (95%) | K-Means / clustering (3%) |
| T6 | compression, file, code, compressing, size, storage | 37 | 1,69 | Keamanan & forensik (11%) | K-Means / clustering (8%) |

Nama topik pada tabel berupa nomor dan kata kunci hasil model. Penamaan tematik dapat diisi lewat `LABEL_MANUAL`.

### Domain Penerapan dan Metode Komputasional

Domain dan metode diekstrak dengan kamus kata kunci (satu dokumen dapat memuat lebih dari satu domain atau metode), sehingga angka berikut menggambarkan **kemunculan istilah**, bukan klasifikasi yang diverifikasi manusia.

| Domain penerapan | Dokumen | % | | Metode komputasional | Dokumen | % |
|---|---:|---:|---|---|---:|---:|
| Pendidikan | 772 | 35,2 | | K-Means / clustering | 287 | 13,1 |
| Keuangan & bisnis | 441 | 20,1 | | SVM | 264 | 12,0 |
| Media sosial & komunikasi | 417 | 19,0 | | Naive Bayes | 225 | 10,3 |
| Industri & manufaktur | 372 | 17,0 | | Random Forest | 221 | 10,1 |
| Kesehatan | 360 | 16,4 | | Neural network (ANN/MLP) | 208 | 9,5 |
| Lingkungan & energi | 289 | 13,2 | | Decision Tree | 178 | 8,1 |
| Pemerintahan & layanan publik | 268 | 12,2 | | Regresi | 172 | 7,9 |
| Keamanan & forensik | 200 | 9,1 | | KNN | 167 | 7,6 |
| Pertanian | 163 | 7,4 | | Asosiasi (Apriori) | 119 | 5,4 |
| Pariwisata & transportasi | 91 | 4,2 | | CNN | 108 | 4,9 |

Pasangan domain–metode yang paling sering muncul bersama: Keuangan & bisnis dengan Apriori (88 dokumen), Pendidikan dengan Random Forest (83), Media sosial & komunikasi dengan Naive Bayes (82), Keuangan & bisnis dengan K-Means (81), dan Pendidikan dengan K-Means (80).

### Tren 2021–2025

Dari 16 topik NMF, **5 cenderung naik, 8 turun, dan 3 stabil** (ambang perubahan relatif ±20% antara rata-rata dua tahun pertama dan dua tahun terakhir).

| Jenis | Item | Awal (%) | Akhir (%) | Δ (pp) | Status |
|---|---|---:|---:|---:|---|
| Topik | T3: students, learning, deep | 3,02 | 14,64 | +11,62 | naik |
| Topik | T8: science, review, literature | 5,44 | 12,75 | +7,31 | naik |
| Topik | T12: machine, forest, random | 6,04 | 10,76 | +4,73 | naik |
| Topik | T15: cluster, means, group | 12,24 | 5,97 | -6,27 | turun |
| Topik | T1: algorithm, bayes, naive | 9,20 | 4,74 | -4,46 | turun |
| Topik | T13: keamanan, algoritma, enkripsi | 7,23 | 3,21 | -4,02 | turun |
| Domain | Pendidikan | 24,84 | 41,73 | +16,89 | naik |
| Domain | Lingkungan & energi | 9,81 | 15,72 | +5,91 | naik |
| Domain | Media sosial & komunikasi | 16,61 | 20,55 | +3,94 | naik |
| Domain | Keuangan & bisnis | 23,56 | 17,51 | -6,04 | turun |
| Domain | Pariwisata & transportasi | 5,48 | 4,31 | -1,17 | turun |
| Metode | LSTM / RNN / GRU | 1,48 | 5,11 | +3,63 | naik |
| Metode | Random Forest | 7,72 | 12,13 | +4,41 | naik |
| Metode | Boosting (XGBoost dkk.) | 2,34 | 5,45 | +3,11 | naik |
| Metode | K-Means / clustering | 18,99 | 9,70 | -9,29 | turun |
| Metode | Asosiasi (Apriori) | 8,68 | 3,43 | -5,25 | turun |
| Metode | Naive Bayes | 13,42 | 8,87 | -4,55 | turun |

Dengan hanya lima titik tahun, hasil dibaca sebagai **kecenderungan deskriptif**, bukan bukti kausal. Jumlah dokumen juga tidak seimbang antartahun (322 dokumen pada 2021 dan 711 dokumen pada 2025).

### Keterbatasan

- Deteksi domain dan metode memakai kamus kata kunci, sehingga 13,2% dokumen tanpa domain dan 43,6% tanpa metode teridentifikasi.
- Kata kunci `algoritma` dan `algorithm` bersifat luas dan memengaruhi kata dominan serta komposisi korpus; batas 600 artikel per kata kunci dipakai untuk menjaga keseimbangan.
- Korpus dwibahasa (Inggris 67,5%, Indonesia 32,5%) membuat LDA dan NMF cenderung membentuk topik per bahasa.
- Cakupan terbatas pada artikel yang terindeks Garuda dan memiliki abstrak.
- Penilaian manual interpretabilitas topik belum dilakukan.

---

## Struktur Folder

```text
.
├── README.md
├── Main Code.ipynb
├── data/
│   ├── garuda_hasil_scraping.csv      # hasil scraping (3.092 artikel), satu-satunya sumber data analisis
│   ├── garuda_preprocessed.csv        # hasil pre-processing (token per dokumen)
│   └── cache/                         # cache embedding, Word2Vec/FastText, dan hasil model (*.pkl)
└── outputs/
    ├── dasbor_interaktif.html
    ├── dokumen_topik.csv
    ├── lda_pyldavis.html
    ├── word2vec_umap.html
    └── fig/
        ├── F01_eda_data.png
        ├── F02_eda_preprocessing.png
        ├── F03_eda_fitur.png
        ├── F03b_kemiripan_representasi.png
        ├── F04_pemilihan_parameter.png
        ├── F05_distribusi_topik.png
        ├── F06_domain_metode.png
        ├── F07_heatmap_domain_metode.png
        ├── F08_heatmap_topik_domain.png
        ├── F09_heatmap_topik_metode.png
        ├── F10_tren_topik.png
        └── F11_tren_domain_metode.png
```

Kolom pada `garuda_hasil_scraping.csv`: `id`, `judul`, `penulis`, `afiliasi`, `jurnal_prosiding`, `volume_edisi`, `tanggal_publikasi`, `tahun`, `penerbit`, `subjek_garuda`, `kategori_keyword`, `kata_kunci_pencarian`, `doi`, `tautan_garuda`, `tautan_sumber_asli`, `abstrak`, `abstrak_alt`, `tanggal_scraping`.

> **Catatan:** berkas checkpoint scraping (`garuda_ids.csv` dan `garuda_detail_raw.csv`) hanya bersifat sementara dan dihapus otomatis setelah CSV akhir tersimpan. Folder `data/cache/` berukuran besar dan dibuat ulang otomatis, sehingga dapat dikecualikan dari repositori (misalnya lewat `.gitignore`).

---

## Cara Menjalankan

### Prasyarat
- Python 3.10+ (notebook ini dijalankan pada Python 3.13)
- Koneksi internet (untuk scraping, unduh model embedding, dan data NLTK)
- Pustaka Python yang digunakan:
  - `requests`, `beautifulsoup4`, `lxml`
  - `pandas`, `numpy`, `scipy`, `scikit-learn`
  - `nltk`, `PySastrawi`, `gensim`
  - `sentence-transformers`, `bertopic`, `umap-learn`, `hdbscan`
  - `matplotlib`, `seaborn`, `wordcloud`, `plotly`, `pyLDAvis`, `nbformat`

### Menjalankan di Lokal (Jupyter / VS Code)
1. Buka `Main Code.ipynb`. Sel pertama menginstal pustaka melalui `pip install`.
2. Jalankan sel dari atas ke bawah. Pada **Bagian A**, scraping hanya berjalan jika `data/garuda_hasil_scraping.csv` belum ada. Bila CSV sudah ada, scraping dilewati dan analisis langsung membaca CSV tersebut.
3. Untuk mengulang scraping dari awal, set `FORCE_RESCRAPE = True` pada sel konfigurasi.
4. Hasil embedding, Word2Vec/FastText, dan pelatihan model disimpan di `data/cache/` sehingga menjalankan ulang notebook menghasilkan output yang sama. Untuk menghitung ulang, hapus isi `data/cache/` atau set `FORCE_RECOMPUTE = True`.

### Menjalankan di Google Colab
1. Unggah atau buka `Main Code.ipynb` di Google Colab (GPU T4 mempercepat embedding, CPU juga bisa).
2. Jalankan sel dari atas ke bawah. Pada sesi Colab, CSV hasil scraping dan CSV hasil pre-processing otomatis terunduh ke komputer.
3. Penyimpanan sesi Colab hilang saat sesi berakhir. Untuk sesi berikutnya, unggah kembali `garuda_hasil_scraping.csv` ke folder `data/` dengan nama yang sama agar scraping dilewati.

### Pengaturan Penting

| Parameter | Nilai | Fungsi |
|---|---|---|
| `YEAR_MIN`, `YEAR_MAX` | 2021, 2025 | Filter tahun saat scraping dan seleksi |
| `MAX_INRANGE_PER_KEYWORD` | 600 | Batas artikel dalam rentang tahun per kata kunci |
| `WORKERS`, `DELAY` | 4, 0,6 detik | Jumlah permintaan paralel dan jeda agar server tidak terbebani |
| `K_RANGE` | 6–30 (langkah 2) | Kandidat jumlah topik LDA dan NMF |
| `MIN_TOPIC_SIZES` | 10, 15, 20, 30, 40 | Kandidat `min_topic_size` BERTopic |
| `OUTLIER_MAX_PCT` | 40 | Batas outlier BERTopic agar cakupannya dianggap memadai |
| `MANUAL_OK` | `None` | Isi `True`/`False` per model setelah membaca kata kunci topik, lalu jalankan ulang dari bagian penetapan model |
| `LABEL_MANUAL` | `{}` | Nama tematik topik, contoh `{0: "Klasifikasi penyakit"}` |

> **Catatan Etika Scraping:** kode memeriksa `robots.txt` (hasil pemeriksaan: `/documents` diizinkan), memakai jeda antarpermintaan, dan hanya mengambil metadata yang tersedia untuk publik. Struktur halaman Garuda dapat berubah sewaktu-waktu sehingga parser pada Bagian A mungkin perlu disesuaikan.
