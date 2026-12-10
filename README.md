## INFORMASI PROYEK
**Judul Proyek:**  
Klasifikasi Sentimen Pengguna terhadap Aplikasi AI Chatbot di Indonesia Menggunakan Pendekatan Deep Learning
 
**Nama Mahasiswa:**  
Iqbal Abdullah  
Rindy Cantika Agustina Putri  
**NIM:**  
244311044  
244311057  
- **Program Studi:** Teknologi Rekayasa Perangkat Lunak
- **Mata Kuliah:** Data Science
- **Dosen Pengampu:** Gus Nanang Syaifuddin, S.Kom., M.Kom.  
- **Tahun Akademik:** 2026/2027
- **Link GitHub Repository:** https://github.com/Adzer2605/chatbot-sentiment-classification.git
- **Link Demo Streamlit:** https://sentimen-ulasan-ai.streamlit.app
- **Link Video Pembahasan:** https://youtu.be/vJm427EQyzk  
- **SDG yang Dipilih:** SDG 9 – Industri, Inovasi, dan Infrastruktur  
- **Target SDG yang Relevan:** Target 9.5 – Meningkatkan penelitian ilmiah dan kemampuan teknologi sektor industri
## 0. KERANGKA ML LIFECYCLE (L-M-O-P)
 
Laporan ini disusun mengikuti **ML Lifecycle** yang terdiri dari empat tahap berulang (iteratif):
 
| Tahap                  | Singkatan | Inti Pertanyaan                                                               | Bagian Laporan        |
| ---------------------- | --------- | ----------------------------------------------------------------------------- | --------------------- |
| **Learning Problem**   | **L**     | Apa target, objective, dan datanya?                                           | Bab 2, 3, 4, 5        |
| **Model Design**       | **M**     | Model family/arsitektur apa, hypothesis space, dan inductive bias/asumsi apa? | Bab 6 (6.x.1 – 6.x.3) |
| **Optimization**       | **O**     | Bagaimana model dilatih: loss, optimizer, tuning, regularisasi, konvergensi?  | Bab 6 (6.x.4 – 6.x.6) |
| **Predict & Evaluate** | **P**     | Seberapa baik prediksi model berdasarkan metrik evaluasi?                     | Bab 7                 |
 
```
   L (Learning Problem) ──► M (Model Design) ──► O (Optimization) ──► P (Predict & Evaluate)
          ▲                                                                   │
          └─────────────── iterasi / perbaikan berdasarkan hasil evaluasi ────┘
```
 
**Catatan untuk mahasiswa:** Setiap bagian diberi label **[L]**, **[M]**, **[O]**, atau **[P]**. Pastikan Anda dapat menjelaskan keterkaitan antar tahap, misalnya bagaimana hasil **P** mendorong perbaikan pada **L/M/O** (Bab 7.5).
 
---
 
## 1. LEARNING OUTCOMES
 
Pada proyek ini, mahasiswa diharapkan dapat:
 
1. **[L]** Mengidentifikasi masalah nyata dari **ide sendiri** yang selaras dengan salah satu tujuan **SDGs** ([Agenda 2030 – sdgs.un.org/2030agenda](https://sdgs.un.org/2030agenda)), lalu merumuskan problem statement (target, objective, data) secara jelas
2. **[L]** Melakukan analisis dan eksplorasi data (EDA) secara komprehensif (**OPSIONAL**)
3. **[L]** Melakukan data preparation yang sesuai dengan karakteristik dataset
4. **[M]** Merancang tiga model machine learning dengan justifikasi hypothesis space dan inductive bias (**WAJIB**):
   - Model baseline
   - Model machine learning / advanced
   - Model deep learning (**WAJIB**)
5. **[O]** Mengoptimasi model secara sistematis (loss function, optimizer, hyperparameter tuning, regularisasi)
6. **[P]** Menggunakan metrik evaluasi yang relevan dengan jenis tugas ML dan menganalisis hasilnya
7. Melaporkan hasil eksperimen secara ilmiah dan sistematis
8. Mengunggah seluruh kode proyek ke GitHub (**WAJIB**)
9. Menerapkan prinsip software engineering dalam pengembangan proyek
---
 
## 2. PROJECT OVERVIEW **[L]**
 
### 2.1 Latar Belakang
 
Pesatnya perkembangan teknologi Kecerdasan Buatan (Artificial Intelligence/AI), khususnya dalam domain Natural Language Processing (NLP), telah memicu adopsi secara masif aplikasi AI Chatbot di Indonesia (seperti ChatGPT, Claude, dan Gemini). Meskipun adopsinya tinggi, umpan balik dari pengguna di platform digital seperti Google Play Store sering kali tersebar heterogen dan tidak terstruktur. Pengguna menyampaikan beragam reaksi, mulai dari kepuasan terhadap responsivitas aplikasi hingga keluhan terkait "halusinasi" AI, keterbatasan pemahaman bahasa gaul Indonesia, atau kendala infrastruktur aplikasi (seperti lag atau error).
 
Untuk memahami persepsi masyarakat secara komprehensif, dibutuhkan sistem otomatisasi yang mampu mengklasifikasikan sentimen pengguna. Proyek ini penting karena mengevaluasi langsung kualitas infrastruktur perangkat lunak AI yang digunakan publik. Dengan membangun pemodelan analisis sentimen berbasis teks ulasan, pengembang aplikasi dapat memperoleh wawasan data-driven mengenai kelemahan produk mereka di pasar lokal.
 
 
**Referensi:**
 
> Minaee, S., Kalchbrenner, N., Cambria, E., Nikzad, N., Chenaghlu, M., & Gao, J. (2021). Deep Learning--based Text Classification: A Comprehensive Review. *ACM Computing Surveys (CSUR)*, 54(3), 1-40.
> Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.
> Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794.
 
### 2.2 Keterkaitan dengan SDGs (WAJIB)
 
| Komponen | Pertanyaan Panduan | Jawaban Anda |
| --- | --- | --- |
| **SDG yang dipilih** | Goal nomor berapa dan apa namanya? | SDG 9 – Industri, Inovasi, dan Infrastruktur |
| **Target SDG** | Target (misal 3.4, 13.1) mana yang paling relevan? | Target 9.5 – Meningkatkan penelitian ilmiah dan kemampuan teknologi sektor industri (khususnya pengembangan infrastruktur NLP dan aplikasi AI). |
| **Masalah nyata** | Masalah konkret apa yang diangkat? Siapa yang terdampak? | Umpan balik pengguna Indonesia terhadap aplikasi AI Chatbot (seperti ChatGPT dan Google Gemini) tersebar dalam puluhan ribu ulasan tidak terstruktur. Pengembang kesulitan memetakan keluhan spesifik seperti halusinasi jawaban, keterbatasan pemahaman bahasa gaul Indonesia, dan kendala teknis. Pihak terdampak: pengguna akhir (pelajar, pekerja, masyarakat umum) dan pengembang aplikasi AI. |
| **Peran ML** | Mengapa ML/DL cocok? Apa keputusan atau proses yang dibantu? | Klasifikasi sentimen teks berbahasa Indonesia dengan ML/DL mengotomatiskan pelabelan puluhan ribu ulasan menjadi positif, netral, dan negatif. Proses yang dibantu adalah evaluasi kualitas layanan dan penentuan prioritas perbaikan fitur/infrastruktur aplikasi AI. |
| **Indikator kontribusi** | Bagaimana hasil model berkontribusi pada target SDG (langsung/tidak langsung)? | Tidak langsung: performa model klasifikasi sentimen (Accuracy dan F1-Score) serta analisis kesalahan pada *confusion matrix* menghasilkan pemetaan kelemahan AI di mata pengguna Indonesia yang dapat dijadikan masukan evaluasi pengembangan teknologi lokal. |
| **Pertimbangan etika** | Risiko bias, privasi, atau dampak salah prediksi? | Privasi: ulasan bersifat publik tetapi memuat `userName`, sehingga kolom identitas pengguna tidak digunakan dalam pemodelan dan analisis dilakukan secara agregat. Bias: ulasan Google Play Store cenderung didominasi pengguna dengan pengalaman ekstrem (sangat puas atau sangat kecewa) serta mengandung sarkasme dan bahasa gaul yang berisiko memicu bias klasifikasi. Dampak salah prediksi: keluhan negatif yang terprediksi positif dapat membuat bug atau kelemahan kritis AI terabaikan, sehingga metrik F1-Score dan analisis *confusion matrix* dipantau ketat. |
 
**Sumber ide:** Pengamatan langsung terhadap tingginya adopsi aplikasi AI Chatbot di kalangan mahasiswa dan masyarakat Indonesia, serta banyaknya keluhan mengenai akurasi jawaban dan pemahaman bahasa Indonesia pada kolom ulasan Google Play Store.
 
### 2.3 Ringkasan Alur Lifecycle Proyek
 
Pada tahap **L**, masalah dirumuskan sebagai klasifikasi teks multikelas (positif, netral, negatif) menggunakan dataset `indonesian_ai_chatbots_reviews.csv` (29.198 ulasan periode Juni 2023 – November 2026), dilanjutkan pembersihan teks, normalisasi bahasa tidak baku, ekstraksi fitur TF-IDF / tokenisasi, dan *stratified splitting* tanpa *data leakage*. Pada tahap **M**, dirancang tiga model: Linear SVM sebagai baseline, XGBoost sebagai model advanced, serta Bidirectional LSTM (Bi-LSTM) dengan *Word Embedding* sebagai model deep learning. Pada tahap **O**, dilakukan *hyperparameter tuning* untuk model ML serta optimasi *learning rate*, *batch size*, *dropout*, dan pelatihan maksimal 100 *epoch* dengan *early stopping* untuk Bi-LSTM. Pada tahap **P**, ketiga model dievaluasi pada *test set* menggunakan Accuracy, F1-Score, dan Confusion Matrix, lalu hasil *error analysis* digunakan untuk satu iterasi perbaikan pada tahap L/M/O.
 
---
 
## 3. BUSINESS UNDERSTANDING / PROBLEM UNDERSTANDING **[L]**
 
### 3.1 Problem Statements
 
1. Ulasan pengguna aplikasi AI Chatbot di Indonesia berjumlah puluhan ribu dan tidak terstruktur sehingga sulit dianalisis secara manual; dibutuhkan model otomatis untuk mengklasifikasikan sentimen (positif, netral, negatif).
2. Teks ulasan berbahasa Indonesia mengandung banyak *noise* (emoji, tanda baca berlebih, singkatan, dan bahasa gaul/*slang*) sehingga memerlukan *preprocessing* teks yang tepat tanpa menimbulkan *data leakage*.
3. Model berbasis frekuensi kata (TF-IDF) seperti Linear SVM dan XGBoost cenderung kesulitan memahami urutan konteks kalimat, negasi, dan sarkasme, sehingga diperlukan perbandingan adil dengan arsitektur *deep learning* sekuensial (*Bi-LSTM*).
4. Diperlukan analisis kelemahan AI secara objektif melalui *error analysis* pada *confusion matrix* untuk mengetahui pola keluhan pengguna yang paling sering terjadi atau sulit dideteksi model.
### 3.2 Formulasi Learning Problem (WAJIB)
 
| Komponen | Pertanyaan Panduan | Jawaban Anda |
| --- | --- | --- |
| **Target** | Apa yang diprediksi? Jenis tugas (klasifikasi biner/multikelas, regresi, forecasting, clustering, dll.)? | Label sentimen ulasan (kolom `sentiment`: **positif, netral, negatif**) berdasarkan teks pada kolom `content`. Jenis tugas: klasifikasi teks multikelas (3 kelas), *Natural Language Processing*. |
| **Objective** | Apa yang dioptimalkan/diminimalkan secara matematis (misal: cross-entropy, MSE)? Metrik keberhasilan utama? | Meminimalkan *hinge loss* dengan regularisasi L2 (pada Linear SVM) serta *multi-class log-loss* / *categorical cross-entropy* (pada XGBoost dan Bi-LSTM). Metrik keberhasilan utama: **F1-Score (Weighted/Macro)** dan **Accuracy**, dilengkapi Precision, Recall, serta **Confusion Matrix** untuk analisis kesalahan. |
| **Data** | Sumber, ukuran, jenis, dan asumsi tentang data (i.i.d.? distribusi train vs test?) | Berkas `indonesian_ai_chatbots_reviews.csv`. Jenis: teks ulasan aplikasi AI Chatbot berbahasa Indonesia. Ukuran: 29.198 baris × 15 kolom (kolom utama: `content`, `sentiment`, `score`, `appName`, `contentLength`, `wordCount`), ±6,6 MB, periode Juni 2023 – November 2026. Asumsi: data dianggap i.i.d. setelah pembersihan duplikat dan dibagi menggunakan *stratified split* agar distribusi kelas antara *train* dan *test* tetap konsisten. |
 
### 3.3 Goals
 
1. Membangun pipeline klasifikasi sentimen tiga kelas pada ulasan aplikasi AI Chatbot Indonesia dengan target **Accuracy > 80%** dan **F1-Score ≥ 0,80** pada *test set*.
2. Mengukur dan membandingkan performa tiga pendekatan model: Linear SVM (baseline), XGBoost (advanced), dan Bi-LSTM dengan *Word Embedding* (deep learning) secara objektif.
3. Menganalisis kelemahan AI di mata pengguna Indonesia serta pola kesalahan klasifikasi (seperti sarkasme dan negasi) melalui *confusion matrix*.
4. Menghasilkan kode dan eksperimen yang *reproducible* (*random seed* tetap, versi pustaka tercatat, dan terunggah rapi di GitHub).
5. **Kontribusi SDG 9:** Menyediakan sistem evaluasi sentimen otomatis untuk memetakan kualitas dan kelemahan aplikasi AI Chatbot di Indonesia guna mendukung peningkatan kapabilitas teknologi industri (Target 9.5).
### 3.4 Solution Approach **[M]**
 
#### **Model 1 – Baseline Model**
 
**Linear Support Vector Machine (Linear SVM)** dengan ekstraksi fitur TF-IDF. Model ini dipilih sebagai pembanding dasar karena sangat efisien pada ruang fitur teks berdimensi tinggi (*sparse matrix*) dan bekerja dengan mencari *hyperplane* pemisah bermargin maksimum, sehingga memberikan tolok ukur (*benchmark*) linier yang kuat sebelum beralih ke model non-linier dan *deep learning*.
 
#### **Model 2 – Advanced / ML Model**
 
**XGBoost (Extreme Gradient Boosting)** dengan fitur TF-IDF dan fitur numerik tambahan (`contentLength` dan `n_excl`). Model ini dipilih karena menerapkan teknik *gradient boosting* yang membangun pohon keputusan secara sekuensial untuk memperbaiki kesalahan prediksi pohon sebelumnya, sehingga mampu menangkap pola interaksi non-linier antar fitur kata dan panjang teks.
 
#### **Model 3 – Deep Learning Model (WAJIB)**
 
**Bidirectional LSTM (Bi-LSTM)** dengan Word Embedding (jenis data: teks). Model ini dipilih untuk menutupi keterbatasan Linear SVM dan XGBoost yang hanya melihat frekuensi kata tanpa urutan. Bi-LSTM memproses urutan token dari dua arah (maju dan mundur) sehingga mampu menangkap konteks kalimat, negasi, dan hubungan semantik antar kata. Model dilatih maksimal 100 epoch dengan early stopping, optimizer AdamW, regularisasi Dropout, plot loss dan accuracy per epoch, serta evaluasi penuh pada test set.
 
---
 
## 4. DATA UNDERSTANDING **[L]**
 
### 4.1 Informasi Dataset
 
**Sumber Dataset:**  
Kaggle — *Indonesian AI Mobile Apps Sentiment Dataset (2026)* oleh khairan7 (lisensi MIT)  
https://www.kaggle.com/datasets/khairan7/indonesian-ai-mobile-apps-sentiment-dataset-2026
 
**Deskripsi Dataset:**
 
- Jumlah baris (rows): 29.198 ulasan
- Jumlah kolom (columns/features): 15
- Tipe data: Text (NLP), dengan kolom pendukung tabular (numerik, kategorikal, datetime)
- Ukuran dataset: ±6,6 MB (6.609.278 byte)
- Format file: CSV (`indonesian_ai_chatbots_reviews.csv`), UTF-8
- Cakupan: ulasan Google Play Store Indonesia untuk 8 aplikasi (ChatGPT, Google Gemini, Character.AI, Grok, DeepSeek, Perplexity, Claude, Microsoft Copilot), periode 9 Juni 2023 – 2 November 2026
- Label: `sentiment` diturunkan dari rating bintang (1–2 = negatif, 3 = netral, 4–5 = positif), bukan dilabeli manual
### 4.2 Deskripsi Fitur
 
| Nama Fitur | Tipe Data | Deskripsi | Contoh Nilai | Peran dalam Pemodelan |
|------------|-----------|-----------|--------------|-----------------------|
| `reviewId` | String (UUID) | ID unik ulasan | `21ee8bff-764b-...` | Tidak dipakai (identitas) |
| `appName` | Categorical (8 kelas) | Nama aplikasi | ChatGPT, Claude | Hanya untuk EDA |
| `appId` | String | ID paket aplikasi di Play Store | `com.openai.chatgpt` | Tidak dipakai (duplikat `appName`) |
| `userName` | String | Nama pengguna pengulas | (disamarkan) | **Dibuang** (privasi) |
| `content` | String | Teks ulasan (maks. 500 karakter) | "sangat membantu" | **Fitur utama** |
| `score` | Integer (1–5) | Rating bintang | 1, 3, 5 | **Dibuang dari fitur** (sumber label, risiko *leakage*) |
| `thumbsUpCount` | Integer | Jumlah "membantu" pada ulasan | 0, 4 | Tidak dipakai |
| `reviewCreatedVersion` | String | Versi aplikasi saat ulasan dibuat | `1.2026.293` | Tidak dipakai (21,32% kosong) |
| `at` | Datetime | Waktu ulasan dibuat | 2026-11-02 15:51:40 | Hanya untuk EDA |
| `replyContent` | String | Balasan developer | (kosong) | Tidak dipakai (99,47% kosong) |
| `repliedAt` | Datetime | Waktu balasan developer | (kosong) | Tidak dipakai (99,47% kosong) |
| `sentiment` | Categorical | **Label target** (Bahasa Indonesia) | positif, netral, negatif | **Target (Y)** |
| `sentiment_en` | Categorical | Label target versi Inggris | positive, neutral, negative | Dibuang (duplikat target) |
| `contentLength` | Integer | Jumlah karakter `content` | 15, 71 | Fitur numerik (XGBoost) |
| `wordCount` | Integer | Jumlah kata `content` | 2, 9 | Tidak dipakai (berkorelasi 0,99 dengan `contentLength`) |
 
### 4.3 Kondisi Data
 
- **Missing Values:** Ada pada 3 kolom, semuanya kolom yang tidak dipakai: `reviewCreatedVersion` 6.225 baris (21,32%), `replyContent` dan `repliedAt` masing-masing 29.044 baris (99,47%). Kolom `content` dan `sentiment` lengkap (0%).
- **Duplicate Data:** Tidak ada duplikat pada `reviewId` maupun baris utuh, tetapi **teks ulasan duplikat sebanyak 5.666 baris (19,4%)**. Dari jumlah itu, **260 teks unik memiliki label yang bertentangan** (teks sama, rating berbeda, misalnya ulasan "bagus" yang diberi rating rendah). Contoh teks paling sering berulang: "bagus", "mantap", "good", "sangat membantu".
- **Outliers:** `contentLength` (batas atas IQR 248 karakter) memiliki 2.536 baris di atasnya (8,7%); `wordCount` (batas atas 39,5 kata) memiliki 2.610 baris (8,9%). Nilai maksimum 500 karakter / 104 kata karena batas panjang Play Store. `thumbsUpCount` sangat miring (kuartil ke-3 = 0, maksimum 2.743), tetapi tidak dipakai.
- **Imbalanced Data:** Ada. Positif 13.921 (47,7%), negatif 10.707 (36,7%), netral 4.570 (15,7%); rasio kelas terbesar : terkecil ≈ 3,05 : 1. Kelas **netral** adalah minoritas.
- **Noise:**
  - Emoji pada 2.813 ulasan (9,6%) dan karakter berulang seperti "baguuuus" pada 2.498 ulasan (8,6%).
  - Bahasa gaul/singkatan (gak, bgt, yg, udh, dll.) pada ±8.089 ulasan (±27,7%) dan campuran bahasa Inggris pada ±2.761 ulasan (±9,5%) (estimasi berbasis daftar kata).
  - Ulasan sangat pendek: 8.281 ulasan (28,4%) hanya 1–2 kata sehingga konteksnya minim.
  - **Label noise:** label berasal dari rating, sehingga ada ulasan yang isinya tidak selaras dengan bintang (contoh: "puas" dengan rating 2, "lumayan" dengan rating 2, atau ulasan bernada campuran dengan rating 3).
- **Data Quality Issues:**
  - Sebaran aplikasi dan waktu tidak merata: 83,1% ulasan berasal dari 2026 (2023: 84; 2024: 806; 2025: 4.050; 2026: 24.258); ulasan ChatGPT baru ada sejak Juni 2026 dan Gemini sejak April 2026, sedangkan Perplexity sejak Juni 2023. Pengambilan sampel memakai kuota rating per aplikasi (ChatGPT, Gemini, dan Character.AI masing-masing tepat 2.000 negatif / 1.000 netral / 2.000 positif), sehingga proporsi kelas per aplikasi tidak mencerminkan populasi sebenarnya.
  - `contentLength` dan `wordCount` konsisten dengan `content` (0 ketidaksesuaian), sehingga aman dipakai.
- **Asumsi Data (i.i.d., distribusi train-test, potensi data leakage):**
  - Ulasan diasumsikan i.i.d. secara pendekatan setelah deduplikasi, dengan catatan adanya pergeseran aplikasi/waktu (lihat di atas) sebagai keterbatasan. *Stratified split* menjaga distribusi kelas train-validation-test tetap sama.
  - Potensi *leakage* yang diidentifikasi: (1) `score` menentukan `sentiment` secara deterministik (1–2 → negatif, 3 → netral, 4–5 → positif), sehingga **tidak boleh** dipakai sebagai fitur; begitu pula `sentiment_en`; (2) teks identik yang jatuh di train dan test, ditangani dengan deduplikasi **sebelum** splitting; (3) TF-IDF, tokenizer, dan *class weight* hanya di-*fit* pada data training.
### 4.4 Exploratory Data Analysis (EDA)
 
#### Visualisasi 1: Distribusi Kelas Sentimen dan Komposisi per Aplikasi
 
![Distribusi kelas sentimen](reports/figures/eda_01_distribusi_kelas.png)
 
**Insight:**  
Dataset tidak seimbang: positif 47,7%, negatif 36,7%, netral hanya 15,7%. Komposisi per aplikasi juga berbeda tajam: ChatGPT, Gemini, dan Character.AI memakai kuota tetap (2.000/1.000/2.000), sedangkan Microsoft Copilot dan Perplexity didominasi ulasan positif. Kelas netral yang sedikit dan ambigu diperkirakan paling sulit diprediksi, sehingga F1-Score macro per kelas wajib dipantau, tidak cukup hanya *accuracy*.
 
#### Visualisasi 2: Distribusi Panjang Ulasan menurut Sentimen
 
![Panjang teks per sentimen](reports/figures/eda_02_panjang_teks.png)
 
**Insight:**  
Median jumlah kata ulasan negatif (11) dan netral (9) lebih dari dua kali ulasan positif (4). Rata-rata panjangnya juga berbeda (negatif 107,6; netral 97,7; positif 59,4 karakter). Pengguna yang puas cenderung menulis singkat ("bagus", "mantap"), sedangkan pengguna yang kecewa menjelaskan masalahnya. Panjang teks karenanya menjadi sinyal yang berguna (dasar pemakaian `contentLength` pada XGBoost), dan distribusinya sangat miring ke kanan sehingga panjang sekuens Bi-LSTM perlu dibatasi (*truncation*).
 
#### Visualisasi 3: Kata Paling Sering vs Kata Paling Khas per Kelas

![Kata teratas per kelas](reports/figures/eda_03_kata_teratas.png)

**Insight:**  
Baris atas (frekuensi mentah) menunjukkan kata umum seperti "tidak" dan "tapi" muncul di **ketiga** kelas, sehingga kata itu sendiri tidak membedakan kelas. Maknanya bergantung pada kombinasi kata (misalnya "tidak bagus" lawan "bagus"), sehingga negasi tidak boleh dibuang sebagai *stopword* dan bigram (TF-IDF) serta Bi-LSTM yang menangkap urutan kata dipakai. Baris bawah (log-odds) menampilkan kata yang benar-benar khas per kelas: negatif ditandai kata umpatan dan keluhan ("payah", "sampah", "bodoh"), positif ditandai pujian ("mantap", "membantu", "keren", "best"), sedangkan kelas netral **tidak memiliki kosakata khas yang jelas** (kata-katanya jarang dan beragam). Ini memperkuat dugaan bahwa kelas netral paling sulit diprediksi. Kemunculan kata Inggris ("nice", "best", "anymore") menunjukkan *code-mixing*.

---
 
## 5. DATA PREPARATION **[L]**
 
### 5.1 Data Cleaning
 
```
Alur jumlah baris:
29.198 (data mentah)
 → 23.272  hapus 260 teks berlabel konflik (5.219 baris) + salinan identik sisanya
 → 23.229  hapus 43 ulasan kosong setelah pembersihan teks
 → 22.656  deduplikasi ulang pada teks bersih (507 duplikat + 66 teks konflik)
Data akhir: 22.656 baris (berkurang 22,4%)
```
 
1. **Missing values:** `content` dan `sentiment` lengkap. Kolom yang kosong (`reviewCreatedVersion`, `replyContent`, `repliedAt`) tidak dipakai, sehingga **dibuang tanpa imputasi**. *Alasan:* imputasi pada kolom 99% kosong tidak bermakna dan tidak relevan bagi target.
2. **Duplikat & label konflik:** teks identik dengan label berbeda dihapus seluruhnya (260 teks) karena labelnya ambigu; salinan identik berlabel sama disisakan satu (`drop_duplicates`). Deduplikasi diulang setelah pembersihan teks (huruf besar/kecil, tanda baca) untuk menangkap duplikat yang hanya berbeda format. *Alasan:* mencegah teks yang sama masuk ke train dan test sekaligus (*leakage*) dan mencegah kata generik ("bagus") mendominasi pelatihan. Hasil verifikasi: **irisan teks train–test = 0** dan train–validation = 0.
3. **Ulasan kosong setelah pembersihan:** 43 baris (hanya simbol/tanda baca) dibuang karena tidak memiliki informasi.
4. **Outlier:** ulasan panjang (>248 karakter) **tidak dibuang**. *Alasan:* panjang merupakan karakteristik valid ulasan (batas Play Store 500 karakter) dan justru informatif untuk kelas negatif; pengaruhnya dikendalikan lewat batas `max_len` pada Bi-LSTM.
5. **Konversi tipe data:** `at` dikonversi ke `datetime` (untuk EDA); `content` dipastikan bertipe string; label dipetakan ke angka (lihat 5.3).
6. **Kolom dibuang:** `reviewId`, `userName` (privasi), `appId`, `replyContent`, `repliedAt`, `reviewCreatedVersion`, `thumbsUpCount`, `sentiment_en`, dan **`score`** (penentu label, risiko *leakage*).
### 5.2 Feature Engineering
 
**Creating new features**
 
| Fitur baru | Cara membuat | Alasan |
|------------|--------------|--------|
| `n_excl` | Jumlah tanda seru (`!`) pada `content` asli | Tanda seru penanda penekanan emosi (puas atau kecewa), tetapi hilang saat tanda baca dihapus pada pembersihan teks |
 
Fitur ini dipakai XGBoost bersama `contentLength`. Fitur dihitung dari teks asli sebelum dibersihkan.
 
### 5.3 Data Transformation
 
| Langkah | Alasan |
|---------|--------|
| *Lowercasing* | Menyatukan "Bagus", "BAGUS", "bagus" |
| Emoji diubah menjadi token teks (`emo_jempol_ke_atas`) memakai pustaka `emoji` | Emoji membawa sentimen kuat (2.659 ulasan memuat emoji) dan akan hilang jika sekadar dihapus |
| Karakter berulang diringkas maksimal 2 ("baguuus" → "bagus") | Mengurangi variasi kosakata akibat penekanan |
| Hapus tanda baca dan simbol | Mengurangi *noise* |
| Normalisasi bahasa gaul dengan kamus (52 entri, mis. gak→tidak, bgt→banget, yg→yang) | Menyatukan ejaan tidak baku (±27,7% ulasan) |
| **Stopword tidak dihapus** | Kata negasi ("tidak", "bukan", "kurang") menentukan polaritas (lihat Visualisasi 3) |
| **Stemming tidak dilakukan** | Stemmer baku (mis. Sastrawi) kurang andal untuk bahasa gaul; model akan dicoba tanpa stemming terlebih dahulu dan dapat dievaluasi ulang pada iterasi di Bab 7.5 |
 
**Transformasi khusus per model** (semua di-*fit* **hanya pada data training**):
 
| Model | Transformasi | Parameter awal |
|-------|--------------|----------------|
| Linear SVM, XGBoost | TF-IDF | `ngram_range=(1,2)`, `max_features=20000`, `min_df=2`, `sublinear_tf=True` |
| XGBoost | Gabungan TF-IDF + fitur numerik | Scaling tidak diperlukan (model berbasis pohon tidak sensitif skala) |
| Bi-LSTM | Tokenisasi → indeks kata → *padding* | Kosakata: kata dengan frekuensi ≥ 2 di data training (7.555 kata) + token `<OOV>`; `max_len = 64` (persentil ke-95 panjang teks = 62 kata, maks. 103); *padding/truncating* di akhir; *embedding layer* dilatih dari awal |
| Semua | *Label encoding* | negatif = 0, netral = 1, positif = 2; pada Bi-LSTM berupa indeks kelas yang langsung dipakai `CrossEntropyLoss` |
  
### 5.4 Data Splitting
 
**Strategi:** *stratified split* berdasarkan `sentiment`, `random_state=42`, dilakukan **setelah** deduplikasi, dalam dua tahap (70% train, lalu sisa 30% dibagi dua sama besar).
 
```
Total data bersih: 22.656 sampel
- Training set  : 70%  (15.859 samples)
- Validation set: 15%  ( 3.398 samples)
- Test set      : 15%  ( 3.399 samples)
Random state: 42
```
 
| Split | Negatif | Netral | Positif | Total |
|-------|---------|--------|---------|-------|
| Train | 6.833 (43,09%) | 2.594 (16,36%) | 6.432 (40,56%) | 15.859 |
| Validation | 1.464 (43,08%) | 556 (16,36%) | 1.378 (40,55%) | 3.398 |
| Test | 1.465 (43,10%) | 555 (16,33%) | 1.379 (40,57%) | 3.399 |
 
**Alasan:** *stratified* menjaga proporsi kelas minoritas (netral) tetap sama di semua split sehingga evaluasi adil. *Validation set* dipakai untuk *tuning* dan *early stopping* (Bab 6), sedangkan **test set disimpan terpisah (`data/processed/test.csv`) dan baru dipakai sekali pada Bab 7**. TF-IDF, tokenizer, dan *class weight* di-*fit* hanya pada training lalu diterapkan (`transform`) ke validation dan test.
 
### 5.5 Data Balancing
 
Setelah pembersihan, rasio kelas terbesar : terkecil pada data training adalah 2,63 : 1 (negatif 6.833 : netral 2.594). Ketidakseimbangan ini tergolong sedang, sehingga dipilih ***class weight*** (bobot kelas), **hanya pada data training**:
 
| Kelas | Bobot (`n / (3 × n_kelas)`) |
|-------|-----------------------------|
| negatif | 0,7736 |
| netral | 2,0379 |
| positif | 0,8219 |
 
- Linear SVM: `class_weight='balanced'`; XGBoost: `sample_weight` dari bobot di atas; Bi-LSTM: parameter `weight` pada `CrossEntropyLoss`.
- **Alasan tidak memakai SMOTE/*undersampling*:** SMOTE pada TF-IDF yang *sparse* menghasilkan sampel sintetis yang bukan teks nyata, sedangkan *undersampling* membuang sekitar 60% data kelas mayoritas. *Class weight* tidak mengubah data dan setara dengan penalti kesalahan lebih besar pada kelas netral.
- Validation dan test **tidak diseimbangkan** agar mencerminkan distribusi nyata; evaluasi memakai F1 macro dan *confusion matrix*.
### 5.6 Ringkasan Data Preparation
 
| Langkah | **Apa** | **Mengapa** | **Bagaimana** |
|---------|---------|-------------|---------------|
| Seleksi kolom | Hanya `content` dan `sentiment` (+ fitur numerik turunan) dipakai | `score` membocorkan label; `userName` melanggar privasi; sisanya tidak relevan | `drop` kolom |
| Deduplikasi & label konflik | 29.198 → 22.656 baris | Mencegah *leakage* dan label ambigu | `drop_duplicates` pada teks (mentah, lalu bersih) + hapus teks berlabel ganda |
| Pembersihan teks | *Lowercase*, emoji → token, karakter berulang, tanda baca, kamus gaul | Mengurangi variasi tak bermakna tanpa membuang sinyal sentimen | Fungsi `clean()` berbasis regex, `emoji.demojize`, dan kamus |
| *Feature engineering* | Fitur baru `n_excl` (+ `contentLength` bawaan) | Tanda seru hilang saat pembersihan teks, padahal menandai emosi | Dihitung dari teks asli |
| Splitting | 70/15/15 *stratified* | Evaluasi adil, tanpa kebocoran | `train_test_split(stratify=..., random_state=42)` dua tahap |
| Vektorisasi | TF-IDF (SVM, XGBoost); tokenisasi + *padding* (Bi-LSTM) | Model memerlukan masukan numerik | `fit` pada train, `transform` pada val/test |
| *Balancing* | *Class weight* | Kelas netral hanya 16,4% | Bobot dihitung dari train, dipakai di fungsi loss/pelatihan |
 
---
 
## 6. MODELING **[M + O]**
 
> Setiap model (6.1, 6.2, 6.3) dijelaskan dalam dua fase: **Model Design [M]** (sub-bagian .1–.3) dan **Optimization [O]** (sub-bagian .4–.6).
 
### 6.1 Model 1 — Baseline Model
 
#### 6.1.1 Deskripsi Model **[M]**
 
**Nama Model:** Linear Support Vector Machine (`LinearSVC`) dengan ekstraksi fitur TF-IDF  
**Teori Singkat:**  
Linear SVM adalah algoritma klasifikasi linear yang mencari *hyperplane* pemisah antar kelas dengan margin maksimum (*maximum-margin classifier*). Untuk klasifikasi multikelas (3 kelas: negatif, netral, positif), `LinearSVC` menggunakan strategi *One-vs-Rest* (OvR), yaitu melatih tiga pemisah linear biner (masing-masing memisahkan satu kelas terhadap dua kelas lainnya) lalu memilih kelas dengan skor fungsi keputusan tertinggi.  
**Alasan Pemilihan:**  
1. Representasi TF-IDF (`ngram_range=(1,2)`, `max_features=20000`) menghasilkan matriks *sparse* berdimensi tinggi; Linear SVM sangat cepat dan efektif pada ruang fitur seperti ini tanpa memerlukan kernel non-linear yang mahal.
2. Sekitar 28,4% ulasan mentah hanya terdiri dari 1–2 kata dengan sinyal sentimen eksplisit (mis. "bagus", "mantap", "tolol", "error") yang mudah dipisahkan secara linear.
3. Mendukung `class_weight='balanced'` secara native untuk menangani ketidakseimbangan kelas sedang (rasio 2,63 : 1, kelas minoritas `netral` 16,36%).
 
#### 6.1.2 Hypothesis Space & Inductive Bias **[M]**
 
- **Model family / arsitektur:** Model linear (*maximum-margin linear classifier*).
- **Hypothesis space:** Himpunan fungsi keputusan linear $f_k(\mathbf{x}) = \mathbf{w}_k^\top \mathbf{x} + b_k$ untuk $k \in \{\text{negatif}, \text{netral}, \text{positif}\}$ pada ruang TF-IDF berdimensi $d = 20.000$, dengan prediksi $\hat{y} = \arg\max_k f_k(\mathbf{x})$ dan batas keputusan berupa bidang datar (*hyperplane*).
- **Inductive bias / asumsi:** Sentimen diasumsikan dapat dipisahkan secara linear dari kombinasi bobot unigram/bigram tanpa interaksi non-linear antar fitur; *hyperplane* bermargin maksimum ($\Vert{}\mathbf{w}_k\Vert{}_2$ terkecil) diasumsikan memiliki generalisasi terbaik; urutan global kata diabaikan di luar bigram.
- **Implikasi terhadap dataset Anda:** Cocok untuk memisahkan ulasan positif dan negatif yang memiliki kata kunci tegas, tetapi terbatas pada kalimat panjang berkontras ("bagus tapi sering error") yang dominan di kelas netral, sarkasme, serta *label noise* dari rating bintang.

#### 6.1.3 Implementasi (Ringkas) **[M]**
 
```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

tfidf = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=20000,
    min_df=2,
    sublinear_tf=True
)
X_train_tfidf = tfidf.fit_transform(train_df['clean'])
X_val_tfidf = tfidf.transform(val_df['clean'])

model_baseline = LinearSVC(
    C=1.0,
    class_weight='balanced',
    max_iter=2000,
    random_state=42,
    dual='auto'
)
model_baseline.fit(X_train_tfidf, y_train)
y_pred_val_baseline = model_baseline.predict(X_val_tfidf)
``` 

#### 6.1.4 Optimization: Objective, Hyperparameter & Regularisasi **[O]**
 
**Objective/loss yang dioptimalkan:** Squared Hinge Loss berbobot kelas + regularisasi L2

**Parameter yang digunakan:**
 
```
- C (regularization): 1.0
- penalty: 'l2'
- loss: 'squared_hinge'
- class_weight: 'balanced' (negatif: 0.7736, netral: 2.0379, positif: 0.8219)
- max_iter: 2000
- random_state: 42
```

**Skor validasi sebelum vs sesudah tuning (`val.csv`):**

| Model | Train Acc | Val Acc | Train–Val Gap | Val Macro Prec | Val Macro Rec | Val Macro F1 | Val Weighted F1 |
|-------|-----------|---------|---------------|----------------|---------------|--------------|-----------------|
| Linear SVM (Initial) | 0.9490 | 0.6530 | 29.60 poin | 0.5704 | 0.5706 | 0.5703 | 0.6495 |
| **Linear SVM (Tuned)** | **0.8505** | **0.6763** | **17.42 poin** | **0.5849** | **0.5829** | **0.5815** | **0.6658** |

#### 6.1.5 Hasil Awal **[O → P]**
 
**Hasil evaluasi awal pada validation set (3.398 sampel; test set tidak dipakai):**
```
- Training Time: 0.20s | Inference Time (val): 0.0015s
- Train Accuracy: 0.9490 | Train Macro F1: 0.9435
- Val Accuracy: 0.6530
- Val Macro Precision: 0.5704
- Val Macro Recall: 0.5706
- Val Macro F1-Score: 0.5703
- Val Weighted F1-Score: 0.6495
```

| Kelas   | Precision | Recall | F1-Score | Support |
| ------- | --------- | ------ | -------- | ------- |
| negatif | 0.7131    | 0.7268 | 0.7199   | 1.464   |
| netral  | 0.2718    | 0.2464 | 0.2585   | 556     |
| positif | 0.7261    | 0.7388 | 0.7324   | 1.378   |

Model membedakan kelas positif (F1 0.7324) dan negatif (F1 0.7199) dengan cukup baik, tetapi lemah pada kelas netral (F1 0.2585). Terdapat gap besar sebesar 29,60 poin persentase antara skor training (0.9490) dan validasi (0.6530), yang mengindikasikan overfitting pada ruang fitur 20.000 dimensi dengan regularisasi default C=1.0.

**Hasil Tuning Baseline (`notebooks/04_tuning_baseline_ml.ipynb`, Minggu 4):**  
Dilakukan `GridSearchCV` 5-Fold Stratified CV pada `train.csv` (60 kandidat × 5 fold = 300 fit; `40.55s`) dengan parameter terbaik `tfidf__max_features=15000`, `tfidf__min_df=3`, `clf__C=0.2`, dan `clf__loss='squared_hinge'` (**Best 5-Fold CV Macro F1: 0.5824**). Pada `val.csv` (`test.csv` tidak dipakai), **Val Accuracy naik ke 0.6763** (+2,33 poin), **Val Macro F1 ke 0.5815** (+1,12 poin), dan **Val Weighted F1 ke 0.6658**, sementara **Train Accuracy turun ke 0.8505** karena regularisasi lebih kuat. *Gap* train–val turun dari 29,60 poin menjadi 17,42 poin. Model tersimpan di `models/baseline_linear_svm_tuned.joblib`.
 
### 6.2 Model 2 — ML / Advanced Model
 
#### 6.2.1 Deskripsi Model **[M]**
 
**Nama Model:** Extreme Gradient Boosting (`XGBClassifier`) dengan gabungan fitur TF-IDF + fitur numerik (`contentLength`, `n_excl`) 
**Teori Singkat:**  
XGBoost adalah algoritma ensemble berbasis Gradient Boosted Decision Trees (GBDT) yang membangun pohon keputusan (CART) secara sekuensial. Setiap pohon baru dilatih untuk memperbaiki kesalahan residu (gradien dan hessian orde kedua dari multi-class log-loss) dari gabungan pohon sebelumnya, disertai penalti regularisasi L1 dan L2 pada bobot daun.
 
**Alasan Pemilihan:**  
Berdasarkan EDA (Bab 4.4), panjang ulasan (`contentLength`) berbeda tajam antar sentimen (median negatif 11 kata vs positif 4 kata), dan tanda seru (`n_excl`) menandai penekanan emosi. XGBoost dapat menggabungkan matriks sparse TF-IDF dengan fitur numerik tersebut tanpa scaling sekaligus menangkap interaksi non-linear antar fitur.
 
**Keunggulan:**
 
- Mampu memodelkan interaksi fitur non-linear secara otomatis dan menggabungkan fitur teks + numerik tanpa normalisasi skala.
- Memiliki kontrol overfitting bawaan (`max_depth`, `subsample`, `colsample_bytree`, regularisasi L1/L2) serta metode `tree_method='hist'` yang cepat.
- Mendukung `sample_weight` untuk menangani ketidakseimbangan kelas netral.

**Kelemahan:**
 
- Pada matriks TF-IDF berdimensi sangat tinggi dan sparse (20.000 kolom), pemecahan pohon per satu fitur kata cenderung kurang efisien dibanding model linear bila parameter belum dituning.
- Waktu training lebih lama dan lebih sensitif terhadap hyperparameter dibanding Linear SVM.

#### 6.2.2 Hypothesis Space & Inductive Bias **[M]**
 
- **Model family / arsitektur:** Additive ensemble pohon keputusan (Gradient Boosted Decision Trees).
- **Hypothesis space:** Himpunan fungsi non-linear piecewise-constant hasil penjumlahan $M$ pohon regresi per kelas: $\hat{y}_{i,k} = \text{softmax}\left(\sum_{m=1}^{M} \eta f_{m,k}(\mathbf{x}_i)\right)$, dengan $f_{m,k} \in \mathcal{F}_{\text{CART}}$ berkedalaman maksimal `max_depth`.
- **Inductive bias / asumsi:** Batas keputusan dibentuk dari partisi ambang batas (axis-aligned splits) secara berjenjang pada nilai fitur TF-IDF dan numerik; kesalahan kompleks dapat didekati secara aditif oleh kumpulan weak learners dangkal.
- **Perbandingan dengan baseline:** Linear SVM hanya menjumlahkan bobot kata secara independen (batas keputusan datar), sedangkan XGBoost dapat mempelajari aturan interaksi kondisional (mis. kombinasi kata positif + `contentLength` panjang + kata "tapi" yang mengarah ke netral/negatif).

#### 6.2.3 Implementasi (Ringkas) **[M]**
 
```python
from scipy.sparse import hstack, csr_matrix
from xgboost import XGBClassifier

X_train_num = csr_matrix(train_df[['contentLength', 'n_excl']].values.astype('float32'))
X_val_num = csr_matrix(val_df[['contentLength', 'n_excl']].values.astype('float32'))

X_train_xgb = hstack([X_train_tfidf, X_train_num]).tocsr()
X_val_xgb = hstack([X_val_tfidf, X_val_num]).tocsr()

model_advanced = XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    objective='multi:softprob',
    num_class=3,
    eval_metric='mlogloss',
    tree_method='hist',
    random_state=42,
    n_jobs=-1
)
model_advanced.fit(X_train_xgb, y_train, sample_weight=sample_weight_train)
y_pred_val_advanced = model_advanced.predict(X_val_xgb)
```
 
---

**Perbandingan Awal pada Validation Set (Minggu 3):**

| Model | Train Acc | Train Macro F1 | Val Acc | Val Macro Prec | Val Macro Rec | Val Macro F1 | Val Weighted F1 | Training Time | Inference Time (Val) |
|-------|-----------|----------------|---------|----------------|---------------|--------------|-----------------|---------------|----------------------|
| Baseline — Linear SVM (C=1.0) | 0.9490 | 0.9435 | 0.6530 | 0.5704 | 0.5706 | 0.5703 | 0.6495 | 0.20s | 0.0015s |
| Advanced — XGBoost (Initial) | 0.7253 | 0.6991 | 0.5989 | 0.5594 | 0.5572 | 0.5529 | 0.6132 | 15.63s | 0.0265s |

*Waktu pelatihan dan inferensi bergantung pada perangkat dan dapat berbeda antar-run.*

**F1-Score per kelas pada validation set:**

| Kelas | Linear SVM (F1) | XGBoost Initial (F1) | Recall SVM | Recall XGBoost |
|-------|-----------------|----------------------|------------|----------------|
| negatif | 0.7199 | 0.6576 | 0.7268 | 0.6250 |
| netral  | 0.2585 | 0.3148 | 0.2464 | 0.3921 |
| positif | 0.7324 | 0.6865 | 0.7388 | 0.6546 |

**Catatan perbandingan awal:**
Pada konfigurasi awal sebelum tuning, **Linear SVM** masih unggul secara keseluruhan (Val Accuracy +5,41 poin, Val Macro F1 +1,73 poin, Val Weighted F1 +3,63 poin) dengan waktu pelatihan ±77x lebih cepat (0,20 detik vs 15,63 detik). Namun **XGBoost lebih baik pada kelas netral** (F1 0.3148 vs 0.2585; recall 0.3921 vs 0.2464) karena memakai `sample_weight` dan fitur numerik tambahan, sedangkan pada kelas negatif dan positif ia masih tertinggal dari Linear SVM. Hasil ini selaras dengan kelemahan XGBoost pada Bab 6.2.1: pada matriks TF-IDF *sparse* berdimensi 20.000, pohon dengan `n_estimators=100` dan `max_depth=6` belum cukup menangkap seluruh fitur kata penting. *Gap* train–val XGBoost lebih kecil (12,64 poin vs 29,60 poin pada Linear SVM), sehingga performanya masih berpotensi ditingkatkan melalui *hyperparameter tuning* (`n_estimators`, `max_depth`, `colsample_bytree`, `subsample`, dan `learning_rate`) pada Minggu 4 (Bab 6.2.4). Perlu dicatat bahwa baseline hanya memakai fitur TF-IDF, sedangkan XGBoost memakai TF-IDF ditambah `contentLength` dan `n_excl`, sehingga perbedaan performa mencerminkan gabungan pengaruh model dan fitur.

#### 6.2.4 Optimization: Hyperparameter Tuning **[O]**

**Parameter awal vs hasil tuning (`XGBClassifier` + `sample_weight`):**

```text
Initial (Minggu 3):
- n_estimators: 100
- max_depth: 6
- learning_rate: 0.1
- subsample: 1.0 | colsample_bytree: 1.0
- reg_alpha: 0.0 | reg_lambda: 1.0 | min_child_weight: 1 | gamma: 0.0

Tuned (Minggu 4 — best_params + early stopping):
- n_estimators: 1500 (early_stopping_rounds=30 → berhenti optimal di iterasi 696, n_estimators_best=697)
- max_depth: 6
- learning_rate: 0.05
- subsample: 0.7
- colsample_bytree: 0.2
- min_child_weight: 5
- reg_alpha: 1.0
- reg_lambda: 5.0
- gamma: 0.0
```

**Hyperparameter Tuning (`notebooks/04_tuning_advanced_ml.ipynb`):**

- **Metode:** `RandomizedSearchCV` (`n_iter=15`, `scoring='f1_macro'`, `random_state=42`, `device='cuda'`) diikuti *refit* model terbaik dengan `early_stopping_rounds=30`.
- **Search space:**
  - `n_estimators`: `[200, 350, 500]`
  - `max_depth`: `[4, 6, 8, 10]`
  - `learning_rate`: `[0.05, 0.08, 0.1, 0.15]`
  - `subsample`: `[0.7, 0.8, 0.9, 1.0]`
  - `colsample_bytree`: `[0.2, 0.3, 0.5, 0.7]`
  - `min_child_weight`: `[1, 3, 5]`
  - `reg_alpha`: `[0.0, 0.1, 0.5, 1.0]`
  - `reg_lambda`: `[1.0, 2.0, 5.0]`
  - `gamma`: `[0.0, 0.1, 0.3]`
- **Skema validasi:** `StratifiedKFold(n_splits=3, shuffle=True, random_state=42)` pada `train.csv` (15.859 sampel; total 45 *fit* dalam `318.89s`), lalu evaluasi dan *early stopping* pada `val.csv` (3.398 sampel). **`test.csv` tidak dipakai sama sekali.**
- **Best parameters:** `subsample=0.7`, `reg_lambda=5.0`, `reg_alpha=1.0`, `min_child_weight=5`, `max_depth=6`, `learning_rate=0.05`, `gamma=0.0`, `colsample_bytree=0.2`, `n_estimators_best=697` (**Best 3-Fold CV Macro F1: 0.5587**).
- **Skor validasi sebelum vs sesudah tuning (`val.csv`):**

| Model | Train Acc | Val Acc | Train–Val Gap | Val Macro Prec | Val Macro Rec | Val Macro F1 | Val Weighted F1 |
|-------|-----------|---------|---------------|----------------|---------------|--------------|-----------------|
| XGBoost (Initial) | 0.7253 | 0.5989 | 12.64 poin | 0.5594 | 0.5572 | 0.5529 | 0.6132 |
| XGBoost (Tuned) | **0.7455** | **0.6248** | **12.07 poin** | **0.5729** | **0.5711** | **0.5691** | **0.6359** |

#### 6.2.5 Kontrol Overfitting **[O]**

Untuk mencegah *overfitting* pada matriks fitur berdimensi tinggi (`20.002` fitur = 20.000 TF-IDF + 2 fitur numerik), tuning XGBoost menerapkan beberapa mekanisme regularisasi sekaligus:
- **Regularisasi bobot daun L1 & L2 (`reg_alpha=1.0`, `reg_lambda=5.0`):** menekan bobot fitur kata yang jarang muncul dan memperhalus nilai prediksi daun.
- **Subsampling fitur dan baris (`colsample_bytree=0.2`, `subsample=0.7`):** tiap pohon hanya melihat 20% fitur dan 70% sampel pelatihan sehingga pohon tidak bergantung pada segelintir token TF-IDF dominan.
- **Pembatasan kompleksitas & bobot anak minimum (`max_depth=6`, `min_child_weight=5`, `learning_rate=0.05`):** membatasi kedalaman interaksi dan mencegah pemecahan daun pada sampel kecil, sementara *learning rate* kecil membuat pembaruan gradien lebih stabil.
- **Early Stopping (`early_stopping_rounds=30` pada `eval_metric='mlogloss'`):** memantau *weighted multi-class log-loss* pada `val.csv` hingga maksimal 1.500 pohon dan berhenti optimal pada iterasi ke-696 (`best_val_mlogloss = 0.8904`, `n_estimators_best = 697`), seperti terlihat pada `reports/figures/xgb_tuning_learning_curve.png`. Hasilnya, *gap* akurasi train–val tetap terkendali di **12,07 poin** (lebih rendah dari 12,64 poin pada initial dan jauh di bawah Linear SVM baseline 29,60 poin).

> **Catatan:** *validation set* dipakai untuk *early stopping*, sehingga skor validasi XGBoost sedikit lebih optimistis dibanding model yang hanya diseleksi dengan CV (mis. Linear SVM). Penilaian akhir yang adil dilakukan pada test set (Bab 7).

#### 6.2.6 Hasil Model **[O → P]**

**Hasil evaluasi `XGBoost (Tuned)` pada validation set (`val.csv`, 3.398 sampel; evaluasi akhir pada `test.csv` dijelaskan di Bab 7):**

```text
- Training Time (refit final + early stopping): 7.73s | Inference Time (val): 0.1026s
- Train Accuracy: 0.7455 | Train Macro F1: 0.7184
- Val Accuracy: 0.6248 (+2,59 poin vs Initial)
- Val Macro Precision: 0.5729
- Val Macro Recall: 0.5711
- Val Macro F1-Score: 0.5691 (+1,62 poin vs Initial)
- Val Weighted F1-Score: 0.6359 (+2,27 poin vs Initial)
```

| Kelas   | Precision | Recall | F1-Score | Support |
| ------- | --------- | ------ | -------- | ------- |
| negatif | 0.7149    | 0.6544 | 0.6833   | 1.464   |
| netral  | 0.2657    | 0.3579 | 0.3050   | 556     |
| positif | 0.7380    | 0.7010 | 0.7190   | 1.378   |

Model hasil tuning tersimpan di `models/advanced_xgboost_tuned.joblib`, metrik di `models/val_metrics_advanced_tuned.json`, serta visualisasi kurva belajar dan *confusion matrix + top 15 gain feature importance* di `reports/figures/xgb_tuning_learning_curve.png` dan `reports/figures/xgb_tuned_confusion_importance.png`.
 
---
 
### 6.3 Model 3 — Deep Learning Model (WAJIB)

#### 6.3.1 Deskripsi Model **[M]**

**Nama Model:** `SentimentBiLSTM` — 2-Layer Bidirectional LSTM dengan Masked Mean + Max Pooling (`notebooks/04_deep_learning_design.ipynb`)

** (Centang) Jenis Deep Learning: **

- [ ] Multilayer Perceptron (MLP) - untuk tabular
- [ ] Convolutional Neural Network (CNN) - untuk image
- [x] Recurrent Neural Network (LSTM/GRU) - untuk sequential/text
- [ ] Transfer Learning - untuk image
- [ ] Transformer-based - untuk NLP
- [ ] Autoencoder - untuk unsupervised
- [ ] Neural Collaborative Filtering - untuk recommender

**Alasan Pemilihan:**  
Dataset terdiri dari teks ulasan pendek berurutan (`MAX_LEN=64` token) dengan banyak pola negasi dan kontras sentimen (*"tidak bagus"*, *"belum bisa"*, *"sering error tapi membantu"*). Model berbasis TF-IDF memperlakukan kata secara terpisah (*bag-of-words/n-grams*), sedangkan Bidirectional LSTM membaca urutan kata dari kiri-ke-kanan dan kanan-ke-kiri sehingga mampu menangkap ketergantungan konteks dan makna frasa secara sekuensial.

#### 6.3.2 Arsitektur Model, Hypothesis Space & Inductive Bias **[M]**

**Inductive bias arsitektur:** Sequential dependency & bidirectional temporal context — representasi tiap token dipengaruhi konteks sebelum dan sesudahnya dengan *parameter sharing* sepanjang urutan waktu, lalu diringkas secara invarian terhadap posisi melalui *masked mean + max pooling*.  
**Hypothesis space:** Himpunan fungsi klasifikasi sekuensial non-linear yang dibangun dari `Embedding(7557, 128)` → 2-layer Bi-LSTM (`hidden_dim=64` per arah → output `128`) → concat `masked_mean_pool + masked_max_pool` (`256`) → `Linear(256, 64)` + `ReLU` + `Dropout(0.4)` → `Linear(64, 3)`, dengan kapasitas total **1.182.595 parameter** (**1.182.595 trainable**).

**Deskripsi Layer:**

1. **Input Token IDs:** shape `(batch_size, 64)` (`int64`, `padding_idx=0`)
2. **Embedding (`nn.Embedding`):** `vocab_size=7.557`, `embed_dim=128`, `padding_idx=0` → output `(None, 64, 128)`, **967.296 params**
3. **Embedding Dropout (`nn.Dropout`):** `p=0.3` → output `(None, 64, 128)`, **0 params**
4. **Bi-LSTM (`nn.LSTM`):** `num_layers=2`, `hidden_size=64`, `bidirectional=True`, `dropout=0.3` → output `(None, 64, 128)`, **198.656 params**
5. **Masked Mean + Max Pooling:** menggabungkan rata-rata dan nilai maksimum ter-masking (`x != <PAD>`) → output `(None, 256)`, **0 params**
6. **Dense Hidden (`nn.Linear` + `ReLU` + `Dropout`):** `64` unit, `ReLU`, `Dropout(0.4)` → output `(None, 64)`, **16.448 params**
7. **Output Layer (`nn.Linear`):** `3` unit (*negatif*, *netral*, *positif*) → output `(None, 3)`, **195 params**

- **Total parameters:** `1.182.595`
- **Trainable parameters:** `1.182.595`

#### 6.3.3 Input & Preprocessing Khusus **[M]**

**Input shape:** `(batch_size, 64)` (`int64`, panjang urutan tetap `MAX_LEN=64`)  
**Preprocessing khusus untuk DL:**

- **Tokenisasi & Vocabulary (`train-only`):** teks kolom `clean` dipecah berdasarkan spasi menjadi token, dipetakan menggunakan `models/vocab_bilstm.json` yang dibangun hanya dari `train.csv` dengan `MIN_FREQ=2` (`vocab_size = 7.557`, mencakup `<PAD>=0` dan `<OOV>=1`).
- **Padding & Truncation:** setiap urutan token dipotong maksimal `64` token dan dipadding di kanan dengan `<PAD>=0` (`X_train_seq: (15.859, 64)`, `X_val_seq: (3.398, 64)`).
- **Normalisasi & Augmentasi:** tidak diperlukan normalisasi fitur numerik maupun augmentasi teks pada desain awal (*sanity check*) karena input berupa indeks diskret ke layer `Embedding`.
- **Penanganan Ketidakseimbangan Kelas:** `CrossEntropyLoss` diberi bobot kelas `[0.7736, 2.0379, 0.8219]` (`negatif`, `netral`, `positif`) sesuai `models/prep_config.json`.

#### 6.3.4 Optimization: Konfigurasi Training **[O]**

**Training Configuration Final (`notebooks/05_deep_learning_optimization.ipynb`):**

```text
- Optimizer: AdamW (weight_decay=1e-4)
- Learning rate awal: 1e-3 (dengan ReduceLROnPlateau: factor=0.5, patience=2)
- Loss function: CrossEntropyLoss (dengan class_weight [0.7736, 2.0379, 0.8219])
- Metrics: Accuracy, Macro F1-Score, Weighted F1-Score
- Batch size: 64
- Epochs: maksimal 100 dengan early stopping (min_epochs=10, patience=10); berhenti di epoch 25, best checkpoint epoch 15
- Validation set: val.csv terpisah (3.398 sampel; test.csv tidak dipakai)
- Callbacks: ModelCheckpoint (berdasarkan Val Macro F1 terbaik), ReduceLROnPlateau, EarlyStopping (min_epochs=10, patience=10)
- Regularisasi: Dropout (0.3 embedding/LSTM, 0.4 head) + weight_decay=1e-4 + clip_grad_norm_(max_norm=1.0)
```

**Eksperimen Optimasi (3 konfigurasi dibandingkan pada `val.csv`, masing-masing 12 epoch):**

| Eksperimen | Learning Rate | Batch Size | Regularisasi | Best Epoch | Val Loss | Val Acc | Val Macro F1 | Val Weighted F1 | Train Time |
| ---------- | ------------- | ---------- | ------------ | ---------- | -------- | ------- | ------------ | --------------- | ---------- |
| **Exp-1 (Terpilih)** | **1e-3** | **64** | **Drop 0.3/0.4, WD 1e-4** | 11 | 1.0244 | 0.6445 | **0.5912** | 0.6587 | 24.33s |
| Exp-2 | 5e-4 | 32 | Drop 0.4/0.5, WD 5e-4 | 10 | 0.9225 | **0.6551** | 0.5901 | **0.6630** | 23.66s |
| Exp-3 | 8e-4 | 128 | Drop 0.35/0.45, WD 3e-4, LS 0.05 | 7 | **0.9138** | 0.6421 | 0.5890 | 0.6572 | **9.12s** |

**Skor validasi sebelum vs sesudah tuning (`val.csv`):**

| Model | Train Acc | Val Acc | Train–Val Gap | Val Macro Prec | Val Macro Rec | Val Macro F1 | Val Weighted F1 |
|-------|-----------|---------|---------------|----------------|---------------|--------------|-----------------|
| Bi-LSTM (Initial, 5 epoch) | 0.7429 | **0.6548** | **8.81 poin** | 0.5858 | 0.5825 | 0.5829 | 0.6575 |
| **Bi-LSTM (Tuned, 25 epoch)** | 0.8495 | 0.6486 | 20.09 poin | **0.5957** | **0.5930** | **0.5912** | **0.6608** |

> **Catatan:** angka *Initial* berasal dari sanity check 5 epoch (Adam, tanpa scheduler/early stopping), sedangkan *Tuned* adalah model final `Exp-1` yang dilatih maksimal 100 epoch dan berhenti di epoch 25. Perbandingan ini mencakup perubahan durasi training dan callback, bukan hanya hyperparameter.

**Alasan Pemilihan Konfigurasi Final (`Exp-1`):**  
Sesuai fokus masalah pada dataset *imbalanced* (Bab 3.2 & Bab 7.1), metrik utama pemodelan adalah **Val Macro F1**. `Exp-1` (`lr=1e-3`, `batch_size=64`, `dropout=0.3/0.4`, `weight_decay=1e-4`) mencapai **Val Macro F1 tertinggi (`0.5912`)** dibanding `Exp-2` (`0.5901`) dan `Exp-3` (`0.5890`), sehingga dipilih untuk pelatihan model final dengan maksimal 100 epoch dan early stopping. (`Exp-2` tetap dicatat sebagai kandidat alternatif yang unggul pada `Val Accuracy` `0.6551` dan `Val Loss` lebih rendah `0.9225`).

#### 6.3.5 Implementasi (Ringkas) **[M + O]**

**Framework:** PyTorch (`2.14.1+cu130`, `device='cuda'`) — notebook [`notebooks/05_deep_learning_optimization.ipynb`](notebooks/05_deep_learning_optimization.ipynb)

```python
class SentimentBiLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=64, num_layers=2,
                 num_classes=3, dropout=0.3, head_dropout=0.4, pad_idx=0):
        super().__init__()
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.embed_drop = nn.Dropout(dropout)
        self.bilstm = nn.LSTM(
            embed_dim, hidden_dim, num_layers=num_layers,
            batch_first=True, bidirectional=True, dropout=dropout
        )
        self.fc1 = nn.Linear(hidden_dim * 4, 64)
        self.relu = nn.ReLU()
        self.head_drop = nn.Dropout(head_dropout)
        self.fc_out = nn.Linear(64, num_classes)
```

Pelatihan final dijalankan dengan batas maksimal 100 epoch dan early stopping (`min_epochs=10`, `patience=10`). Pada run terakhir, training berhenti di epoch 25 dan checkpoint terbaik tetap epoch 15. Konfigurasi optimizer: `AdamW(lr=1e-3, weight_decay=1e-4)`, `ReduceLROnPlateau(mode='min', factor=0.5, patience=2)`, `CrossEntropyLoss(weight=class_weights)`, `clip_grad_norm_(max_norm=1.0)`, dan `ModelCheckpoint` berdasarkan `Val Macro F1`. Model final tersimpan di `models/dl_bilstm_final.pt` dan metriknya di `models/val_metrics_dl_final.json`.

#### 6.3.6 Training Process & Diagnosis Optimasi **[O]**

**Training Time:** `26.25s` untuk 25 epoch (early stop dari maksimal 100 epoch; `val_inf_time = 0.0680s`)  
**Computational Resource:** GPU `NVIDIA GeForce RTX 5060` (`cuda`, PyTorch `2.14.1+cu130`), Local (Windows)

**Training History Visualization:**  
Plot **Training & Validation Loss** serta **Accuracy & Macro F1 per Epoch** tersimpan di [`reports/figures/dl_bilstm_final_training_curves.png`](reports/figures/dl_bilstm_final_training_curves.png) dan *confusion matrix* validasi di [`reports/figures/dl_bilstm_final_confusion.png`](reports/figures/dl_bilstm_final_confusion.png).

| Epoch | LR | Train Loss | Val Loss | Train Acc | Val Acc | Val Macro F1 |
|-------|---------|------------|----------|-----------|---------|--------------|
| 1 | 1.0e-3 | 0.9931 | 0.9351 | 0.5180 | 0.6268 | 0.5504 |
| 4 | 1.0e-3 | 0.8139 | **0.8629** | 0.6606 | 0.6363 | 0.5778 |
| 7 | 1.0e-3 | 0.7138 | 0.9566 | 0.7056 | **0.6642** | 0.5872 |
| 8 | 5.0e-4 | 0.6636 | 0.9553 | 0.7337 | 0.6142 | 0.5766 |
| 10 | 5.0e-4 | 0.6150 | 1.0072 | 0.7536 | 0.6416 | 0.5908 |
| 11 | 2.5e-4 | 0.5839 | 1.0244 | 0.7639 | 0.6445 | **0.5912** |
| 15 | 1.25e-4 | 0.5471 | 1.1008 | 0.7835 | 0.6486 | **0.5912** |
| 20 | 3.125e-5 | 0.5258 | 1.1466 | 0.7932 | 0.6469 | 0.5854 |
| 25 | 1.5625e-5 | **0.5136** | 1.1439 | **0.7954** | 0.6442 | 0.5857 |

*Evaluasi model final (`best_epoch=15`, training berhenti di epoch 25 karena early stopping) pada `val.csv` (3.398 sampel):* **Val Accuracy 0.6486**, **Val Macro Precision 0.5957**, **Val Macro Recall 0.5930**, **Val Macro F1 0.5912** (+0,83 poin vs initial `0.5829`), **Val Weighted F1 0.6608** (`negatif` F1 `0.7207`, `netral` F1 `0.3168`, `positif` F1 `0.7359`; `train_accuracy` pasca-early-stop `0.8495`).

**Diagnosis Training:**

- **Apakah model mengalami overfitting?** Ya, terdapat *overfitting* ringan–sedang setelah epoch 4: `train_loss` terus turun hingga `0.5136` (`train_acc` epoch 25 `0.7954`), sedangkan `val_loss` mencapai minimum di epoch 4 (`0.8629`) lalu naik menjadi `1.1439` pada epoch 25. Checkpoint terbaik tetap epoch 15 (`val_loss` `1.1008`, Val Macro F1 `0.5912`). Early stopping dengan `patience=10` menghentikan training di epoch 25, tetapi tidak menghapus overfitting yang sudah terjadi sebelum epoch tersebut.
- **Apakah model sudah converge?** Ya, sejak epoch 11–25 perubahan `train_loss` melandai (`0.5839 → 0.5136`) dan `val_macro_f1` stabil di rentang `0.5854–0.5912`.
- **Apakah perlu lebih banyak epoch?** Tidak. Batas maksimal 100 epoch tidak tercapai karena early stopping berhenti di epoch 25. Menambah epoch hanya menaikkan `val_loss` tanpa peningkatan `val_macro_f1` yang berarti.
- **Apakah learning rate sesuai?** Ya, `ReduceLROnPlateau` menurunkan LR bertahap (`1.0e-3 → 5.0e-4 → 2.5e-4 → 1.25e-4 → 3.125e-5 → 1.5625e-5`). LR kecil di akhir membantu menstabilkan pembaruan bobot, dan **Val Macro F1 tertinggi (`0.5912`)** tetap dicapai pada checkpoint epoch 15.

#### 6.3.7 Model Summary

*(Tersimpan lengkap di `models/bilstm_final_model_summary.txt`)*

```text
Model: "SentimentBiLSTM"
============================================================================
Layer (type)                     Output Shape                       Param #
============================================================================
embedding (Embedding)            (None, 64, 128)                    967,296
embed_drop (Dropout)             (None, 64, 128)                          0
bilstm (LSTM)                    (None, 64, 128)                    198,656
masked_mean_max_pool             (None, 256)                              0
fc1 (Linear)                     (None, 64)                          16,448
relu (ReLU)                      (None, 64)                               0
head_drop (Dropout)              (None, 64)                               0
fc_out (Linear)                  (None, 3)                              195
============================================================================
Total params: 1,182,595
Trainable params: 1,182,595
Non-trainable params: 0
============================================================================
```
 
---
 
## 7. EVALUATION **[P]**

### 7.1 Metrik Evaluasi

**Metrik utama: Macro F1-Score.** Metrik ini dipilih karena kelas **netral**
hanya 16,33% dari test set (555 dari 3.399 ulasan), sedangkan negatif 43,10% dan
positif 40,57%. Accuracy saja akan didominasi kelas mayoritas dan menyembunyikan
kelemahan pada kelas netral. Macro F1 memberi bobot yang sama untuk ketiga kelas,
sehingga selaras dengan objective di Bab 3.2.

| Metrik | Fungsi dalam evaluasi |
| --- | --- |
| **Macro F1** | Metrik utama untuk keseimbangan antar kelas, terutama kelas minoritas netral |
| **Weighted F1** | Gambaran performa keseluruhan pada distribusi data nyata |
| **Accuracy** | Ukuran intuitif, tetapi tidak cukup untuk data tidak seimbang |
| **Precision & Recall per kelas** | Menunjukkan apakah kesalahan lebih banyak berupa false positive atau false negative |
| **Confusion Matrix** | Melihat pola kesalahan antar kelas, misalnya netral yang diprediksi negatif |

**Justifikasi:** Accuracy saja tidak cukup karena model dapat terlihat baik dengan
mengorbankan kelas netral. Macro F1 memaksa model dinilai adil pada ketiga kelas.
Weighted F1 dan accuracy tetap dilaporkan agar pembaca melihat performa pada
distribusi nyata. Precision, recall, dan confusion matrix dipakai untuk error
analysis di Bab 7.4.

### 7.2 Hasil Evaluasi Model (pada Test Set)

> Semua prediksi dievaluasi pada **test set** 3.399 ulasan yang tidak pernah
> dipakai saat training maupun tuning. Evaluasi dijalankan di
> `notebooks/06_evaluation_comparison.ipynb` dan hanya sekali pada tahap akhir.

#### 7.2.1 Model 1 (Baseline) — Linear SVM Tuned

```text
- Accuracy: 0.6799
- Macro Precision: 0.5964
- Macro Recall: 0.5924
- Macro F1: 0.5925
- Weighted Precision: 0.6662
- Weighted Recall: 0.6799
- Weighted F1: 0.6717
- Train final: 0.57 s | Optimasi GridSearchCV: 40.55 s | Inference: 0.048 s
```

| Kelas | Precision | Recall | F1-Score | Support |
| --- | ---: | ---: | ---: | ---: |
| negatif | 0.7106 | 0.7761 | 0.7419 | 1.465 |
| netral | 0.3203 | 0.2505 | 0.2811 | 555 |
| positif | 0.7582 | 0.7505 | 0.7544 | 1.379 |

**Confusion Matrix:**

![Confusion matrix Linear SVM](reports/figures/test_confusion_baseline.png)

Linear SVM kuat pada kelas negatif (F1 0.7419) dan positif (F1 0.7544), tetapi
lemah pada netral (F1 0.2811). Recall netral hanya 0.2505, artinya sekitar tiga
dari empat ulasan netral tidak terdeteksi. Model ini tetap menjadi pembanding
linear yang kuat dan paling cepat.

#### 7.2.2 Model 2 (Advanced/ML) — XGBoost Tuned

```text
- Accuracy: 0.6302
- Macro Precision: 0.5842
- Macro Recall: 0.5851
- Macro F1: 0.5805
- Weighted Precision: 0.6593
- Weighted Recall: 0.6302
- Weighted F1: 0.6420
- Train final: 7.73 s | Optimasi total: 326.62 s | Inference: 0.102 s
```

| Kelas | Precision | Recall | F1-Score | Support |
| --- | ---: | ---: | ---: | ---: |
| negatif | 0.7207 | 0.6464 | 0.6815 | 1.465 |
| netral | 0.2885 | 0.4054 | 0.3371 | 555 |
| positif | 0.7433 | 0.7034 | 0.7228 | 1.379 |

**Confusion Matrix:**

![Confusion matrix XGBoost](reports/figures/test_confusion_advanced.png)

**Feature Importance:**

![Feature importance XGBoost](reports/figures/xgb_feature_importance.png)

XGBoost menaikkan recall netral menjadi 0.4054 dan F1 netral menjadi 0.3371,
lebih baik dari SVM pada kelas minoritas. Namun precision netral rendah (0.2885),
sehingga model terlalu agresif memprediksi netral. Secara keseluruhan accuracy
dan Macro F1 justru turun. Fitur paling berpengaruh masih didominasi frasa
sentimen seperti "sangat membantu", "sangat buruk", "mantap", dan "jelek".

#### 7.2.3 Model 3 (Deep Learning) — Bi-LSTM Final

```text
- Accuracy: 0.6587
- Macro Precision: 0.6098
- Macro Recall: 0.6102
- Macro F1: 0.6062
- Weighted Precision: 0.6874
- Weighted Recall: 0.6587
- Weighted F1: 0.6706
- Train final: 26.25 s (25 epoch, early stop dari 100) | Optimasi total: 83.35 s | Inference: 0.781 s
```

| Kelas | Precision | Recall | F1-Score | Support |
| --- | ---: | ---: | ---: | ---: |
| negatif | 0.7469 | 0.7031 | 0.7243 | 1.465 |
| netral | 0.3042 | 0.4198 | 0.3528 | 555 |
| positif | 0.7783 | 0.7078 | 0.7414 | 1.379 |

**Confusion Matrix:**

![Confusion matrix Bi-LSTM](reports/figures/test_confusion_dl.png)

**Training History:** lihat Bab 6.3.6 dan
`reports/figures/dl_bilstm_final_training_curves.png`.

**Test Set Predictions (5 benar dan 5 salah):**

| Ulasan (setelah cleaning) | Aktual | Prediksi |
| --- | --- | --- |
| bagus sangat berguna untuk belajar | positif | positif |
| sangat membantu sekali semoga kedepannya bisa lebih jelas dan terperinci | positif | positif |
| tiba tiba log out sendiri dan tidak bisa login lagi helpp | negatif | negatif |
| aplikasi ini terlalu lama dalam memproses jawaban terlalu lama responnya | negatif | negatif |
| ai nya sudah bagus tapi sering terjadi error the server is busy | netral | netral |
| makin update makin tidak jelas | netral | negatif |
| fitur hapusnya jadi begitu si | positif | netral |
| tololnya bukan main | negatif | positif |
| karena harus premium | negatif | netral |
| mengapa berubahnya drastis banget si c ai ada apa kenapa sejauh ini | negatif | netral |

Bi-LSTM mencapai Macro F1 tertinggi (0.6062) dan F1 netral tertinggi (0.3528).
Model ini paling seimbang antar kelas, tetapi masih salah pada ulasan pendek,
sarkasme, dan keluhan implisit. Prediksi lengkap tersedia di
`reports/test_predictions.csv`.

### 7.3 Perbandingan Ketiga Model

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Train Final (s) | Inference (s) | Optimasi Total (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline — Linear SVM Tuned | **0.6799** | 0.5964 | 0.5924 | 0.5925 | **0.6717** | **0.57** | **0.048** | 40.55 |
| Advanced — XGBoost Tuned | 0.6302 | 0.5842 | 0.5851 | 0.5805 | 0.6420 | 7.73 | 0.102 | 326.62 |
| Deep Learning — Bi-LSTM Final | 0.6587 | **0.6098** | **0.6102** | **0.6062** | 0.6706 | 26.25 | 0.781 | 83.35 |

**Visualisasi Perbandingan:**

![Perbandingan model pada test set](reports/figures/test_model_comparison.png)

*Waktu training dan inferensi bergantung pada perangkat dan dapat berbeda
antar-run. Angka di atas berasal dari run notebook evaluasi final.*

### 7.4 Analisis Hasil

#### 1. Model Terbaik

Dengan **Macro F1 sebagai metrik utama**, **Bi-LSTM Final adalah model terbaik**
(Macro F1 0.6062). Keunggulannya berasal dari kelas netral: F1 netral 0.3528,
lebih tinggi 7,17 poin dari SVM (0.2811) dan 1,57 poin dari XGBoost (0.3371).

Jika prioritasnya accuracy atau kecepatan, **Linear SVM Tuned** lebih baik:
accuracy 0.6799 dan inferensi sekitar 16 kali lebih cepat dari Bi-LSTM
(0.048 s vs 0.781 s untuk 3.399 ulasan). Weighted F1 kedua model hampir sama
(0.6717 vs 0.6706). Jadi keputusan model terbaik bergantung pada tujuan:
keseimbangan antar kelas (Bi-LSTM) atau latensi dan kesederhanaan (SVM).

#### 2. Perbandingan dengan Baseline

- **Bi-LSTM vs SVM:** accuracy turun 2,12 poin, tetapi Macro F1 naik 1,37 poin
  dan F1 netral naik 7,17 poin. Bi-LSTM lebih seimbang, meskipun sedikit
  kehilangan performa pada kelas negatif (F1 0.7243 vs 0.7419) dan positif
  (F1 0.7414 vs 0.7544).
- **XGBoost vs SVM:** accuracy turun 4,97 poin dan Macro F1 turun 1,20 poin,
  tetapi recall netral naik dari 0.2505 menjadi 0.4054. XGBoost menukar performa
  keseluruhan dengan sensitivitas kelas minoritas.
- **Bi-LSTM vs XGBoost:** accuracy +2,85 poin, Macro F1 +2,57 poin, dan F1 netral
  +1,57 poin. XGBoost tidak cukup kuat pada matriks TF-IDF 20.000 dimensi.

#### 3. Trade-off

- **Linear SVM:** paling cepat dilatih (0.57 s fit final, 40.55 s termasuk
  GridSearchCV) dan paling cepat untuk inferensi (0.048 s). Kelemahannya adalah
  asumsi linear dan performa netral yang rendah.
- **XGBoost:** paling mahal untuk optimasi (326.62 s), tetapi tidak memberi
  peningkatan accuracy. Kelebihannya hanya pada recall netral.
- **Bi-LSTM:** waktu optimasi 83.35 s dan inferensi 0.781 s, jauh lebih berat
  dari SVM. Imbalannya adalah Macro F1 dan F1 netral tertinggi. Untuk aplikasi
  produksi bervolume besar, SVM lebih praktis; untuk analisis yang menekankan
  keseimbangan kelas, Bi-LSTM lebih tepat.

#### 4. Error Analysis

Kelas **netral** adalah sumber kesalahan utama. F1 netral hanya 0.2811 (SVM),
0.3371 (XGBoost), dan 0.3528 (Bi-LSTM), jauh di bawah kelas negatif dan positif
yang berada di kisaran 0.68–0.75.

Pola confusion matrix:

- Netral banyak diprediksi sebagai **negatif**. Ulasan netral sering berisi
  campuran pujian dan keluhan, sehingga kata keluhan mendominasi sinyal model.
- Negatif kadang diprediksi **netral** atau **positif**, terutama pada keluhan
  implisit seperti "karena harus premium" atau sarkasme.
- Positif jarang diprediksi negatif, tetapi cukup sering jatuh ke netral saat
  ulasan sangat pendek atau ambigu.

Penyebab yang teridentifikasi:

1. **Label noise:** label diturunkan dari rating bintang, bukan anotasi manual.
   Ulasan "tololnya bukan main" dapat berlabel negatif tetapi terprediksi positif
   karena pola kata yang mirip pujian.
2. **Ulasan campuran:** satu ulasan bisa memuat pujian dan keluhan sekaligus,
   sementara tugas memaksa satu label.
3. **Teks sangat pendek:** 28,4% ulasan mentah hanya 1–2 kata, sehingga konteks
   minim.
4. **Sarkasme, negasi, dan code-mixing** belum tertangani sempurna.
5. **Kelas netral ambigu** dan jumlahnya hanya 16,33% pada test set.

Contoh kesalahan Bi-LSTM:

| Ulasan (setelah cleaning) | Aktual | Prediksi |
| --- | --- | --- |
| makin update makin tidak jelas | netral | negatif |
| fitur hapusnya jadi begitu si | positif | netral |
| tololnya bukan main | negatif | positif |
| karena harus premium | negatif | netral |
| mengapa berubahnya drastis banget si c ai ada apa kenapa sejauh ini | negatif | netral |

#### 5. Overfitting/Underfitting dan Generalization Gap

| Model | Train Acc | Val Acc | Test Acc | Gap Train–Test |
| --- | ---: | ---: | ---: | ---: |
| Linear SVM | 0.8505 | 0.6763 | 0.6799 | 17,06 poin |
| XGBoost | 0.7455 | 0.6248 | 0.6302 | 11,53 poin |
| Bi-LSTM | 0.8495 | 0.6486 | 0.6587 | 19,08 poin |

**Diagram cek overfitting:**

![Cek overfitting train vs validation vs test](reports/figures/overfitting_check.png)

**Kurva epoch Bi-LSTM:** val loss mencapai minimum pada epoch 4 (0,8629), lalu
naik ke 1,1439 pada epoch 25, sementara train loss terus turun dari 0,9931 ke
0,5136. Training dibatasi maksimal 100 epoch dan early stopping memakai
`patience=10`; proses berhenti di epoch 25. Checkpoint dipilih berdasarkan Val
Macro F1, bukan val loss, sehingga model final memakai epoch 15 (Val Macro F1
0,5912, val loss 1,1008). Artinya, bobot yang disimpan sudah melewati titik
overfitting ringan–sedang, dan early stopping hanya membatasi jumlah epoch, bukan
menghapus overfitting. Early stopping murni berbasis val loss (tanpa
`min_epochs`) akan berhenti lebih awal, di sekitar epoch 4–7; skenario itu perlu
dilatih dan diuji ulang sebelum diklaim lebih baik, karena Val Macro F1 pada epoch
tersebut masih 0,5778–0,5872.

Skor validasi dan test sangat dekat (selisih 0,36–1,01 poin), sehingga tidak ada
indikasi distribusi test yang berbeda atau kebocoran data. Gap train–test yang
besar menunjukkan **overfitting**, terutama pada SVM dan Bi-LSTM. XGBoost memiliki
gap lebih kecil, tetapi performa absolutnya juga paling rendah (underfitting
relatif terhadap kapasitas data). Diagram yang sama tersedia interaktif pada
bagian **Cek overfitting** di demo Streamlit.

#### 6. Kesesuaian Inductive Bias

- **Linear SVM** mengasumsikan sentimen dapat dipisahkan linear dari unigram dan
  bigram. Asumsi ini cukup kuat untuk negatif dan positif, tetapi gagal pada
  kalimat berkontras dan sarkasme. F1 netral 0.2811 adalah buktinya.
- **XGBoost** mengasumsikan interaksi non-linear antar fitur dapat ditangkap oleh
  pohon. Recall netral naik (0.4054), tetapi precision netral rendah (0.2885),
  sehingga model terlalu agresif memprediksi netral.
- **Bi-LSTM** mengasumsikan urutan dan konteks dua arah penting. Model ini
  menghasilkan Macro F1 dan F1 netral tertinggi, mendukung asumsi bahwa konteks
  sekuensial membantu. Namun label noise dan ulasan pendek tetap membatasi
  performa.

### 7.5 Umpan Balik Lifecycle (Iterasi L → M → O)

| Temuan dari Evaluasi [P] | Tahap yang Diperbaiki | Tindakan | Dampak pada Metrik |
| --- | --- | --- | --- |
| Kelas netral minoritas dan sulit diprediksi | [L] data | Deduplikasi teks, hapus label konflik, `class_weight` hanya pada train | Data 29.198 → 22.656 baris; netral tetap dipelajari, tetapi F1 netral masih 0.28–0.35 |
| Gap train–val baseline 29,60 poin | [O] optimasi | GridSearchCV: `C=0.2`, `max_features=15.000`, `min_df=3` | Val accuracy 0.6530 → 0.6763; gap turun menjadi 17,42 poin |
| XGBoost tuning tidak mengalahkan SVM | [M] desain | XGBoost dipertahankan sebagai pembanding, bukan model final | Recall netral naik, tetapi Macro F1 dan accuracy lebih rendah |
| Val loss Bi-LSTM naik setelah epoch 4 | [O] optimasi | `ReduceLROnPlateau`, early stopping (maks. 100 epoch, patience 10), checkpoint Macro F1, dropout + weight decay | Training berhenti di epoch 25; best epoch 15; Val Macro F1 0.5829 → 0.5912; test Macro F1 0.6062 |
| Netral masih sering diprediksi negatif | [L]/[M] iterasi berikutnya | Tambah fitur negasi/kontras atau coba IndoBERT/transformer | Belum diimplementasikan; dicatat sebagai future work |

Iterasi yang sudah dilakukan (data cleaning, tuning SVM, optimasi Bi-LSTM)
mengubah model dan dievaluasi ulang secara transparan pada validation set,
kemudian diuji sekali pada test set.

## 8. CONCLUSION

### 8.1 Kesimpulan Utama

**Model Terbaik:** Bi-LSTM Final berdasarkan **Macro F1** (0.6062), metrik utama
yang dipilih pada Bab 7.1. Model dilatih dengan batas maksimal 100 epoch dan
early stopping; training berhenti di epoch 25, dengan checkpoint terbaik epoch 15.

**Alasan:** Bi-LSTM memberi performa paling seimbang antar kelas. F1 netral
mencapai 0.3528, lebih tinggi dari SVM (0.2811) dan XGBoost (0.3371). Model ini
juga memiliki Macro Precision dan Macro Recall tertinggi. Namun, Linear SVM Tuned
tetap unggul pada accuracy (0.6799 vs 0.6587), Weighted F1 (0.6717 vs 0.6706),
dan kecepatan inferensi (sekitar 16 kali lebih cepat). Jadi Bi-LSTM adalah model
terbaik untuk keseimbangan kelas, sedangkan SVM adalah pilihan paling praktis
untuk produksi berlatensi rendah.

**Pencapaian Goals:**

| Goal di Bab 3.3 | Target | Hasil Terbaik | Status |
| --- | ---: | ---: | --- |
| Accuracy | > 0.80 | 0.6799 (Linear SVM) | Belum tercapai |
| Macro F1 | ≥ 0.80 | 0.6062 (Bi-LSTM) | Belum tercapai |
| Weighted F1 | ≥ 0.80 | 0.6717 (Linear SVM) | Belum tercapai |
| Perbandingan tiga model | Ada | SVM, XGBoost, Bi-LSTM | Tercapai |
| Error analysis + confusion matrix | Ada | Tabel dan gambar per model | Tercapai |
| Reproducibility | Ada | Seed 42, requirements, notebook output | Tercapai |
| Kontribusi SDG 9 | Terjelaskan | Pemetaan kelemahan AI dari ulasan | Tercapai, tidak langsung |

Target 80% belum tercapai. Selisih terbesar berasal dari kelas netral dan label
noise dari rating bintang. Hasil ini tetap memberi pemetaan kelemahan aplikasi AI
yang dapat dipakai sebagai masukan pengembangan, sesuai kontribusi tidak langsung
terhadap Target 9.5.

### 8.2 Key Insights

**Insight dari Data:**

- Kelas netral hanya 16,33% pada test set dan paling ambigu. Banyak ulasan netral
  berisi campuran pujian dan keluhan, sehingga sulit dipisahkan dari negatif.
- Panjang ulasan berbeda antar sentimen: ulasan negatif cenderung lebih panjang
  karena pengguna menjelaskan masalah, sedangkan ulasan positif sering sangat
  pendek ("bagus", "mantap").
- Label yang diturunkan dari rating bintang menghasilkan noise. Teks "tololnya
  bukan main" yang berlabel negatif dapat terprediksi positif karena pola kata
  yang mirip pujian.

**Insight dari Modeling:**

- Konteks sekuensial membantu: Bi-LSTM mengungguli SVM dan XGBoost pada Macro F1
  dan F1 netral. Ini bukti bahwa urutan kata dan negasi penting.
- Optimasi hyperparameter tidak cukup menembus target 80% jika label noise dan
  ambiguitas kelas masih tinggi. Perbaikan berikutnya perlu menyentuh kualitas
  label, bukan hanya model.
- Skor validasi dan test sangat dekat, sehingga tidak ada kebocoran data. Gap
  train–test yang besar menunjukkan overfitting, bukan distribusi test yang
  berbeda.

### 8.3 Ringkasan per Tahap Lifecycle

| Tahap | Keputusan Kunci | Pelajaran |
| --- | --- | --- |
| **L** — Learning Problem | Klasifikasi 3 kelas dari ulasan Google Play Store; deduplikasi dan stratified split 70/15/15 | Kualitas label dan deduplikasi menentukan batas atas performa |
| **M** — Model Design | Linear SVM (baseline), XGBoost (advanced), Bi-LSTM (deep learning) | Setiap model punya inductive bias berbeda; konteks sekuensial membantu kelas netral |
| **O** — Optimization | GridSearchCV untuk SVM, RandomizedSearchCV untuk XGBoost, AdamW + ReduceLROnPlateau + early stopping untuk Bi-LSTM | Regularisasi dan pemilihan checkpoint lebih penting daripada menambah epoch |
| **P** — Predict & Evaluate | Evaluasi sekali pada test set, Macro F1 sebagai metrik utama, error analysis dan iterasi lifecycle | Accuracy saja menyesatkan; confusion matrix mengungkap bottleneck kelas netral |

### 8.4 Kontribusi Proyek

**Manfaat praktis:** Model dan dashboard Streamlit dapat dipakai untuk memetakan
keluhan pengguna aplikasi AI chatbot secara otomatis. Pengembang dapat melihat
proporsi sentimen, memprioritaskan perbaikan fitur, dan memantau dampak update
aplikasi. Linear SVM dapat dipakai untuk inferensi cepat, sedangkan Bi-LSTM untuk
analisis yang menekankan keseimbangan kelas.

**Kontribusi terhadap SDGs:** Proyek ini mendukung **SDG 9 Target 9.5** secara
tidak langsung. Hasil klasifikasi dan error analysis memberi bukti empiris tentang
kelemahan aplikasi AI di mata pengguna Indonesia, khususnya pada pemahaman bahasa
gaul, sarkasme, dan kestabilan aplikasi. Kontribusinya terbatas pada 8 aplikasi,
periode data 2023–2026, dan label turunan rating; proyek ini tidak mengklaim
hubungan kausal atau mewakili seluruh pengguna AI di Indonesia.

**Pembelajaran yang didapat:** Praktik menyusun pipeline data tanpa leakage,
membandingkan model dengan metrik yang adil, menangani kelas minoritas,
mendiagnosis overfitting, dan mengemas model menjadi demo Streamlit. Pelajaran
terbesar: peningkatan model saja tidak cukup jika label dan definisi kelas masih
ambigu.

## 9. FUTURE WORK (Opsional)

Saran pengembangan untuk proyek selanjutnya. Tanda centang menunjukkan saran yang
dipilih, bukan semuanya sudah dikerjakan.

**Data:**

- [x] Mengumpulkan lebih banyak data, terutama ulasan netral
- [ ] Menambah variasi data dari platform lain (App Store, media sosial)
- [x] Feature engineering lebih lanjut: indikator negasi, kontras, dan sarkasme
- [x] Anotasi manual subset untuk mengukur dan mengurangi label noise

**Model:**

- [x] Mencoba arsitektur DL yang lebih kompleks
- [x] Hyperparameter tuning lebih ekstensif
- [x] Ensemble methods (SVM + Bi-LSTM)
- [x] Transfer learning dengan IndoBERT atau model bahasa Indonesia

**Deployment:**

- [x] Membuat web application (Streamlit) — sudah tersedia di `app.py`
- [ ] Membuat API (Flask/FastAPI)
- [ ] Containerization dengan Docker
- [x] Deploy ke cloud (Streamlit Community Cloud)

**Optimization:**

- [x] Improving inference speed dengan Linear SVM sebagai fallback
- [ ] Model compression (pruning, quantization)
- [ ] Reducing model size

## 10. REPRODUCIBILITY (WAJIB)

### 10.1 GitHub Repository

**Link Repository:** https://github.com/Adzer2605/chatbot-sentiment-classification

**Repository berisi:**

- ✅ Notebook Jupyter dengan output: `01` sampai `06`
- ✅ Script Python modular di `src/`
- ✅ `requirements.txt` dan `runtime.txt`
- ✅ `README.md` informatif
- ✅ Struktur folder yang terorganisir
- ✅ `.gitignore` untuk dataset besar dan artefak training
- ✅ Demo Streamlit di `app.py`
- ✅ Model final untuk demo: `models/dl_bilstm_final.pt`,
  `models/baseline_linear_svm_tuned.joblib`, `models/advanced_xgboost_tuned.joblib`,
  dan `models/tfidf_vectorizer.joblib`

**Struktur folder:**

```text
project/
├── app.py                         # demo Streamlit
├── assets/
│   └── example_reviews.json       # contoh satu kalimat per kelas
├── data/
│   ├── indonesian_ai_chatbots_reviews.csv   # tidak di-commit
│   └── processed/                           # train/val/test, tidak di-commit
├── docs/
│   └── 09_LAMPIRAN_B.md
├── models/
│   ├── dl_bilstm_final.pt
│   ├── baseline_linear_svm_tuned.joblib
│   ├── advanced_xgboost_tuned.joblib
│   ├── tfidf_vectorizer.joblib
│   ├── vocab_bilstm.json
│   ├── prep_config.json
│   ├── bilstm_final_model_summary.txt
│   ├── val_metrics_dl_final.json
│   └── test_metrics_*.json
├── notebooks/
│   ├── 01_learning_problem_eda.ipynb
│   ├── 02_data_preparation.ipynb
│   ├── 03_model_design_baseline_ml.ipynb
│   ├── 03_model_design_advanced_ml.ipynb
│   ├── 04_tuning_baseline_ml.ipynb
│   ├── 04_tuning_advanced_ml.ipynb
│   ├── 04_deep_learning_design.ipynb
│   ├── 05_deep_learning_optimization.ipynb
│   └── 06_evaluation_comparison.ipynb
├── reports/
│   ├── figures/
│   └── test_predictions.csv
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── sentiment_pipeline.py
│   ├── dl_model.py
│   ├── evaluation.py
│   └── evaluate_test.py
├── .streamlit/config.toml
├── requirements.txt
├── runtime.txt
└── README.md
```

### 10.2 Environment & Dependencies

**Python Version:** 3.12.9

**Hardware training DL:** NVIDIA GeForce RTX 5060, CUDA, PyTorch 2.14.1+cu130,
Windows.

**Main Libraries & Versions:**

```text
numpy==2.4.2
pandas==3.0.2
scikit-learn==1.9.1
scipy==1.18.1
matplotlib==3.10.8
emoji==2.16.0
jupyter==1.1.1
xgboost==3.4.1
joblib==1.5.3
torch==2.14.1
streamlit==1.56.0
```

### 10.3 Reproducibility Checklist

- [x] Random seed ditetapkan (`42`) di semua library dan split
- [x] Notebook dapat dijalankan ulang dari awal sampai akhir
- [x] Training Bi-LSTM memakai batas maksimal 100 epoch + early stopping; hasil run tercatat di `models/val_metrics_dl_final.json`
- [x] Test set tidak dipakai saat training/tuning; hanya dipakai di notebook 06
- [x] Versi library tercatat di `requirements.txt`
- [x] TF-IDF, tokenizer, dan class weight di-fit hanya pada data training
- [x] Model final dan metrik test tersimpan
- [x] Demo Streamlit dapat dijalankan dari model yang tersimpan

### 10.4 Cara Menjalankan

```powershell
# 1. Clone repository
git clone https://github.com/Adzer2605/chatbot-sentiment-classification.git
cd chatbot-sentiment-classification

# 2. Buat environment dan install dependency
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 3. Unduh dataset dari Kaggle, letakkan di:
#    data/indonesian_ai_chatbots_reviews.csv

# 4. Jalankan notebook berurutan
#    01 -> 02 -> 03 -> 04 -> 05 -> 06
#    Notebook 02 membuat data/processed/train.csv, val.csv, dan test.csv

# 5. Jalankan demo Streamlit
python -m streamlit run app.py
```

Catatan: dataset mentah dan `data/processed/*.csv` tidak di-commit untuk menjaga
ukuran repo. Notebook `02_data_preparation.ipynb` akan membuat ulang split dari
dataset mentah dengan `random_state=42`.

### 10.5 Demo Streamlit

Demo menerima ulasan berbahasa Indonesia dan menampilkan sentimen negatif,
netral, atau positif beserta skor keyakinan. Prediksi memakai **satu model
terbaik** yang dipilih otomatis dari **Val Macro F1 tertinggi**; pengguna tidak
memilih model secara manual. Berdasarkan hasil evaluasi, model tersebut adalah
**Bi-LSTM Final** (Macro F1 test 0.6062).

Tombol **Contoh positif / negatif / netral** mengambil satu kalimat acak dari
dataset sesuai kelasnya. Tabel dan grafik perbandingan model ditampilkan di
bawah hasil analisis sebagai evaluasi, bukan untuk mengganti model prediksi.
Bagian **Cek overfitting** menampilkan kurva loss dan akurasi Bi-LSTM per epoch
(maksimal 100 epoch, early stop di epoch 25) serta diagram gap
train–validation–test untuk ketiga model.

**Menjalankan lokal:**

```powershell
python -m streamlit run app.py
```

**Deploy ke Streamlit Community Cloud:**

1. Push repository ke GitHub.
2. Buka https://share.streamlit.io dan pilih **New app**.
3. Pilih repository, branch `main`, dan main file `app.py`.
4. Deploy. Streamlit akan membaca `requirements.txt` dan `runtime.txt`.
5. Setelah deploy, salin URL app ke bagian **Link demo online** di README.

**Link demo online:** https://sentimen-ulasan-ai.streamlit.app

Catatan deployment: model final harus ikut ter-commit. `.gitignore` sudah diberi
pengecualian untuk artefak demo (bobot Bi-LSTM, SVM, XGBoost, dan TF-IDF). Demo
selalu memuat Bi-LSTM sebagai model prediksi, sehingga `torch` wajib tersedia di
platform. Jika build gagal karena ukuran PyTorch/CUDA, pasang `torch` versi CPU
lewat index `https://download.pytorch.org/whl/cpu`.

## 11. TIMELINE PENGERJAAN (6 MINGGU)
 
Pengerjaan mengikuti urutan lifecycle L → M → O → P dengan satu iterasi perbaikan. Rincian tugas per minggu ada di file panduan terpisah: **Panduan_Tahapan_6_Minggu.md**.
 
| Minggu | Fokus Lifecycle            | Aktivitas                                                                                                                                               | Deliverable / Checkpoint                                                                     |
| ------ | -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| **1**  | **L** – Learning Problem   | Mahasiswa mengajukan ide sendiri selaras dengan satu SDG, pilih dataset, studi literatur, rumuskan problem statement, target, objective, data (Bab 1–3) | Formulir ide + proposal singkat 1–2 halaman; ide & dataset disetujui dosen. **Checkpoint 1** |
| **2**  | **L** – Data               | Data understanding, EDA (opsional), cleaning, transformasi, splitting (Bab 4–5)                                                                         | Notebook data preparation + repo GitHub dibuat                                               |
| **3**  | **M** – Model Design       | Rancang & latih Model 1 (baseline) dan Model 2 (advanced); jelaskan hypothesis space & inductive bias (Bab 6.1–6.2)                                     | Hasil baseline & advanced pada validation set. **Checkpoint 2**                              |
| **4**  | **M → O**                  | Tuning Model 2; desain arsitektur Model 3 (deep learning) dan training pertama (Bab 6.2.4, 6.3.1–6.3.5)                                                 | Model DL berjalan end-to-end (training awal)                                                 |
| **5**  | **O** – Optimization       | Optimasi Model 3: eksperimen learning rate/batch size/regularisasi, plot loss/metric, diagnosis konvergensi (Bab 6.3.4–6.3.7)                           | Model DL terlatih (maks. 100 epoch + early stopping) + tabel eksperimen. **Checkpoint 3**                           |
| **6**  | **P** – Predict & Evaluate | Evaluasi test set, perbandingan 3 model, error analysis, iterasi perbaikan, kesimpulan, video, finalisasi repo (Bab 7–10)                               | Laporan final + GitHub + video + presentasi                                                  |
 
**Catatan untuk dosen:**
 
- Enam minggu memberi ruang tambahan untuk tahap Optimization, tempat mahasiswa biasanya paling banyak mengalami kendala (training deep learning, tuning, overfitting).
- Tiga checkpoint (akhir minggu 1, 3, dan 5) membantu mendeteksi keterlambatan lebih awal.
---
 
## 12. RUBRIK PENILAIAN (USULAN)
 
| Komponen                                                                          | Tahap | Bobot    |
| --------------------------------------------------------------------------------- | ----- | -------- |
| Orisinalitas ide mahasiswa & keterkaitan dengan SDGs (Bab 2.2)                    | L     | 10%      |
| Problem formulation (target, objective, data), latar belakang & referensi         | L     | 10%      |
| Data understanding & data preparation (tanpa data leakage)                        | L     | 10%      |
| Model design: baseline & advanced + justifikasi hypothesis space/inductive bias   | M     | 15%      |
| Model deep learning: arsitektur, training ≥10 epoch, plot loss/metric             | M + O | 15%      |
| Optimization: tuning hyperparameter, regularisasi, perbandingan eksperimen        | O     | 10%      |
| Evaluasi: metrik relevan, perbandingan 3 model, error analysis, iterasi lifecycle | P     | 20%      |
| Reproducibility: GitHub, README, requirements, struktur folder                    | –     | 5%       |
| Video pembahasan & kualitas penulisan laporan                                     | –     | 5%       |
| **Total**                                                                         |       | **100%** |
 
> Bobot dapat disesuaikan dengan kebijakan mata kuliah.
 
---
 
## LAMPIRAN A. SDGs SEBAGAI SUMBER IDE
 
Referensi resmi: [Transforming our world: the 2030 Agenda for Sustainable Development](https://sdgs.un.org/2030agenda)
 
**Aturan ide:**
 
- Ide **harus berasal dari mahasiswa**, bukan dari daftar contoh di bawah. Contoh hanya inspirasi.
- Pilih **satu** SDG utama dan sebutkan target (nomor target) yang relevan.
- Masalah harus nyata, spesifik, dan dapat dirumuskan sebagai tugas ML (klasifikasi, regresi, forecasting, dll.).
- Dataset harus tersedia (publik atau dikumpulkan sendiri secara etis) dan cukup untuk melatih tiga model, termasuk deep learning.
- Disarankan setiap mahasiswa/kelompok memiliki ide yang berbeda; dosen memeriksa di Checkpoint 1.
| SDG | Nama (Indonesia)                                   | Contoh arah ide ML (inspirasi)                                                  |
| --- | -------------------------------------------------- | ------------------------------------------------------------------------------- |
| 1   | Tanpa Kemiskinan                                   | Prediksi tingkat kemiskinan wilayah dari data sosial-ekonomi (tabular)          |
| 2   | Tanpa Kelaparan                                    | Klasifikasi penyakit daun tanaman (image); prediksi hasil panen (tabular)       |
| 3   | Kehidupan Sehat dan Sejahtera                      | Deteksi penyakit dari data klinis atau citra medis; prediksi risiko diabetes    |
| 4   | Pendidikan Berkualitas                             | Prediksi risiko putus studi/performa siswa; analisis ulasan pembelajaran (teks) |
| 5   | Kesetaraan Gender                                  | Deteksi ujaran kebencian atau bias gender pada teks                             |
| 6   | Air Bersih dan Sanitasi Layak                      | Prediksi kelayakan/kualitas air minum (tabular)                                 |
| 7   | Energi Bersih dan Terjangkau                       | Forecasting konsumsi atau produksi energi (time series)                         |
| 8   | Pekerjaan Layak dan Pertumbuhan Ekonomi            | Klasifikasi lowongan kerja atau prediksi pengangguran                           |
| 9   | Industri, Inovasi, dan Infrastruktur               | Deteksi kerusakan jalan (image); predictive maintenance                         |
| 10  | Berkurangnya Kesenjangan                           | Pengenalan bahasa isyarat (image); analisis akses layanan publik                |
| 11  | Kota dan Permukiman yang Berkelanjutan             | Prediksi kualitas udara kota; prediksi kepadatan lalu lintas                    |
| 12  | Konsumsi dan Produksi yang Bertanggung Jawab       | Klasifikasi jenis sampah (image); prediksi limbah makanan                       |
| 13  | Penanganan Perubahan Iklim                         | Prediksi curah hujan/suhu; deteksi titik api atau kebakaran hutan               |
| 14  | Ekosistem Lautan                                   | Klasifikasi spesies ikan; deteksi sampah laut atau kesehatan terumbu karang     |
| 15  | Ekosistem Daratan                                  | Klasifikasi spesies flora/fauna; deteksi deforestasi dari citra                 |
| 16  | Perdamaian, Keadilan, dan Kelembagaan yang Tangguh | Deteksi hoaks/berita palsu (teks); deteksi fraud                                |
| 17  | Kemitraan untuk Mencapai Tujuan                    | Sistem rekomendasi kolaborasi/mitra; analisis data terbuka pemerintah           |
 
---
 
## LAMPIRAN B. FORMULIR PENGAJUAN IDE (DIKUMPULKAN PADA CHECKPOINT 1)
 
| Komponen | Isian Mahasiswa |
| --- | --- |
| Nama / NIM | Iqbal Abdullah (244311044) & Rindy Cantika Agustina Putri (244311057) |
| Judul ide | Klasifikasi Sentimen Pengguna terhadap Aplikasi AI Chatbot di Indonesia Menggunakan Pendekatan Deep Learning |
| SDG & target yang dipilih | **SDG 9** (*Industry, Innovation and Infrastructure*) — **Target 9.5**: Meningkatkan penelitian ilmiah dan kemampuan teknologi sektor industri (khususnya pengembangan infrastruktur NLP dan aplikasi AI). |
| Masalah nyata yang diangkat | Umpan balik pengguna Indonesia terhadap aplikasi AI Chatbot (ChatGPT, Google Gemini, DeepSeek, Claude, dan lainnya) tersebar dalam puluhan ribu ulasan tidak terstruktur di Google Play Store. Pengembang kesulitan memetakan keluhan spesifik seperti halusinasi jawaban, keterbatasan pemahaman bahasa gaul Indonesia, dan kendala teknis (lag/error). Pihak terdampak: pengguna akhir dan pengembang aplikasi AI. Kontribusi terhadap SDG bersifat tidak langsung. |
| Tugas ML (Target & jenis tugas) | *Supervised Learning* — Klasifikasi Teks Multikelas (*Multiclass Text Classification / NLP*). **Target ($Y$):** label sentimen ulasan (kolom `sentiment`) dengan tiga kelas: **positif**, **netral**, **negatif**, diprediksi dari teks ulasan (kolom `content`). |
| Objective & metrik utama | **Objective:** Meminimalkan *hinge loss* + regularisasi L2 (Linear SVM) serta *multi-class log-loss* / *categorical cross-entropy* (XGBoost dan Bi-LSTM). **Metrik Utama:** *F1-Score* (Weighted/Macro) dan *Accuracy*, dilengkapi *Precision*, *Recall*, dan *Confusion Matrix*. |
| Dataset (sumber, URL, ukuran, jenis data) | **Sumber:** Kaggle, *Indonesian AI Mobile Apps Sentiment Dataset (2026)* (khairan7). **URL:** https://www.kaggle.com/datasets/khairan7/indonesian-ai-mobile-apps-sentiment-dataset-2026. **Ukuran:** 29.198 baris × 15 kolom, ±6,6 MB, ulasan Juni 2023 – November 2026. Distribusi label: positif 13.921 (47,7%), negatif 10.707 (36,7%), netral 4.570 (15,7%). **Jenis Data:** Teks/NLP, CSV UTF-8 (`indonesian_ai_chatbots_reviews.csv`). |
| Rencana tiga model (baseline / advanced / deep learning) | 1. **Baseline:** *Linear Support Vector Machine (Linear SVM)* dengan fitur **TF-IDF**.<br>2. **Advanced:** **XGBoost** dengan fitur TF-IDF dan fitur numerik tambahan (`contentLength`, `n_excl`), di-*tuning* dengan *hyperparameter tuning*.<br>3. **Deep Learning:** **Bidirectional LSTM (Bi-LSTM)** dengan *Word Embedding*, dilatih maksimal 100 *epoch* dengan *early stopping* (optimizer AdamW, regularisasi *Dropout*). |
| Risiko & pertimbangan etika (bias, privasi) | **Privasi:** ulasan publik tetapi memuat `userName`; kolom identitas tidak digunakan dan analisis dilakukan agregat. **Bias representasi:** ulasan Play Store cenderung didominasi pengalaman ekstrem, sarkasme, dan bahasa gaul. **Kualitas label:** label diturunkan dari rating bintang, bukan anotasi manual, sehingga ada *noise* label. Ditemukan 5.666 teks duplikat (19,4%) yang ditangani melalui deduplikasi sebelum splitting. **Dampak salah prediksi:** keluhan negatif yang terprediksi positif dapat membuat bug kritis terabaikan; dimitigasi dengan F1-Score dan *confusion matrix*. |
| Referensi awal (minimal 2) | 1. Minaee, S., Kalchbrenner, N., Cambria, E., Nikzad, N., Chenaghlu, M., & Gao, J. (2021). Deep Learning–based Text Classification: A Comprehensive Review. *ACM Computing Surveys (CSUR)*, 54(3), 1–40.<br>2. Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794.<br>3. Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press. |

**Kriteria persetujuan dosen:**

- [x] Ide berasal dari mahasiswa dan tidak duplikat
- [x] Selaras jelas dengan satu SDG dan targetnya
- [x] Dapat dirumuskan sebagai masalah ML dengan target yang jelas
- [x] Dataset tersedia, legal/etis digunakan, dan cukup besar
- [x] Layak untuk tiga model termasuk deep learning dalam 6 minggu
