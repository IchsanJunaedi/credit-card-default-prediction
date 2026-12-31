# Credit Card Default Prediction

UTS Applied Artificial Intelligence, Soal 8. Project ini memprediksi nasabah kartu kredit yang berisiko gagal bayar bulan depan, supaya bank bisa menghubungi nasabah lebih awal atau meninjau ulang limitnya.

Notebook: [Credit_Card_Default_Prediction.ipynb](Credit_Card_Default_Prediction.ipynb) ([buka di Colab](https://colab.research.google.com/github/IchsanJunaedi/credit-card-default-prediction/blob/main/Credit_Card_Default_Prediction.ipynb))

## 1. Deskripsi Data Mentah (Awal)

Data bersumber dari [scikit-learn/credit-card-clients](https://huggingface.co/datasets/scikit-learn/credit-card-clients) di Hugging Face dan dibaca langsung dari link di notebook. Isinya nasabah di Taiwan tahun 2005, dengan nominal dalam NT$.

- Jumlah baris: 30.000 baris
- Jumlah kolom: 25 kolom
- Missing values: 0
- Data duplikat: 0 baris (35 baris kalau `ID` tidak dihitung)
- Target: `default.payment.next.month`, 22,1% gagal bayar
- Kode yang tidak ada di keterangan dataset:
  - EDUCATION 0, 5, 6: 345 baris
  - MARRIAGE 0: 54 baris

![Tingkat gagal bayar menurut status pembayaran](images/status_pembayaran.png)

## 2. Data Cleaning dan Feature Engineering

- Membuang `ID` karena hanya nomor urut.
- Mempertahankan 35 baris yang kembar tanpa `ID`. ID-nya berbeda, dan kebanyakan adalah kartu yang tidak dipakai sehingga isinya sama-sama nol.
- Menggabungkan `EDUCATION` 0, 5, 6 ke 4 (lainnya) dan `MARRIAGE` 0 ke 3 (lainnya).
- One-hot encoding untuk `SEX`, `EDUCATION`, dan `MARRIAGE`. Angkanya hanya kode, jadi 4 tidak berarti lebih besar dari 1.
- StandardScaler di dalam Pipeline untuk kolom angka. Tagihan negatif dibiarkan karena artinya nasabah kelebihan bayar.

## 3. Hasil Pembagian Data dan Training Model

Data dibagi dengan stratified split (80:20):

- Data latih: 24.000 baris
- Data uji: 6.000 baris

Metrik utama adalah **recall** kelas gagal bayar, karena nasabah yang terlewat lebih merugikan bank daripada salah menghubungi nasabah lancar.

Hasil 5-fold cross-validation di data latih:

| Model | Recall | Precision | F1 | Accuracy |
| :--- | ---: | ---: | ---: | ---: |
| Decision Tree (max_depth=5) | 0,572 | 0,497 | 0,531 | 0,777 |
| Random Forest | 0,559 | 0,529 | 0,544 | 0,792 |
| **XGBoost** | **0,626** | 0,476 | 0,540 | 0,765 |
| XGBoost tanpa bobot kelas | 0,368 | 0,681 | 0,478 | 0,822 |

Hasil XGBoost di data uji: recall 0,612, precision 0,475, F1 0,535, accuracy 0,764.

Accuracy ini sedikit di bawah tebakan "semua lancar" (0,779), tetapi tebakan itu tidak menemukan satu pun nasabah gagal bayar.

### Trade-off precision dan recall

Nasabah gagal bayar yang terlewat rata-rata membawa tagihan sekitar NT$ 53 ribu, sedangkan salah menghubungi nasabah biayanya kira-kira satu panggilan telepon. Batas peluang bisa digeser sesuai kapasitas tim. Angka di tabel ini dihitung lewat cross-validation di data latih, jadi sedikit berbeda dari hasil di data uji:

| Batas | Recall | Precision | Nasabah dihubungi |
| ---: | ---: | ---: | ---: |
| 0,4 | 0,744 | 0,380 | 43% |
| **0,5 (dipakai)** | 0,626 | 0,476 | 29% |
| 0,6 | 0,531 | 0,557 | 21% |

![Recall dan precision di berbagai batas](images/tradeoff.png)

## 4. Segmentasi K-Means

Fitur: `LIMIT_BAL`, rata-rata tagihan, dan rata-rata pembayaran enam bulan, di-scaling dengan StandardScaler. K=4 dipilih dengan elbow method karena setelah K=4 penurunan inertia melambat dari 23% menjadi sekitar 15%.

| Segmen | Jumlah | Limit | Tagihan | Pembayaran | % gagal bayar |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Limit kecil | 17.776 | 80.508 | 28.856 | 2.684 | 26,6% |
| Tagihan menumpuk | 3.389 | 265.570 | 180.850 | 8.784 | 20,2% |
| Limit besar jarang dipakai | 8.042 | 300.081 | 16.992 | 5.298 | 14,3% |
| Pembayar besar | 793 | 353.279 | 109.484 | 48.146 | 9,2% |

## 5. Kesimpulan

- XGBoost dengan bobot kelas menangkap 61% nasabah gagal bayar, dan 47% dari yang ditandai memang gagal bayar.
- Status pembayaran bulan terakhir adalah tanda paling jelas. Dari nasabah yang telat 2 bulan, 69% gagal bayar di bulan berikutnya.
- Model masih melewatkan 39% nasabah gagal bayar dan datanya dari tahun 2005, jadi perlu dilatih ulang dengan data bank sendiri dan dipakai sebagai alat bantu.

## 6. Contributors

- NIM: 241572010024
- NIM: 241572010008
- NIM: 241572010001
- NIM: 241572010005
