# Tubes Kecerdasan Buatan - Kelompok 10
Prakiraan PM2.5 multi-stasiun (Beijing) dengan CNN-LSTM, dioptimasi GA dan PSO, plus sistem fuzzy dan dashboard Streamlit.

## Dataset
Beijing Multi-Site Air Quality Data (UCI, id 501): 12 stasiun, per jam, 1 Mar 2013 - 28 Feb 2017.
Sumber: https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data
Dataset tidak disimpan di repo. Unduh ZIP dari UCI, ekstrak 12 file PRSA_Data_*.csv ke data/raw/.
(ZIP juga berisi data.csv dan test.csv berformat data saham. Keduanya bukan bagian dataset ini, abaikan.)

## Desain
- Target: PM2.5, horizon +6 jam, input window 24 jam.
- Satu model untuk 12 stasiun (stasiun sebagai fitur one-hot). 29 fitur.
- Split kronologis (dilakukan sebelum imputasi dan scaling):
  - Train: 2013-03-01 sampai 2015-12-31
  - Validation: 2016-01-01 sampai 2016-08-31
  - Test: 2016-09-01 sampai 2017-02-28
- Imputasi per stasiun: forward-fill maksimal 6 jam, sisanya median data train.
- Scaler dan median hanya di-fit pada data train. Target PM2.5 yang aslinya kosong tidak dipakai untuk training dan evaluasi.
- Arah angin diubah menjadi sin/cos, waktu (jam, bulan) menjadi sin/cos.

## Hasil baseline (horizon +6 jam, dilatih di CPU, seed 42)
Persistence val : MAE 26.72, RMSE 48.84, R2 0.422
Persistence test: MAE 38.33, RMSE 66.01, R2 0.554
CNN-LSTM val    : MAE 25.38, RMSE 42.34, R2 0.566
CNN-LSTM test   : MAE 36.97, RMSE 62.59, R2 0.599
Parameter 32.865, epoch terbaik 3, waktu training 594 detik (CPU).

## Hasil akhir (rata-rata ± std, 3 seed, pelatihan ulang penuh)
| Model | Fitur | Parameter NN | RMSE test | R2 test |
|---|---|---|---|---|
| Baseline NN | 29 | 32.865 | 59.65 ± 1.90 | 0.64 |
| GA+NN | 7 | 30.753 | 58.94 ± 1.45 | 0.64 |
| PSO+NN | 29 | 16.005 | 59.18 ± 2.30 | 0.64 |
| GA+PSO+NN | 7 | 18.959 | 58.32 ± 0.23 | 0.65 |

Keempat model setara secara statistik. Manfaat GA dan PSO ada pada model yang lebih kecil (hingga 51% parameter lebih sedikit).
Model yang dipakai dashboard: GA+PSO+NN (`models/final_ga_pso_nn.keras`).

## Sistem fuzzy
Mamdani (AND = min, agregasi = max, centroid), implementasi numpy di `src/fuzzy.py`.
Masukan: PM2.5 prediksi +6 jam (5 himpunan), tren 6 jam (3 himpunan), angin (2 himpunan).
Keluaran: skor 0-100 menjadi Aman / Waspada / Siaga / Bahaya. 30 aturan lengkap.
Fuzzy dinilai dari konsistensi aturan dan skenario, bukan akurasi: `python -m pytest tests -q`.

## Struktur folder
    data/raw/       CSV hasil ekstrak (tidak di-commit)
    notebooks/      01 EDA/data, 02 GA, 03 PSO, 04 perbandingan
    src/            preprocessing, GA, PSO, model, fuzzy, inference
    app/app.py      dashboard Streamlit (8 halaman)
    app_data/       contoh jendela 24 jam untuk halaman Prediction
    models/         model, scaler, hasil JSON
    scripts/        make_dashboard_data.py
    tests/          uji fuzzy dan pipeline (tanpa TensorFlow)

## Menjalankan
    pip install -r requirements.txt
    streamlit run app/app.py
Python 3.12. Dashboard hanya membaca berkas kecil di repo, tidak butuh dataset mentah.

Untuk membuat ulang berkas dashboard (butuh data/clean.parquet dari notebook 01):

    python scripts/make_dashboard_data.py

## Deploy
Streamlit Community Cloud: repo ini, branch main, main file `app/app.py`, Python 3.12.

## Pembagian peran
Isi sesuai kontribusi kelompok (data/EDA, GA, PSO dan CNN-LSTM, fuzzy dan Streamlit).
