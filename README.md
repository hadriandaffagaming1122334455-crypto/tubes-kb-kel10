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

## Struktur folder
    data/raw/     CSV hasil ekstrak (tidak di-commit)
    notebooks/    EDA dan baseline
    src/          preprocessing, GA, PSO, fuzzy
    app/          Streamlit
    models/       model, scaler, hasil

## Menjalankan
    pip install -r requirements.txt
Python 3.13 (versi di Colab saat pengerjaan).

## Pembagian peran
A: data dan EDA, B: GA, C: PSO dan CNN-LSTM, D: fuzzy dan Streamlit (usulan, sesuaikan dengan kelompok).
