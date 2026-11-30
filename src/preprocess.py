"""Preprocessing tanpa leakage: imputasi, scaling, fitur, dan pembuatan window.

Aturan leakage:
- imputer (median) dan scaler (mean/std) hanya di-fit pada data TRAIN
- window dibuat per stasiun, tidak melintasi batas stasiun
- window masuk train/val/test berdasarkan waktu TARGET
- target PM2.5 yang aslinya kosong tidak dipakai (tetap boleh jadi bagian input)
"""
import glob

import joblib
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from . import config

NUM_COLS = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
DIR_COLS = ["wd_sin", "wd_cos"]
WIND_DIRS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
             "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]


def load_raw(raw_dir=config.DATA_RAW):
    """Gabungkan 12 file PRSA_Data_*.csv (file lain seperti data.csv diabaikan)."""
    files = sorted(glob.glob(str(raw_dir / "PRSA_Data_*.csv")))
    if len(files) != 12:
        raise FileNotFoundError(f"Harus 12 file PRSA_Data_*.csv, ditemukan {len(files)} di {raw_dir}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["datetime"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    return df


def clean_and_scale(df, train_end=config.TRAIN_END, ffill_limit=6):
    """Imputasi, fitur, scaling, one-hot stasiun. Mengembalikan (df_bersih, artefak)."""
    df = df.sort_values(["station", "datetime"]).reset_index(drop=True)
    df["pm25_obs"] = df["PM2.5"].notna()  # tandai target asli sebelum imputasi

    ang = {d: i * 22.5 for i, d in enumerate(WIND_DIRS)}
    rad = np.deg2rad(df["wd"].map(ang))
    df["wd_sin"], df["wd_cos"] = np.sin(rad), np.cos(rad)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    cols = NUM_COLS + DIR_COLS
    # imputasi 1: forward-fill per stasiun, maksimal ffill_limit jam (hanya masa lalu)
    df[cols] = df.groupby("station")[cols].transform(lambda s: s.ffill(limit=ffill_limit))
    # imputasi 2: sisa celah diisi median TRAIN
    is_train = df["datetime"] <= train_end
    med = df.loc[is_train, cols].median()
    df[cols] = df[cols].fillna(med)

    # scaling: fit hanya pada TRAIN
    mu = df.loc[is_train, NUM_COLS].mean()
    sd = df.loc[is_train, NUM_COLS].std()
    df[NUM_COLS] = (df[NUM_COLS] - mu) / sd

    stations = sorted(df["station"].unique())
    for s in stations:
        df[f"st_{s}"] = (df["station"] == s).astype("float32")

    feature_cols = (NUM_COLS + DIR_COLS + ["hour_sin", "hour_cos", "month_sin", "month_cos"]
                    + [f"st_{s}" for s in stations])
    art = {"mu": mu, "sd": sd, "median": med, "feature_cols": feature_cols,
           "stations": stations, "TRAIN_END": train_end}
    return df, art


def save_clean(df, art, clean_path=config.DATA_CLEAN, art_path=config.PREPROCESS_ART):
    df.to_parquet(clean_path)
    joblib.dump(art, art_path)


def load_clean(clean_path=config.DATA_CLEAN, art_path=config.PREPROCESS_ART):
    """Muat data bersih + artefak yang sudah disimpan."""
    return pd.read_parquet(clean_path), joblib.load(art_path)


def make_windows(df, feature_cols, train_end=config.TRAIN_END, val_end=config.VAL_END,
                 window=config.WINDOW, horizon=config.HORIZON):
    """Bentuk window per stasiun. Return dict {'train'|'val'|'test': (X, y)}.

    X: (n, window, n_fitur), y: PM2.5 ter-scale pada jam ke-(akhir window + horizon).
    """
    buckets = {"train": ([], []), "val": ([], []), "test": ([], [])}
    for _, d in df.groupby("station"):
        d = d.sort_values("datetime")
        A = d[feature_cols].to_numpy(dtype=np.float32)
        y = d["PM2.5"].to_numpy(dtype=np.float32)
        obs = d["pm25_obs"].to_numpy()
        t = d["datetime"].to_numpy()

        n = len(A)
        X = sliding_window_view(A, (window, A.shape[1]))[:, 0][: n - window - horizon + 1]
        off = window - 1 + horizon
        yt, ot, tt = y[off:], obs[off:], t[off:]

        split = np.where(tt <= np.datetime64(train_end), "train",
                         np.where(tt <= np.datetime64(val_end), "val", "test"))
        for k in buckets:
            m = (split == k) & ot
            buckets[k][0].append(X[m])
            buckets[k][1].append(yt[m])
    return {k: (np.concatenate(v[0]), np.concatenate(v[1])) for k, v in buckets.items()}
