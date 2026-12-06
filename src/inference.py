"""Pipeline inferensi ujung ke ujung: 24 jam data mentah -> prediksi PM2.5 +6 jam -> keputusan fuzzy.

Modul ini sengaja tidak mengimpor TensorFlow di level modul, sehingga bagian non-NN
(validasi input, preprocessing, fuzzy) tetap bisa dipakai dan diuji tanpa TensorFlow.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config, fuzzy
from .features import columns_to_idx

WINDOW = config.WINDOW
RAW_COLS = ["PM2.5", "PRES", "DEWP", "RAIN", "WSPM"]  # masukan mentah yang dibutuhkan model final
VALID_RANGE = {"PM2.5": (0, 1000), "PRES": (900, 1100), "DEWP": (-50, 40),
               "RAIN": (0, 100), "WSPM": (0, 40)}
FINAL_MODEL = config.MODELS / "final_ga_pso_nn.keras"
SELECTED = config.MODELS / "ga_selected.json"


class InputError(ValueError):
    """Masukan pengguna tidak valid (jumlah jam, kolom hilang, nilai di luar rentang)."""


def load_artifacts():
    art = joblib.load(config.PREPROCESS_ART)
    cols = json.loads(Path(SELECTED).read_text())["columns"]
    return art, cols


def validate_window(df):
    """Pastikan tepat 24 baris, kolom lengkap, tidak ada NaN, nilai dalam rentang wajar."""
    missing = [c for c in RAW_COLS if c not in df.columns]
    if missing:
        raise InputError(f"Kolom hilang: {', '.join(missing)}")
    if len(df) != WINDOW:
        raise InputError(f"Dibutuhkan tepat {WINDOW} jam data, diterima {len(df)}")
    if df[RAW_COLS].isna().any().any():
        raise InputError("Ada nilai kosong pada data masukan")
    for c, (lo, hi) in VALID_RANGE.items():
        bad = df[(df[c] < lo) | (df[c] > hi)]
        if len(bad):
            raise InputError(f"Nilai {c} di luar rentang wajar [{lo}, {hi}]")
    return df


def build_input(df, art, cols):
    """DataFrame 24 jam mentah (+ kolom 'hour' atau 'datetime') -> tensor (1, 24, n_fitur)."""
    validate_window(df)
    d = df.reset_index(drop=True).copy()
    if "hour" not in d.columns:
        if "datetime" not in d.columns:
            raise InputError("Dibutuhkan kolom 'hour' atau 'datetime'")
        d["hour"] = pd.to_datetime(d["datetime"]).dt.hour
    d["hour_sin"] = np.sin(2 * np.pi * d["hour"] / 24)
    d["hour_cos"] = np.cos(2 * np.pi * d["hour"] / 24)
    for c in RAW_COLS:
        d[c] = (d[c] - art["mu"][c]) / art["sd"][c]
    return d[cols].to_numpy(dtype=np.float32)[None]


def inverse_pm25(z, art):
    return float(z * art["sd"]["PM2.5"] + art["mu"]["PM2.5"])


_MODEL = None


def load_model(path=FINAL_MODEL):
    global _MODEL
    if _MODEL is None:
        import keras  # impor lambat: hanya saat benar-benar dipakai
        _MODEL = keras.models.load_model(path, compile=False)
    return _MODEL


def predict_pm25(df, model=None):
    """Prediksi PM2.5 (ug/m3) enam jam setelah jam terakhir pada df."""
    art, cols = load_artifacts()
    x = build_input(df, art, cols)
    model = model or load_model()
    z = float(np.asarray(model.predict(x, verbose=0)).ravel()[0])
    return max(inverse_pm25(z, art), 0.0)


def decide(pm_pred, df):
    """Keputusan fuzzy dari prediksi dan jam terakhir pada df."""
    last = df.iloc[-1]
    return fuzzy.infer(pm_pred, pm_pred - float(last["PM2.5"]), float(last["WSPM"]))


def run_pipeline(df, model=None):
    """Ujung ke ujung. Mengembalikan dict prediksi + keputusan fuzzy + penjelasan."""
    pred = predict_pm25(df, model)
    res = decide(pred, df)
    return {"prediksi_pm25": pred, "pm25_terakhir": float(df.iloc[-1]["PM2.5"]),
            "fuzzy": res, "penjelasan": fuzzy.explain(res)}
