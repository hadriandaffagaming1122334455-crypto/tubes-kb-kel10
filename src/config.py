"""Konfigurasi bersama (path dan konstanta desain). Ubah di sini, bukan di tiap file."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_CLEAN = ROOT / "data" / "clean.parquet"
MODELS = ROOT / "models"
PREPROCESS_ART = MODELS / "preprocess.joblib"

# Desain eksperimen (disepakati: horizon +6 jam, input 24 jam)
WINDOW = 24
HORIZON = 6
SEED = 42

# Split kronologis (dilakukan SEBELUM imputasi dan scaling)
TRAIN_END = "2015-12-31 23:00"
VAL_END = "2016-08-31 23:00"
