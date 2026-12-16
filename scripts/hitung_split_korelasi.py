"""Statistik PM2.5 asli (ug/m3) per split dan matriks korelasi antarfitur.

Jalankan dari folder proyek:  python scripts/hitung_split_korelasi.py
Statistik PM2.5 dihitung dari CSV mentah (data/raw), hanya jam yang terukur (bukan hasil imputasi).
Korelasi dihitung dari data/clean.parquet (data train, sudah diimputasi dan di-scaling; korelasi tidak berubah oleh scaling).
Split kronologis: train < 2016-01-01, val 2016-01-01 s.d. 2016-08-31, test >= 2016-09-01.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
BATAS_VAL = pd.Timestamp("2016-01-01")
BATAS_TEST = pd.Timestamp("2016-09-01")
FITUR = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM",
         "wd_sin", "wd_cos", "hour_sin", "hour_cos", "month_sin", "month_cos"]


def baca_mentah():
    files = sorted((ROOT / "data" / "raw").glob("PRSA_Data_*.csv"))
    d = pd.concat([pd.read_csv(f, usecols=["year", "month", "day", "hour", "PM2.5"]) for f in files], ignore_index=True)
    d["datetime"] = pd.to_datetime(d[["year", "month", "day", "hour"]])
    return d, len(files)


def potong(d):
    return {"train": d[d["datetime"] < BATAS_VAL],
            "val": d[(d["datetime"] >= BATAS_VAL) & (d["datetime"] < BATAS_TEST)],
            "test": d[d["datetime"] >= BATAS_TEST]}


def statistik(raw):
    stat = {}
    for nama, g in potong(raw).items():
        y = g["PM2.5"].dropna()
        stat[nama] = {"baris": int(len(g)), "jam_terukur": int(len(y)),
                      "mulai": str(g["datetime"].min()), "selesai": str(g["datetime"].max()),
                      "pm25_rata2": round(float(y.mean()), 2), "pm25_varians": round(float(y.var()), 1),
                      "pm25_simpangan_baku": round(float(y.std()), 2), "pm25_median": round(float(y.median()), 2),
                      "pm25_kosong_persen": round(float(g["PM2.5"].isna().mean() * 100), 2)}

    def rasio(a, b):
        return round(a / b, 2) if b else None
    stat["rasio_varians_test_per_val"] = rasio(stat["test"]["pm25_varians"], stat["val"]["pm25_varians"])
    stat["rasio_rata2_test_per_val"] = rasio(stat["test"]["pm25_rata2"], stat["val"]["pm25_rata2"])
    stat["sumber"] = "CSV mentah data/raw, hanya jam yang terukur, satuan ug/m3"
    return stat


def korelasi(clean):
    clean = clean.copy()
    clean["datetime"] = pd.to_datetime(clean["datetime"])
    tr = potong(clean)["train"]
    kol = [c for c in FITUR if c in tr.columns]
    kor = tr[kol].corr(method="pearson")
    return {"kolom": kol, "matriks": [[round(float(v), 3) for v in r] for r in kor.values],
            "periode": "data train (2013-03-01 s.d. 2015-12-31)",
            "catatan": "Dihitung dari data train yang sudah diimputasi dan di-scaling (korelasi tidak berubah oleh scaling). "
                       "12 kolom dummy stasiun tidak dimasukkan (total fitur model 29 = 17 kolom ini + 12 dummy)."}


if __name__ == "__main__":
    raw, n_file = baca_mentah()
    clean = pd.read_parquet(ROOT / "data" / "clean.parquet")
    stat = statistik(raw)
    kor = korelasi(clean)
    MODELS.mkdir(exist_ok=True)
    (MODELS / "pm25_split_stats.json").write_text(json.dumps(stat, indent=2), encoding="utf-8")
    (MODELS / "korelasi_fitur.json").write_text(json.dumps(kor, indent=2), encoding="utf-8")
    print("File mentah dibaca:", n_file, "| total baris:", len(raw))
    print("Cek silang jam terukur: mentah =", int(raw["PM2.5"].notna().sum()), "| pm25_obs di parquet =", int(clean["pm25_obs"].sum()))
    for k in ("train", "val", "test"):
        print(k, stat[k])
    print("rasio varians test/val:", stat["rasio_varians_test_per_val"], "| rasio rata2 test/val:", stat["rasio_rata2_test_per_val"])
    print("Tersimpan: models/pm25_split_stats.json dan models/korelasi_fitur.json")
