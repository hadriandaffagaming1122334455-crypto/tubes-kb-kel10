"""Buat berkas kecil untuk dashboard dari data bersih (jalankan SEKALI di Colab/laptop yang punya data).

Hasil (boleh di-commit, ukurannya kecil):
  models/eda_stats.json        statistik ringkas dataset untuk halaman Overview / Dataset Explorer
  app_data/sample_windows.csv  contoh jendela 24 jam dari periode TEST + nilai aktual +6 jam

Pemakaian:  python scripts/make_dashboard_data.py
Prasyarat:  data/clean.parquet dan models/preprocess.joblib sudah dibuat oleh notebook 01.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402
from src.preprocess import load_clean  # noqa: E402

OUT_STATS = config.MODELS / "eda_stats.json"
OUT_SAMPLE = config.ROOT / "app_data" / "sample_windows.csv"
RAW = ["PM2.5", "PRES", "DEWP", "RAIN", "WSPM"]


def unscale(df, art):
    d = df.copy()
    for c in art["mu"].index:
        d[c] = d[c] * art["sd"][c] + art["mu"][c]
    return d


def main():
    df, art = load_clean()
    d = unscale(df, art)
    H, W = config.HORIZON, config.WINDOW

    stats = {
        "n_baris": int(len(d)), "n_stasiun": int(d["station"].nunique()),
        "stasiun": sorted(d["station"].unique()),
        "periode": [str(d["datetime"].min()), str(d["datetime"].max())],
        "split": {"train_end": config.TRAIN_END, "val_end": config.VAL_END,
                  "n_train": int((d["datetime"] <= config.TRAIN_END).sum()),
                  "n_val": int(((d["datetime"] > config.TRAIN_END) & (d["datetime"] <= config.VAL_END)).sum()),
                  "n_test": int((d["datetime"] > config.VAL_END).sum())},
        "pm25_missing_asli_persen": round(float(100 * (~d["pm25_obs"]).mean()), 2),
        "pm25_ringkasan": {k: round(float(v), 2) for k, v in d["PM2.5"].describe().items()},
        "pm25_per_stasiun": {s: round(float(g["PM2.5"].mean()), 2) for s, g in d.groupby("station")},
        "pm25_per_bulan": {int(m): round(float(g["PM2.5"].mean()), 2) for m, g in d.groupby("month")},
        "pm25_per_jam": {int(h): round(float(g["PM2.5"].mean()), 2) for h, g in d.groupby("hour")},
        "pm25_per_tahun": {int(y): round(float(g["PM2.5"].mean()), 2) for y, g in d.groupby("year")},
        "korelasi_dengan_pm25": {c: round(float(d[c].corr(d["PM2.5"])), 3)
                                 for c in ["PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]},
        "histogram_pm25": dict(zip(["bins", "counts"], [
            [round(float(b), 1) for b in np.histogram(d["PM2.5"], bins=30, range=(0, 600))[1]],
            [int(c) for c in np.histogram(d["PM2.5"], bins=30, range=(0, 600))[0]]])),
    }
    OUT_STATS.write_text(json.dumps(stats, indent=1, ensure_ascii=False))

    # contoh jendela: periode test, stasiun Dongsi, target asli tersedia, 4 kondisi PM2.5 berbeda
    t = d[(d["station"] == "Dongsi") & (d["datetime"] > config.VAL_END)].sort_values("datetime").reset_index(drop=True)
    target = t["PM2.5"].shift(-H)
    ok = t["pm25_obs"].shift(-H).fillna(False).astype(bool) & t.index.to_series().ge(W - 1)
    # label berdasar PM2.5 jam terakhir (dibatasi ke indeks yang punya 24 jam sebelumnya)
    picks = {"Bersih (< 35)": t["PM2.5"] < 35, "Sedang (35-75)": t["PM2.5"].between(35, 75),
             "Tidak sehat (75-150)": t["PM2.5"].between(75, 150), "Sangat tinggi (> 200)": t["PM2.5"] > 200}
    rng = np.random.default_rng(config.SEED)
    rows = []
    for k, (label, m) in enumerate(picks.items()):
        cand = np.flatnonzero((m & ok).to_numpy())
        if not len(cand):
            continue
        end = int(rng.choice(cand))
        w = t.iloc[end - W + 1: end + 1]
        for _, r in w.iterrows():
            rows.append({"window_id": k, "label": label, "station": "Dongsi", "datetime": r["datetime"],
                         **{c: round(float(r[c]), 3) for c in RAW}, "aktual_plus6": round(float(target.iloc[end]), 2)})
    OUT_SAMPLE.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_SAMPLE, index=False)
    print("tersimpan:", OUT_STATS, OUT_SAMPLE, f"({len(rows) // W} jendela)")


if __name__ == "__main__":
    main()
