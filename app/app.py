"""Dashboard Streamlit (kerangka). Jalankan dari root repo: streamlit run app/app.py"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config
from src.metrics import inverse_pm25

st.set_page_config(page_title="Prakiraan PM2.5 Beijing", layout="wide")
page = st.sidebar.radio("Halaman", ["Beranda", "Data dan EDA", "GA Optimization", "Hasil Model", "Prediksi"])


@st.cache_data
def load_data():
    import joblib
    return pd.read_parquet(config.DATA_CLEAN), joblib.load(config.PREPROCESS_ART)


@st.cache_resource
def load_model(name="baseline_h6.keras"):
    from tensorflow import keras
    return keras.models.load_model(config.MODELS / name)


if page == "Beranda":
    st.title("Prakiraan PM2.5 Multi-Stasiun Beijing")
    st.write("Tubes Kecerdasan Buatan, Kelompok 10. Model CNN-LSTM memprediksi PM2.5 "
             f"{config.HORIZON} jam ke depan dari {config.WINDOW} jam terakhir di 12 stasiun. "
             "Data: Beijing Multi-Site Air Quality (UCI 501), 2013-2017.")
    st.info("Tahap: GA (seleksi fitur, M13), PSO (hyperparameter, M14), lalu sistem fuzzy (M15).")

elif page == "Data dan EDA":
    st.title("Data dan EDA")
    img = config.MODELS / "eda_overview.png"
    if img.exists():
        st.image(str(img))
    else:
        st.warning("eda_overview.png belum ada di folder models/.")

elif page == "GA Optimization":
    st.title("GA: Seleksi Fitur")
    st.markdown("Kromosom biner 14 gen (10 polutan/meteorologi, arah angin, jam, bulan, identitas stasiun). "
                "PM2.5 selalu dipakai. **Fitness** = RMSE validation + λ · (gen terpilih / 14), diminimalkan. "
                "Hanya data train dan validation yang dipakai; test tidak disentuh.")
    files = sorted(config.MODELS.glob("ga_seed*.json"))
    if not files:
        st.warning("Hasil GA belum ada di folder models/ (ga_seed*.json).")
    else:
        runs = [json.load(open(f)) for f in files]
        st.subheader("Ringkasan per seed")
        st.dataframe(pd.DataFrame([{
            "seed": r["seed"], "best_fitness": round(r["best_fitness"], 3),
            "RMSE_val": round(r["best_info"]["rmse_val"], 3), "jumlah_gen_dipilih": sum(r["best_mask"]),
            "evaluasi_baru": r["n_new_evals"], "waktu_s": r["total_time_s"], "berhenti": r["stopped_by"]}
            for r in runs]), use_container_width=True)
        best = [r["best_fitness"] for r in runs]
        st.caption(f"Best {min(best):.3f} | mean {np.mean(best):.3f} | std {np.std(best, ddof=1) if len(best) > 1 else float('nan'):.3f}")
        st.subheader("Kurva konvergensi")
        st.line_chart(pd.DataFrame({f"seed {r['seed']}": pd.Series([h["best_so_far"] for h in r["history"]])
                                    for r in runs}))
        st.subheader("Parameter GA")
        st.json({"params": runs[0]["params"], "fitness_setting": runs[0]["meta"]})
    sel = config.MODELS / "ga_selected.json"
    if sel.exists():
        s = json.load(open(sel))
        st.subheader(f"Fitur terpilih (seed {s['seed']})")
        st.dataframe(pd.DataFrame({"gen": s["gene_names"],
                                   "status": ["dipilih" if m else "dibuang" for m in s["mask"]]}),
                     use_container_width=True)
    cmp = config.MODELS / "ga_vs_baseline.json"
    if cmp.exists():
        st.subheader("Baseline NN vs GA+NN (metrik validation)")
        st.dataframe(pd.DataFrame(json.load(open(cmp))), use_container_width=True)

elif page == "Hasil Model":
    st.title("Hasil Model")
    f = config.MODELS / f"baseline_h{config.HORIZON}_results.json"
    if f.exists():
        res = json.load(open(f))
        rows = []
        for model_name in ["persistence", "cnn_lstm"]:
            for split in ["val", "test"]:
                rows.append({"Model": model_name, "Split": split, **res[model_name][split]})
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
    else:
        st.warning("File hasil baseline belum ada.")
    img = config.MODELS / f"baseline_h{config.HORIZON}_actual_vs_pred.png"
    if img.exists():
        st.image(str(img))

elif page == "Prediksi":
    st.title("Prediksi PM2.5")
    df, art = load_data()
    mu, sd, feats = art["mu"], art["sd"], art["feature_cols"]
    station = st.selectbox("Stasiun", art["stations"])
    d = df[df["station"] == station].sort_values("datetime").reset_index(drop=True)
    test_idx = d.index[d["datetime"] > config.VAL_END]
    i = st.slider("Indeks jam target (periode test)", int(test_idx.min()), int(test_idx.max()),
                  int(test_idx.min()) + 100)
    e = i - config.HORIZON  # jam terakhir window
    win = d.loc[e - config.WINDOW + 1: e, feats].to_numpy(dtype=np.float32)[None]
    pred = float(inverse_pm25(load_model().predict(win, verbose=0).ravel()[0], mu, sd))
    persistence = float(inverse_pm25(d.loc[e, "PM2.5"], mu, sd))
    c1, c2, c3 = st.columns(3)
    c1.metric("Target (waktu)", str(d.loc[i, "datetime"]))
    c2.metric("Prediksi CNN-LSTM (ug/m3)", f"{pred:.1f}")
    c3.metric("Persistence (ug/m3)", f"{persistence:.1f}")
    if d.loc[i, "pm25_obs"]:
        st.metric("Aktual (ug/m3)", f"{float(inverse_pm25(d.loc[i, 'PM2.5'], mu, sd)):.1f}")
    else:
        st.caption("Nilai aktual jam ini kosong di data asli.")
