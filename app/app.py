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
page = st.sidebar.radio("Halaman", ["Beranda", "Data dan EDA", "GA Optimization", "PSO Optimization", "Model Comparison", "Hasil Model", "Prediksi"])


@st.cache_data
def load_data():
    import joblib
    return pd.read_parquet(config.DATA_CLEAN), joblib.load(config.PREPROCESS_ART)


@st.cache_resource
def load_model(name="baseline_h6.keras"):
    from tensorflow import keras
    return keras.models.load_model(config.MODELS / name)


def convergence_chart(curves, ylabel="Fitness (RMSE val)", xlabel="Iterasi"):
    """curves: dict nama -> list nilai. Sumbu Y dipersempit ke rentang data agar penurunan terlihat."""
    import altair as alt
    rows = [{"x": i + 1, "seri": k, "y": v} for k, vals in curves.items() for i, v in enumerate(vals)]
    d = pd.DataFrame(rows)
    lo, hi = d["y"].min(), d["y"].max()
    pad = max((hi - lo) * 0.15, 0.1)
    return (alt.Chart(d).mark_line(point=True).encode(
        x=alt.X("x:Q", title=xlabel, axis=alt.Axis(tickMinStep=1)),
        y=alt.Y("y:Q", title=ylabel, scale=alt.Scale(domain=[float(lo - pad), float(hi + pad)], zero=False)),
        color=alt.Color("seri:N", title=None),
        tooltip=["seri", "x", alt.Tooltip("y:Q", format=".3f")])
        .properties(height=320))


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
        st.altair_chart(convergence_chart({f"seed {r['seed']}": [h["best_so_far"] for h in r["history"]]
                                           for r in runs}, xlabel="Generasi"), use_container_width=True)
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

elif page == "PSO Optimization":
    st.title("PSO: Optimasi Hyperparameter CNN-LSTM")
    st.markdown("Partikel = 5 hyperparameter (filters, kernel_size, lstm_units, dropout, lr). "
                "**Fitness** = RMSE validation (diminimalkan), dievaluasi pada 25% data train dan 4 epoch. "
                "PSO dijalankan dua kali: pada **semua fitur (29)** dan pada **fitur hasil GA (7)**. Test tidak disentuh.")
    files = sorted(config.MODELS.glob("pso_*_seed*.json"))
    if not files:
        st.warning("Hasil PSO belum ada di folder models/ (pso_all_seed*.json, pso_ga_seed*.json).")
    else:
        runs = [json.load(open(f)) for f in files]
        label = {"all": "Semua fitur", "ga": "Fitur GA"}
        st.subheader("Ringkasan per seed")
        st.dataframe(pd.DataFrame([{
            "set_fitur": label.get(r["meta"]["features"], r["meta"]["features"]),
            "n_fitur": r["meta"]["n_features"], "seed": r["seed"],
            "gbest_RMSE_val": round(r["best_fitness"], 3), "iterasi": len(r["history"]),
            "evaluasi": r["n_new_evals"], "waktu_s": r["total_time_s"], "berhenti": r["stopped_by"]}
            for r in runs]), use_container_width=True)
        st.subheader("Rata-rata antar seed")
        agg = {}
        for r in runs:
            agg.setdefault(label.get(r["meta"]["features"], r["meta"]["features"]), []).append(r["best_fitness"])
        st.dataframe(pd.DataFrame([{
            "set_fitur": k, "jumlah_seed": len(v), "best": round(min(v), 3), "mean": round(float(np.mean(v)), 3),
            "std": round(float(np.std(v, ddof=1)), 3) if len(v) > 1 else None} for k, v in agg.items()]),
            use_container_width=True)
        st.subheader("Kurva konvergensi (gbest)")
        st.altair_chart(convergence_chart({
            f"{label.get(r['meta']['features'])} seed {r['seed']}": [h["gbest"] for h in r["history"]]
            for r in runs}), use_container_width=True)
        st.caption("Selisih kecil antar set fitur masih dalam derau evaluasi (satu run per konfigurasi, "
                   "4 epoch, 25% data). Bandingkan hasil akhir lewat pelatihan ulang penuh.")
        st.subheader("Hyperparameter terbaik per run")
        st.dataframe(pd.DataFrame([{
            "set_fitur": label.get(r["meta"]["features"]), "seed": r["seed"], **r["best_params"]}
            for r in runs]), use_container_width=True)
        st.subheader("Parameter PSO dan ruang pencarian")
        st.json({"params": runs[0]["params"], "space": runs[0]["space"]})

elif page == "Model Comparison":
    st.title("Perbandingan Model")
    f = config.MODELS / "model_comparison.json"
    if f.exists():
        data = json.load(open(f))
        st.dataframe(pd.DataFrame(data), use_container_width=True)
    else:
        st.info("Hasil perbandingan akhir belum tersedia (model_comparison.json dibuat oleh 04_perbandingan.ipynb).")
    cmp = config.MODELS / "ga_vs_baseline.json"
    if cmp.exists():
        st.subheader("Sementara: Baseline NN vs GA+NN (validation, 3 seed)")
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
