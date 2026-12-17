"""Dashboard Streamlit - Prakiraan PM2.5 Multi-Stasiun Beijing (Kelompok 10).

Jalankan dari root repo:  streamlit run app/app.py
Dashboard hanya membaca berkas kecil yang ada di repo (models/*.json, app_data/*.csv),
sehingga bisa dideploy ke Streamlit Community Cloud tanpa dataset mentah.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config, fuzzy, inference  # noqa: E402

M = config.MODELS
SAMPLE = config.ROOT / "app_data" / "sample_windows.csv"
PAGES = ["Overview", "Dataset Explorer", "GA Optimization", "PSO Optimization", "Neural Network",
         "Fuzzy Inference", "Prediction / Simulation", "Model Comparison", "Tentang dan Batasan"]
LABEL_ICON = {"Aman": "🟢", "Waspada": "🟡", "Siaga": "🟠", "Bahaya": "🔴"}

st.set_page_config(page_title="Prakiraan PM2.5 Beijing", layout="wide")
page = st.sidebar.radio("Halaman", PAGES)
st.sidebar.caption("Tubes Kecerdasan Buatan, Kelompok 10, ITK")


def jload(name, default=None):
    p = M / name
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default
    except (OSError, ValueError):
        return default


def line_chart(curves, ylabel, xlabel, height=300):
    """curves: dict nama -> list nilai. Sumbu Y dipersempit ke rentang data."""
    import altair as alt
    d = pd.DataFrame([{"x": i + 1, "seri": k, "y": v} for k, vals in curves.items() for i, v in enumerate(vals)])
    lo, hi = d["y"].min(), d["y"].max()
    pad = max((hi - lo) * 0.15, 1e-3)
    return (alt.Chart(d).mark_line(point=True).encode(
        x=alt.X("x:Q", title=xlabel, axis=alt.Axis(tickMinStep=1)),
        y=alt.Y("y:Q", title=ylabel, scale=alt.Scale(domain=[float(lo - pad), float(hi + pad)], zero=False)),
        color=alt.Color("seri:N", title=None),
        tooltip=["seri", "x", alt.Tooltip("y:Q", format=".4f")]).properties(height=height))


def bar_chart(series, title_x, title_y, height=260):
    import altair as alt
    d = pd.DataFrame({"x": [str(k) for k in series], "y": list(series.values())})
    return (alt.Chart(d).mark_bar().encode(x=alt.X("x:N", sort=None, title=title_x),
                                           y=alt.Y("y:Q", title=title_y),
                                           tooltip=["x", "y"]).properties(height=height))


def missing(msg):
    st.warning(msg)


@st.cache_resource(show_spinner="Memuat model...")
def get_model():
    return inference.load_model()


# ============================================================ Overview
if page == "Overview":
    st.title("Prakiraan PM2.5 Multi-Stasiun Beijing")
    st.write(f"Sistem memprediksi PM2.5 **{config.HORIZON} jam ke depan** dari **{config.WINDOW} jam** data terakhir "
             "di 12 stasiun pemantau Beijing, lalu mengubah prediksi menjadi **keputusan peringatan** "
             "(Aman, Waspada, Siaga, Bahaya) dengan sistem fuzzy.")
    st.subheader("Alur sistem")
    st.code("24 jam data mentah -> validasi -> imputasi dan scaling (statistik train) -> 7 fitur hasil GA\n"
            "   -> CNN-LSTM (hyperparameter hasil PSO) -> PM2.5 +6 jam (ug/m3)\n"
            "   -> fuzzy Mamdani (PM2.5 prediksi, tren, angin) -> skor 0-100 -> Aman / Waspada / Siaga / Bahaya",
            language="text")
    c1, c2, c3 = st.columns(3)
    c1.markdown("**GA** memilih 7 dari 29 fitur (PM2.5, PRES, DEWP, RAIN, WSPM, hour_sin, hour_cos).")
    c2.markdown("**PSO** mencari hyperparameter CNN-LSTM (filters, kernel, LSTM units, dropout, learning rate).")
    c3.markdown("**Fuzzy** menjelaskan prediksi sebagai tingkat peringatan dengan 30 aturan yang bisa dibaca.")
    cmp = jload("model_comparison.json")
    if cmp:
        best = min(cmp, key=lambda r: float(r["test_RMSE"].split("±")[0]))
        st.subheader("Ringkasan hasil")
        d = pd.DataFrame(cmp)
        k1, k2, k3 = st.columns(3)
        k1.metric("RMSE test terbaik (3 seed)", best["test_RMSE"], help=f"Model: {best['model']}")
        k2.metric("Parameter NN terkecil", f"{int(d['parameter_NN'].min()):,}")
        k3.metric("Fitur terpakai (GA)", "7 dari 29")
        st.info("Keempat model setara secara statistik (selisih RMSE test lebih kecil dari simpangan antar seed). "
                "Manfaat GA dan PSO ada pada model yang lebih kecil, bukan pada akurasi yang lebih tinggi.")
    st.caption("Data: Beijing Multi-Site Air Quality (UCI 501), 2013-03-01 s.d. 2017-02-28, per jam. "
               "Pembagian kronologis: train sampai 2015, validation sampai Agustus 2016, test sesudahnya.")

# ============================================================ Dataset Explorer
elif page == "Dataset Explorer":
    st.title("Dataset Explorer")
    s = jload("eda_stats.json")
    if not s:
        missing("models/eda_stats.json belum ada. Jalankan `python scripts/make_dashboard_data.py` lalu commit hasilnya.")
        img = M / "eda_overview.png"
        if img.exists():
            st.image(str(img))
    else:
        with st.expander("Deskripsi dataset dan istilah (baca dulu)", expanded=True):
            st.markdown(
                "**Sumber dan isi.** Data kualitas udara per jam dari 12 stasiun pemantau di Beijing, dilengkapi data cuaca. "
                "Satu baris berisi hasil pengukuran satu stasiun pada satu jam. Tugas model adalah memprakirakan PM2.5 enam jam ke depan.\n\n"
                "**Polutan (satuan µg/m³):**\n"
                "- **PM2.5**: partikel dengan diameter kurang dari 2,5 µm. Cukup kecil untuk masuk jauh ke paru-paru. Ini variabel yang diprakirakan.\n"
                "- **PM10**: partikel dengan diameter kurang dari 10 µm, misalnya debu dan serbuk.\n"
                "- **SO2** (sulfur dioksida): gas hasil pembakaran bahan bakar yang mengandung belerang.\n"
                "- **NO2** (nitrogen dioksida): gas dari kendaraan dan pembakaran.\n"
                "- **CO** (karbon monoksida): gas hasil pembakaran tidak sempurna.\n"
                "- **O3** (ozon permukaan): terbentuk dari reaksi sinar matahari dengan gas lain, bukan dilepas langsung.\n\n"
                "**Cuaca dan waktu.** Suhu, tekanan, titik embun, curah hujan, kecepatan dan arah angin, serta jam, bulan, dan stasiun "
                "dipakai sebagai fitur tambahan karena cuaca ikut menentukan penumpukan atau penyebaran polutan.\n\n"
                "**Cara membaca halaman ini (EDA).** Kartu di atas merangkum ukuran data dan persentase PM2.5 yang kosong. "
                "Grafik di bawahnya menunjukkan pola PM2.5 menurut stasiun, bulan, jam, dan sebarannya. "
                "Pola inilah yang menjadi alasan memakai jam dan bulan sebagai fitur."
            )
        k = st.columns(4)
        k[0].metric("Baris data", f"{s['n_baris']:,}")
        k[1].metric("Stasiun", s["n_stasiun"])
        k[2].metric("PM2.5 kosong (asli)", f"{s['pm25_missing_asli_persen']}%")
        k[3].metric("Rata-rata PM2.5", f"{s['pm25_ringkasan']['mean']:.1f}")
        st.caption(f"Periode {s['periode'][0][:10]} s.d. {s['periode'][1][:10]}. Split: train {s['split']['n_train']:,}, "
                   f"validation {s['split']['n_val']:,}, test {s['split']['n_test']:,} baris.")
        a, b = st.columns(2)
        a.subheader("Rata-rata PM2.5 per stasiun")
        a.altair_chart(bar_chart(s["pm25_per_stasiun"], "Stasiun", "ug/m3"), use_container_width=True)
        a.caption("Menunjukkan rata-rata PM2.5 tiap stasiun. Batang yang lebih tinggi berarti stasiun itu rata-rata lebih tercemar. "
                  "Selisih antarstasiun terlihat kecil dibanding variasi waktu, tetapi tetap perlu dibedakan oleh model.")
        b.subheader("Rata-rata PM2.5 per bulan")
        b.altair_chart(bar_chart(s["pm25_per_bulan"], "Bulan", "ug/m3"), use_container_width=True)
        b.caption("Menunjukkan pola musiman. Bulan dengan batang tinggi adalah periode yang rata-rata lebih tercemar, "
                  "jadi bulan layak dipakai sebagai fitur.")
        c, d = st.columns(2)
        c.subheader("Rata-rata PM2.5 per jam")
        c.altair_chart(bar_chart(s["pm25_per_jam"], "Jam", "ug/m3"), use_container_width=True)
        c.caption("Menunjukkan pola harian. Naik-turunnya batang antarjam memperlihatkan bahwa jam dalam sehari memengaruhi kadar PM2.5.")
        d.subheader("Sebaran PM2.5")
        h = s["histogram_pm25"]
        d.altair_chart(bar_chart(dict(zip([f"{b:.0f}" for b in h["bins"][:-1]], h["counts"])), "PM2.5 (ug/m3)", "Jumlah"),
                       use_container_width=True)
        d.caption("Menunjukkan seberapa sering PM2.5 berada pada tiap rentang nilai. Ekor yang panjang ke kanan berarti "
                  "kejadian PM2.5 tinggi jarang tetapi ada, dan inilah yang paling sulit diprakirakan.")
        st.subheader("Korelasi dengan PM2.5")
        st.altair_chart(bar_chart(s["korelasi_dengan_pm25"], "Variabel", "Korelasi Pearson"), use_container_width=True)
        st.caption("Cara membaca: batang bernilai mendekati +1 berarti variabel naik bersama PM2.5, mendekati -1 berarti "
                   "berlawanan arah, dan mendekati 0 berarti hubungan linearnya lemah. Variabel dengan korelasi kuat "
                   "menjadi kandidat fitur yang berguna, tetapi pemilihan fitur akhir dilakukan GA, bukan hanya dari korelasi.")
        st.caption("Korelasi bukan sebab-akibat, dan hubungan nonlinear tidak tertangkap. "
                   "Nilai kosong diisi forward-fill maksimal 6 jam, sisanya median data train.")
        kf = jload("korelasi_fitur.json")
        if kf:
            import altair as alt
            st.subheader("Matriks korelasi antarfitur")
            kol = kf["kolom"]
            cells = [{"x": kol[j], "y": kol[i], "r": v} for i, row in enumerate(kf["matriks"]) for j, v in enumerate(row)]
            base = alt.Chart(pd.DataFrame(cells)).encode(
                x=alt.X("x:N", sort=kol, title=None, axis=alt.Axis(labelAngle=-45)), y=alt.Y("y:N", sort=kol, title=None))
            heat = base.mark_rect().encode(color=alt.Color("r:Q", scale=alt.Scale(domain=[-1, 0, 1], range=["#2c7bb6", "#f7f7f7", "#d7191c"]),
                                                          title="Korelasi"), tooltip=["y", "x", alt.Tooltip("r:Q", format=".2f")])
            teks = base.mark_text(fontSize=9).encode(text=alt.Text("r:Q", format=".2f"),
                                                     color=alt.condition("abs(datum.r) > 0.6", alt.value("white"), alt.value("black")))
            st.altair_chart((heat + teks).properties(height=520), use_container_width=True)
            st.caption("Cara membaca: tiap kotak adalah korelasi Pearson antara dua fitur. Merah berarti naik bersama, biru berarti "
                       "berlawanan arah, putih berarti hubungan linearnya lemah, dan diagonal selalu 1 (fitur dengan dirinya sendiri). "
                       "Pasangan fitur yang berkorelasi sangat kuat (misalnya PM2.5 dengan PM10, atau TEMP dengan DEWP) membawa informasi "
                       "yang mirip, sehingga salah satunya bisa dibuang tanpa banyak kehilangan informasi. Itu salah satu alasan GA "
                       "tidak memilih semua fitur. Matriks dihitung pada data train saja agar tidak memakai informasi dari validation "
                       "atau test. " + kf.get("catatan", ""))
        with st.expander("Statistik ringkas PM2.5"):
            st.json(s["pm25_ringkasan"])

# ============================================================ GA
elif page == "GA Optimization":
    st.title("GA: Seleksi Fitur")
    st.markdown("Kromosom biner 14 gen (10 polutan/meteorologi, arah angin, jam, bulan, stasiun). PM2.5 selalu dipakai. "
                "**Fitness** = RMSE validation + λ · (gen terpilih / 14), diminimalkan. Test tidak disentuh.")
    runs = [json.loads(f.read_text()) for f in sorted(M.glob("ga_seed*.json"))]
    if not runs:
        missing("Hasil GA belum ada (models/ga_seed*.json).")
    else:
        st.subheader("Ringkasan per seed")
        st.dataframe(pd.DataFrame([{
            "seed": r["seed"], "best_fitness": round(r["best_fitness"], 3),
            "RMSE_val": round(r["best_info"]["rmse_val"], 3), "gen_dipilih": sum(r["best_mask"]),
            "evaluasi_baru": r["n_new_evals"], "waktu_s": r["total_time_s"], "berhenti": r["stopped_by"]}
            for r in runs]), use_container_width=True)
        st.subheader("Kurva konvergensi")
        st.altair_chart(line_chart({f"seed {r['seed']}": [h["best_so_far"] for h in r["history"]] for r in runs},
                                   "Fitness (RMSE val)", "Generasi"), use_container_width=True)
        st.caption("Menunjukkan nilai fitness terbaik tiap generasi (makin kecil makin baik). Kurva yang turun lalu mendatar "
                   "berarti GA sudah menemukan kombinasi fitur yang sulit diperbaiki lagi. Tiga garis adalah tiga seed acak yang berbeda; "
                   "jika hasilnya berdekatan, hasil GA cukup stabil. Garis yang berakhir lebih awal bukan error: kolom berhenti pada "
                   "tabel ringkasan menunjukkan alasannya, yaitu patience (fitness terbaik tidak membaik selama beberapa generasi "
                   "berturut-turut), bukan karena batas generasi tercapai.")
        st.subheader("Parameter GA")
        gp = runs[0]["params"]
        penjelasan = {
            "pop_size": ("Ukuran populasi", "Jumlah kromosom (kombinasi fitur) dalam satu generasi."),
            "n_gen": ("Generasi maksimum", "Batas atas jumlah generasi yang dijalankan."),
            "n_elite": ("Elitisme", "Jumlah kromosom terbaik yang disalin langsung ke generasi berikutnya."),
            "tournament_k": ("Ukuran turnamen", "Jumlah kromosom yang diadu saat memilih induk; makin besar, seleksi makin ketat."),
            "patience": ("Kesabaran (early stopping)", "GA berhenti jika fitness terbaik tidak membaik selama sekian generasi berturut-turut."),
            "pc": ("Peluang crossover", "Peluang dua induk disilangkan untuk menghasilkan anak."),
            "pm": ("Peluang mutasi per gen", "Peluang satu gen berubah (dipilih atau dibuang); nilai ini setara kira-kira satu gen per kromosom."),
        }
        g1, g2 = st.columns(2)
        jumlah = {penjelasan[k][0]: gp[k] for k in ["pop_size", "n_gen", "n_elite", "tournament_k", "patience"] if k in gp}
        peluang = {penjelasan[k][0]: round(float(gp[k]), 4) for k in ["pc", "pm"] if k in gp}
        if jumlah:
            g1.markdown("**Parameter jumlah**")
            g1.altair_chart(bar_chart(jumlah, "Parameter", "Nilai"), use_container_width=True)
        if peluang:
            g2.markdown("**Parameter peluang (0 sampai 1)**")
            g2.altair_chart(bar_chart(peluang, "Parameter", "Peluang"), use_container_width=True)
        st.caption("Menunjukkan nilai parameter yang dipakai GA. Parameter jumlah dan parameter peluang dipisah karena skalanya berbeda. "
                   "Peluang crossover tinggi (eksplorasi lewat pasangan baru), sedangkan peluang mutasi kecil agar kromosom bagus tidak rusak.")
        st.dataframe(pd.DataFrame([{"Parameter": k, "Nama": penjelasan[k][0], "Nilai": gp[k], "Arti": penjelasan[k][1]}
                                   for k in penjelasan if k in gp]), use_container_width=True, hide_index=True)
        with st.expander("Detail lengkap (JSON)"):
            st.json({"params": runs[0]["params"], "fitness": runs[0]["meta"]})
    sel = jload("ga_selected.json")
    if sel:
        st.subheader(f"Fitur terpilih (seed {sel['seed']})")
        st.dataframe(pd.DataFrame({"gen": sel["gene_names"],
                                   "status": ["dipilih" if m else "dibuang" for m in sel["mask"]]}),
                     use_container_width=True)
        st.markdown(f"**Ringkasan seleksi:** {sum(sel['mask'])} dari {len(sel['mask'])} gen dipilih GA, "
                    f"sehingga model final memakai {len(sel['columns'])} kolom masukan dari total 29 fitur. "
                    "GA memilih fitur yang menurunkan RMSE validation sambil memberi penalti untuk jumlah fitur, "
                    "jadi model menjadi lebih kecil tanpa menurunkan akurasi secara berarti. PM2.5 selalu dipakai.")
        st.success("Kolom masukan NN: " + ", ".join(sel["columns"]))

# ============================================================ PSO
elif page == "PSO Optimization":
    st.title("PSO: Optimasi Hyperparameter CNN-LSTM")
    st.markdown("Partikel = 5 hyperparameter (filters, kernel_size, lstm_units, dropout, lr). **Fitness** = RMSE validation "
                "pada 25% data train dan 4 epoch. Dijalankan pada **semua fitur (29)** dan **fitur GA (7)**.")
    runs = [json.loads(f.read_text()) for f in sorted(M.glob("pso_*_seed*.json"))]
    runs = [r for r in runs if "meta" in r]
    if not runs:
        missing("Hasil PSO belum ada (models/pso_*_seed*.json).")
    else:
        lab = {"all": "Semua fitur", "ga": "Fitur GA"}
        st.subheader("Ringkasan per seed")
        st.dataframe(pd.DataFrame([{
            "set_fitur": lab.get(r["meta"]["features"], r["meta"]["features"]), "seed": r["seed"],
            "gbest_RMSE_val": round(r["best_fitness"], 3), "iterasi": len(r["history"]),
            "evaluasi": r["n_new_evals"], "waktu_s": r["total_time_s"], "berhenti": r["stopped_by"]}
            for r in runs]), use_container_width=True)
        st.subheader("Kurva konvergensi (gbest)")
        import altair as alt
        kurva = line_chart({f"{lab.get(r['meta']['features'])} seed {r['seed']}":
                            [h["gbest"] for h in r["history"]] for r in runs},
                           "gbest (RMSE val)", "Iterasi")
        akhir = pd.DataFrame([{"x": len(r["history"]), "y": r["history"][-1]["gbest"],
                               "seri": f"{lab.get(r['meta']['features'])} seed {r['seed']}"} for r in runs])
        titik = alt.Chart(akhir).mark_point(shape="diamond", size=170, filled=True, stroke="white", strokeWidth=1.5).encode(
            x="x:Q", y="y:Q", color=alt.Color("seri:N", title=None), tooltip=["seri", "x", alt.Tooltip("y:Q", format=".4f")])
        st.altair_chart(kurva + titik, use_container_width=True)
        st.caption("Menunjukkan nilai terbaik yang ditemukan seluruh partikel (gbest) pada tiap iterasi. Kurva yang turun "
                   "menandakan hyperparameter makin baik, dan yang mendatar menandakan pencarian sudah konvergen.")
        st.caption("Belah ketupat di ujung tiap garis menandai iterasi terakhir run itu. Garis yang berakhir lebih awal bukan error: "
                   "ada dua alasan berhenti. Kolom alasan_berhenti bernilai patience bila gbest tidak membaik selama beberapa iterasi "
                   "berturut-turut (penghentian dini, karena evaluasi fitness mahal dan pencarian tanpa perbaikan hanya membuang waktu), "
                   "dan max_iter bila run sudah mencapai batas iterasi maksimum.")
        st.dataframe(pd.DataFrame([{
            "set_fitur": lab.get(r["meta"]["features"], r["meta"]["features"]), "seed": r["seed"],
            "iterasi_dijalankan": len(r["history"]), "gbest_awal": round(r["history"][0]["gbest"], 3),
            "gbest_akhir": round(r["history"][-1]["gbest"], 3), "alasan_berhenti": r["stopped_by"]} for r in runs]),
            use_container_width=True, hide_index=True)
        st.caption("Selisih kecil antar set fitur masih dalam derau evaluasi (fitness murah, satu run per konfigurasi).")
        st.subheader("Hyperparameter terbaik per run")
        st.dataframe(pd.DataFrame([{"set_fitur": lab.get(r["meta"]["features"]), "seed": r["seed"], **r["best_params"]}
                                   for r in runs]), use_container_width=True)
        st.subheader("Parameter PSO dan ruang pencarian")
        pp = runs[0].get("params", {}) or {}
        sp = runs[0].get("space", {}) or {}
        num = {k: v for k, v in pp.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
        jml = {k: v for k, v in num.items() if isinstance(v, int)}
        koef = {k: round(float(v), 4) for k, v in num.items() if isinstance(v, float)}
        if jml or koef:
            p1, p2 = st.columns(2)
            if jml:
                p1.markdown("**Parameter swarm (jumlah)**")
                p1.altair_chart(bar_chart(jml, "Parameter", "Nilai"), use_container_width=True)
            if koef:
                p2.markdown("**Parameter swarm (koefisien)**")
                p2.altair_chart(bar_chart(koef, "Parameter", "Nilai"), use_container_width=True)
            st.caption("Menunjukkan nilai parameter algoritma PSO itu sendiri (ukuran swarm, jumlah iterasi, patience, "
                       "bobot inersia, dan koefisien kognitif atau sosial bila ada). Parameter jumlah dan koefisien "
                       "dipisah karena skalanya berbeda.")

        def _batas(v):
            if isinstance(v, dict):
                lo = next((v[k] for k in ("low", "lo", "min", "lower", "batas_bawah") if k in v), None)
                hi = next((v[k] for k in ("high", "hi", "max", "upper", "batas_atas") if k in v), None)
                return lo, hi
            if isinstance(v, (list, tuple)) and len(v) >= 2:
                return v[0], v[1]
            return None, None

        if isinstance(sp, list):
            sp = {d.get("name", f"p{i}"): d for i, d in enumerate(sp) if isinstance(d, dict)}
        rng = {}
        for nama, v in (sp.items() if isinstance(sp, dict) else []):
            lo, hi = _batas(v)
            if isinstance(lo, (int, float)) and isinstance(hi, (int, float)) and hi > lo:
                rng[nama] = (float(lo), float(hi))
        if rng:
            import math
            baris, titik_pos = [], []
            for nama, (lo, hi) in rng.items():
                log = lo > 0 and hi / lo >= 100
                baris.append({"Hyperparameter": nama, "Batas bawah": lo, "Batas atas": hi,
                              "Skala": "logaritmik" if log else "linear"})
                for r in runs:
                    val = r["best_params"].get(nama)
                    if val is None:
                        continue
                    f = (math.log(val / lo) / math.log(hi / lo)) if log else (val - lo) / (hi - lo)
                    titik_pos.append({"Hyperparameter": nama, "posisi": max(0.0, min(1.0, f)), "nilai": val,
                                      "run": f"{lab.get(r['meta']['features'])} seed {r['seed']}"})
            st.markdown("**Ruang pencarian dan posisi hasil terbaik tiap run**")
            st.dataframe(pd.DataFrame(baris), use_container_width=True, hide_index=True)
            if titik_pos:
                dasar_r = alt.Chart(pd.DataFrame({"Hyperparameter": list(rng), "a": 0.0, "b": 1.0})).mark_rule(
                    color="gray", strokeWidth=3).encode(
                    y=alt.Y("Hyperparameter:N", sort=list(rng), title=None),
                    x=alt.X("a:Q", scale=alt.Scale(domain=[0, 1]), title="Posisi dalam ruang pencarian (0 = batas bawah, 1 = batas atas)"),
                    x2="b:Q")
                tp = alt.Chart(pd.DataFrame(titik_pos)).mark_point(filled=True, size=110, opacity=0.9).encode(
                    y=alt.Y("Hyperparameter:N", sort=list(rng)), x=alt.X("posisi:Q", scale=alt.Scale(domain=[0, 1])),
                    color=alt.Color("run:N", title=None),
                    tooltip=["Hyperparameter", "run", alt.Tooltip("nilai:Q", format=".4g")])
                st.altair_chart((dasar_r + tp).properties(height=230), use_container_width=True)
            st.caption("Garis abu-abu adalah seluruh rentang yang boleh dicari PSO untuk tiap hyperparameter, diskalakan ke 0 sampai 1 "
                       "(learning rate memakai skala logaritmik bila rentangnya lebar). Titik berwarna adalah nilai terbaik tiap run. "
                       "Titik yang menumpuk di satu area berarti beberapa run sepakat; titik yang menempel di ujung berarti "
                       "batas rentang mungkin perlu diperlebar; titik yang tersebar berarti hyperparameter itu kurang sensitif.")
        else:
            st.info("Format ruang pencarian tidak dikenali, jadi ditampilkan apa adanya di kotak di bawah.")
        with st.expander("Detail lengkap parameter dan ruang pencarian (JSON)"):
            st.json({"params": pp, "space": runs[0].get("space")})
    best = jload("pso_best.json")
    if best:
        st.subheader("Hyperparameter yang dipakai model final")
        st.json(best)

# ============================================================ Neural Network
elif page == "Neural Network":
    st.title("Neural Network: CNN-LSTM")
    cmp = jload("model_comparison.json")
    sel = jload("ga_selected.json")
    st.markdown("**Arsitektur:** 2 lapisan Conv1D kausal -> LSTM -> Dropout -> Dense 32 -> Dense 1 (PM2.5 ter-scale pada +6 jam). "
                f"Masukan: jendela {config.WINDOW} jam x jumlah fitur. Loss: MSE, optimizer Adam, early stopping pada validation.")
    arsi = jload("arsitektur_model.json")
    if arsi:
        st.subheader("Arsitektur dan jumlah parameter per layer")
        judul = {"final_ga_pso_nn": "Model final (GA + PSO + NN)", "baseline_h6": "Baseline (tanpa GA dan PSO)"}
        urut = [k for k in ("final_ga_pso_nn", "baseline_h6") if k in arsi]

        def _k1(v):
            return v[0] if isinstance(v, (list, tuple)) and v else v

        def _ket(l):
            d, t = l["detail"], l["tipe"]
            if t == "Conv1D":
                return f"{d.get('filters')} filter, kernel {_k1(d.get('kernel_size'))}, padding {d.get('padding')}, {d.get('activation')}"
            if t == "LSTM":
                return f"{d.get('units')} unit"
            if t == "Dropout":
                return f"rate {d.get('rate')}"
            if t == "Dense":
                return f"{d.get('units')} unit, {d.get('activation')}"
            return ""

        def _shape(l):
            o = l.get("output")
            return " x ".join(str(x) for x in o[1:]) if isinstance(o, list) and len(o) > 1 else "-"

        tabs = st.tabs([judul[k] for k in urut])
        for tab, k in zip(tabs, urut):
            with tab:
                ly, total = arsi[k]["layers"], arsi[k]["total_parameter"]
                f_in = None
                try:
                    d0 = ly[0]["detail"]
                    f_in = round((ly[0]["parameter"] / d0["filters"] - 1) / _k1(d0["kernel_size"]))
                except Exception:  # noqa: BLE001
                    pass
                masuk = f"{config.WINDOW} x {f_in}" if f_in else f"{config.WINDOW} x fitur"
                try:
                    dot = ["digraph G {rankdir=LR; bgcolor=\"transparent\"; node [shape=box, style=\"rounded,filled\", "
                           "fillcolor=\"#E8F1FB\", fontname=\"Helvetica\", fontsize=11, color=\"#4A6FA5\"]; "
                           "edge [color=\"#888888\"];",
                           f"in [label=\"Input\\n{masuk}\", fillcolor=\"#FFF4D6\"];"]
                    for i, l in enumerate(ly):
                        dot.append(f"n{i} [label=\"{l['tipe']}\\n{_ket(l)}\\n{l['parameter']:,} param\"];")
                    dot.append("in -> n0;" + "".join(f"n{i} -> n{i + 1};" for i in range(len(ly) - 1)) + "}")
                    st.graphviz_chart("\n".join(dot), use_container_width=True)
                except Exception:  # noqa: BLE001
                    st.code(" -> ".join([f"Input {masuk}"] + [f"{l['tipe']} ({_ket(l)})" for l in ly]), language="text")
                st.dataframe(pd.DataFrame([{"No": i, "Layer": l["tipe"], "Output (langkah x kanal)": _shape(l),
                                            "Pengaturan": _ket(l), "Parameter": l["parameter"],
                                            "Persen total": f"{100 * l['parameter'] / total:.1f}%"}
                                           for i, l in enumerate(ly, 1)]), use_container_width=True, hide_index=True)
                st.markdown(f"**Total {total:,} parameter** (semuanya dapat dilatih).")
                st.altair_chart(bar_chart({f"{i}. {l['tipe']}": l["parameter"] for i, l in enumerate(ly, 1)},
                                          "Layer", "Jumlah parameter"), use_container_width=True)
                besar = max(ly, key=lambda l: l["parameter"])
                st.caption(f"Menunjukkan jumlah parameter yang dipelajari tiap layer. Layer terbesar adalah {besar['tipe']} "
                           f"({besar['parameter']:,} parameter, {100 * besar['parameter'] / total:.0f}% dari total). "
                           "Dropout tidak punya parameter karena hanya mematikan sebagian neuron secara acak saat pelatihan. "
                           "Rumus jumlah parameter: Conv1D = (kernel x kanal masukan + 1) x filter; "
                           "LSTM = 4 x unit x (masukan + unit + 1); Dense = (masukan + 1) x unit.")
        if "final_ga_pso_nn" in arsi and "baseline_h6" in arsi:
            a, b = arsi["final_ga_pso_nn"]["total_parameter"], arsi["baseline_h6"]["total_parameter"]
            st.info(f"Model final memakai {a:,} parameter, {100 * (1 - a / b):.0f}% lebih sedikit daripada baseline ({b:,}). "
                    "Pengurangan ini datang dari GA (kolom masukan 29 menjadi 7) dan PSO (jumlah filter, kernel, dan unit LSTM).")
    if cmp:
        st.subheader("Konfigurasi dan ukuran model")
        st.dataframe(pd.DataFrame(cmp)[["model", "n_fitur", "hyperparameter", "parameter_NN", "waktu_train_s"]],
                     use_container_width=True)
    hist = jload("final_histories.json")
    if hist:
        st.subheader("Kurva pelatihan model final")
        choice = st.selectbox("Model", list(hist))
        h = hist[choice]
        st.altair_chart(line_chart({"train": h["loss"], "validation": h["val_loss"]}, "Loss (MSE ter-scale)", "Epoch"),
                        use_container_width=True)
        st.caption("Menunjukkan loss (MSE pada data ter-scale) pada data latih dan validasi tiap epoch. Kedua garis yang turun "
                   "berarti model belajar. Jika garis validasi mulai naik sementara garis latih terus turun, model mulai overfitting, "
                   "dan early stopping mengembalikan bobot epoch dengan validation loss terbaik.")
    else:
        missing("models/final_histories.json belum ada.")
    if sel:
        st.markdown("**Fitur model final (GA):** " + ", ".join(sel["columns"]))
    img = M / "baseline_h6_actual_vs_pred.png"
    if img.exists():
        st.subheader("Aktual vs prediksi (baseline)")
        st.image(str(img))
        st.caption(
            "Garis hitam adalah PM2.5 sebenarnya, garis oranye prediksi CNN-LSTM 6 jam ke depan, "
            "dan garis abu-abu putus-putus adalah persistence, yaitu prediksi yang hanya menyalin "
            "nilai PM2.5 saat ini. Karena itu garis persistence tampak tertinggal sekitar 6 jam "
            "dari garis aktual. CNN-LSTM mengikuti pola naik-turun dengan lebih baik, tetapi puncak "
            "polusi masih diprediksi lebih rendah dari nilai sebenarnya dan lonjakan sesaat tidak "
            "tertangkap. Pada seluruh data uji (12 stasiun), RMSE CNN-LSTM 62,59 dan persistence "
            "66,01 \u00b5g/m\u00b3; pada 14 hari yang ditampilkan masing-masing 24,92 dan 29,26. "
            "Celah pada kurva menunjukkan jam yang datanya tidak teramati, sehingga tidak dihitung "
            "dalam evaluasi. Kurva berasal dari satu kali pelatihan baseline (seed 42), sedangkan "
            "angka rata-rata 3 seed ada di halaman Model Comparison."
        )
        zoom = M / "baseline_h6_zoom.png"
        if zoom.exists():
            st.markdown("**Zoom 72 jam di sekitar puncak**")
            st.image(str(zoom))
            st.caption(
                "Pada kenaikan tajam, persistence baru ikut naik sekitar 6 jam setelah nilai "
                "aktual naik, sedangkan CNN-LSTM mulai naik lebih awal."
            )

# ============================================================ Fuzzy
elif page == "Fuzzy Inference":
    st.title("Fuzzy Inference System (Mamdani)")
    st.markdown("Fuzzy mengubah **prediksi PM2.5**, **tren 6 jam**, dan **kecepatan angin** menjadi skor peringatan 0-100. "
                "AND = min, implikasi = min, agregasi = max, defuzzifikasi = centroid. "
                "Fuzzy dinilai dari konsistensi aturan dan skenario, bukan dari akurasi prediksi.")
    st.subheader("Masukan simulasi")
    c1, c2, c3 = st.columns(3)
    pm = c1.slider("PM2.5 prediksi (ug/m3)", 0, 500, 110)
    tr = c2.slider("Tren (prediksi - saat ini)", -300, 300, 40)
    wd = c3.slider("Angin (m/s)", 0.0, 12.0, 1.0, 0.1)
    res = fuzzy.infer(pm, tr, wd)
    st.subheader("Fungsi keanggotaan")
    st.caption("Garis merah putus-putus = nilai masukan di atas. Derajat keanggotaan pada garis itulah yang memicu aturan.")
    import altair as alt
    cols = st.columns(2)
    xin = {"pm25": pm, "trend": tr, "wind": wd, "alert": res["skor"]}
    for i, var in enumerate(["pm25", "trend", "wind", "alert"]):
        x, cv = fuzzy.curves(var)
        d = pd.DataFrame([{"x": float(a), "himpunan": k, "mu": float(b)} for k, y in cv.items() for a, b in zip(x, y)])
        ch = alt.Chart(d).mark_line().encode(x=alt.X("x:Q", title=fuzzy.VARIABLES[var]["label"]),
                                             y=alt.Y("mu:Q", title="Keanggotaan"),
                                             color=alt.Color("himpunan:N", title=None)).properties(height=220)
        rule = alt.Chart(pd.DataFrame({"x": [float(xin[var])]})).mark_rule(color="red", strokeDash=[5, 4]).encode(x="x:Q")
        cols[i % 2].altair_chart(ch + rule, use_container_width=True)
        if var != "alert":
            mu = fuzzy.membership(var, xin[var])
            cols[i % 2].caption("Keanggotaan: " + ", ".join(f"{k} {v:.2f}" for k, v in mu.items() if v > 0))
    with st.expander("Dasar bentuk dan batas fungsi keanggotaan, serta referensi", expanded=False):
        st.markdown(
            "**1. Metode.** Sistem memakai inferensi fuzzy tipe Mamdani, yaitu aturan IF-THEN berbahasa sehari-hari yang "
            "keluarannya juga berupa himpunan fuzzy, lalu diubah menjadi satu skor lewat defuzzifikasi centroid "
            "(Mamdani & Assilian, 1975). Konsep derajat keanggotaan 0 sampai 1 berasal dari teori himpunan fuzzy (Zadeh, 1965).\n\n"
            "**2. Bentuk kurva.** Kategori di ujung (misalnya Baik dan Berbahaya) berbentuk trapesium agar nilai ekstrem tetap "
            "berkeanggotaan penuh. Kategori di tengah berbentuk segitiga atau trapesium yang saling tumpang tindih, sehingga "
            "perpindahan antarkategori terjadi bertahap, bukan melompat di satu angka batas. Bentuk linear dipilih karena sederhana "
            "dan mudah dijelaskan.\n\n"
            "**3. Batas kategori PM2.5.** Lima kategori (Baik, Sedang, Tidak Sehat, Sangat Tidak Sehat, Berbahaya) mengikuti kategori "
            "ISPU Indonesia. Batas atas 150 dan 250 µg/m³ pada fungsi keanggotaan sesuai dengan batas ISPU (150,4 dan 250,4) dan "
            "dengan HJ 633-2012 di Tiongkok (150 dan 250). Berikut pembandingnya:"
        )
        st.dataframe(pd.DataFrame({
            "Kategori": ["Baik", "Sedang", "Tidak Sehat", "Sangat Tidak Sehat", "Berbahaya"],
            "ISPU Indonesia (µg/m³)": ["0 - 15,5", "15,6 - 55,4", "55,5 - 150,4", "150,5 - 250,4", "> 250,4"],
            "HJ 633-2012 Tiongkok, 24 jam (µg/m³)": ["0 - 35", "35 - 75", "75 - 150 (gabungan tingkat 75-115 dan 115-150)", "150 - 250", "> 250"],
        }), use_container_width=True, hide_index=True)
        st.markdown(
            "HJ 633-2012 relevan karena data berasal dari Beijing periode 2013 sampai 2017. Standar itu sudah digantikan HJ 633-2026 "
            "yang berlaku sejak 1 Maret 2026 dengan batas PM2.5 yang disesuaikan, tetapi data tugas ini dinilai dengan standar yang "
            "berlaku pada masanya.\n\n"
            "**4. Bagian yang merupakan keputusan perancang (bukan dari standar).** Batas kecepatan angin (Tenang dan Berangin), "
            "rentang tren (Turun, Stabil, Naik), pembagian skor peringatan 0 sampai 100, dan aturan naik atau turun satu tingkat. "
            "Titik-titik ini ditetapkan berdasarkan penalaran domain (angin tenang dan tren naik membuat polutan menumpuk) dan "
            "diperiksa lewat validasi di bagian bawah halaman ini. Jika diinginkan, titik ini dapat disetel ulang dengan data lapangan.\n\n"
            "**Daftar pustaka**\n"
            "- Mamdani, E.H., & Assilian, S. (1975). An experiment in linguistic synthesis with a fuzzy logic controller. "
            "*International Journal of Man-Machine Studies*, 7(1), 1-13. https://doi.org/10.1016/S0020-7373(75)80002-2\n"
            "- Zadeh, L.A. (1965). Fuzzy sets. *Information and Control*, 8(3), 338-353.\n"
            "- Kementerian Lingkungan Hidup dan Kehutanan RI. (2020). *Peraturan Menteri LHK Nomor P.14/MENLHK/SETJEN/KUM.1/7/2020 "
            "tentang Indeks Standar Pencemar Udara*.\n"
            "- Badan Meteorologi, Klimatologi, dan Geofisika. (2022). *Peraturan BMKG Nomor 8 Tahun 2022 tentang Penyediaan dan "
            "Penyebaran Informasi Kualitas Udara* (rentang konsentrasi PM2.5 per kategori).\n"
            "- Kementerian Perlindungan Lingkungan Tiongkok. (2012). *HJ 633-2012: Technical Regulation on Ambient Air Quality Index (on trial)*."
        )
    st.subheader(f"Basis aturan ({len(fuzzy.RULES)} aturan)")
    st.caption("Dasar = kategori PM2.5. Naik dan tenang menaikkan satu tingkat (polutan menumpuk); turun dan berangin "
               "menurunkan satu tingkat (polutan tersebar); kategori Berbahaya selalu Bahaya.")
    st.dataframe(pd.DataFrame([{"No": i, "PM2.5": a, "Tren": b, "Angin": c, "Maka": o}
                               for i, (a, b, c, o) in enumerate(fuzzy.RULES, 1)]),
                 use_container_width=True, hide_index=True)
    st.subheader("Hasil inferensi")
    st.metric("Keputusan", f"{LABEL_ICON[res['label']]} {res['label']}")
    st.caption(f"Skor peringatan {res['skor']:.1f} / 100 (skala tingkat peringatan, bukan persen akurasi)")
    st.write(fuzzy.explain(res))
    st.dataframe(pd.DataFrame(res["aturan_aktif"]), use_container_width=True, hide_index=True)
    st.markdown("**Agregasi keluaran dan defuzzifikasi (centroid)**")
    try:
        xo, cvo = fuzzy.curves("alert")
        aktif = pd.DataFrame(res["aturan_aktif"])
        kuat = aktif.groupby("maka")["kekuatan"].max().to_dict() if len(aktif) else {}
        pen, pot = [], []
        for nama, ys in cvo.items():
            for a, b in zip(xo, ys):
                pen.append({"skor": float(a), "himpunan": nama, "mu": float(b)})
                if kuat.get(nama, 0) > 0:
                    pot.append({"skor": float(a), "himpunan": nama, "mu": min(float(b), float(kuat[nama]))})
        yax = alt.Axis(values=[0, 0.2, 0.4, 0.6, 0.8, 1.0], title="Derajat keanggotaan")
        ysc = alt.Scale(domain=[0, 1])
        dasar = alt.Chart(pd.DataFrame(pen)).mark_line(opacity=0.35, strokeDash=[4, 3]).encode(
            x=alt.X("skor:Q", title="Skor peringatan (0-100)", scale=alt.Scale(domain=[0, 100])),
            y=alt.Y("mu:Q", axis=yax, scale=ysc), color=alt.Color("himpunan:N", title="Himpunan keluaran"))
        layers = [dasar]
        if pot:
            layers.append(alt.Chart(pd.DataFrame(pot)).mark_area(opacity=0.45).encode(
                x="skor:Q", y=alt.Y("mu:Q", scale=ysc), color="himpunan:N"))
        agg = pd.DataFrame({"skor": [float(v) for v in res["z"]], "agregasi": [float(v) for v in res["agregasi"]]})
        layers.append(alt.Chart(agg).mark_line(color="white", strokeWidth=2.5).encode(
            x="skor:Q", y=alt.Y("agregasi:Q", scale=ysc)))
        cx = pd.DataFrame({"skor": [float(res["skor"])], "teks": [f"centroid = {res['skor']:.1f}"]})
        layers.append(alt.Chart(cx).mark_rule(color="red", strokeWidth=2).encode(x="skor:Q"))
        layers.append(alt.Chart(cx).mark_text(color="red", align="left", dx=5, dy=-4, baseline="bottom", fontSize=13)
                      .encode(x="skor:Q", y=alt.value(12), text="teks:N"))
        st.altair_chart(alt.layer(*layers).properties(height=260), use_container_width=True)
    except Exception:
        agg = pd.DataFrame({"skor": res["z"], "agregasi": res["agregasi"]})
        st.altair_chart(alt.Chart(agg).mark_area(opacity=0.4).encode(x="skor:Q", y="agregasi:Q").properties(height=180)
                        + alt.Chart(pd.DataFrame({"skor": [res["skor"]]})).mark_rule(color="red").encode(x="skor:Q"),
                        use_container_width=True)
    st.caption("Cara membaca: garis putus-putus adalah bentuk penuh tiap himpunan keluaran. Bagian berwarna adalah himpunan yang "
               "dipotong setinggi kekuatan aturan yang aktif (implikasi min). Garis putih adalah gabungan semua potongan "
               "(agregasi max). Garis merah adalah titik berat (centroid) dari area putih, dan itulah skor peringatan akhir.")
    st.subheader("Validasi sistem fuzzy")
    rep = fuzzy.validation_report()
    v1, v2, v3, v4 = st.columns(4)
    v1.metric("Aturan lengkap", f"{rep['basis_aturan']['jumlah_aturan']} / {rep['basis_aturan']['aturan_diharapkan']}")
    v2.metric("Aturan bentrok", rep["basis_aturan"]["aturan_bentrok"])
    v3.metric("Pelanggaran monotonik", sum(rep["konsistensi"]["pelanggaran"].values()),
              help=f"Toleransi {rep['konsistensi']['toleransi']} poin skor (artefak centroid).")
    v4.metric("Skenario sesuai", f"{rep['skenario_sesuai']} / {rep['skenario_total']}")
    st.dataframe(pd.DataFrame(rep["skenario"]), use_container_width=True, hide_index=True)
    st.caption("Batas kategori PM2.5 mengikuti kategori ISPU dan HJ 633-2012 (lihat kotak rujukan di atas). "
               "Titik batas angin, tren, dan skor adalah keputusan perancang, sehingga validasi ini menilai konsistensi aturan, "
               "bukan akurasi terhadap kondisi lapangan.")

# ============================================================ Prediction / Simulation
elif page == "Prediction / Simulation":
    st.title("Prediction / Simulation")
    st.markdown(f"Masukkan **{config.WINDOW} jam** data terakhir. Sistem memvalidasi, memprediksi PM2.5 +{config.HORIZON} jam "
                "dengan model GA+PSO+NN, lalu memberi keputusan fuzzy.")
    mode = st.radio("Sumber data", ["Contoh dari periode test", "Isi manual (satu nilai per variabel)", "Unggah CSV"],
                    horizontal=True)
    win, actual = None, None
    if mode.startswith("Contoh"):
        if not SAMPLE.exists():
            missing("app_data/sample_windows.csv belum ada. Jalankan `python scripts/make_dashboard_data.py`.")
        else:
            sd = pd.read_csv(SAMPLE)
            label = st.selectbox("Kondisi", list(dict.fromkeys(sd["label"])))
            g = sd[sd["label"] == label]
            win, actual = g.drop(columns=["window_id", "label", "station", "aktual_plus6"]), float(g["aktual_plus6"].iloc[0])
            st.caption(f"Stasiun {g['station'].iloc[0]}, {g['datetime'].iloc[0]} s.d. {g['datetime'].iloc[-1]}")
    elif mode.startswith("Isi"):
        c = st.columns(5)
        v = {"PM2.5": c[0].number_input("PM2.5 (ug/m3)", 0.0, 1000.0, 80.0),
             "PRES": c[1].number_input("PRES (hPa)", 900.0, 1100.0, 1012.0),
             "DEWP": c[2].number_input("DEWP (C)", -50.0, 40.0, 2.0),
             "RAIN": c[3].number_input("RAIN (mm)", 0.0, 100.0, 0.0),
             "WSPM": c[4].number_input("WSPM (m/s)", 0.0, 40.0, 1.5)}
        hr = st.slider("Jam terakhir (0-23)", 0, 23, 12)
        st.caption("Nilai yang sama dipakai untuk seluruh 24 jam (simulasi kondisi stabil).")
        win = pd.DataFrame({"hour": [(hr - 23 + i) % 24 for i in range(24)], **{k: [x] * 24 for k, x in v.items()}})
    else:
        up = st.file_uploader("CSV 24 baris: kolom PM2.5, PRES, DEWP, RAIN, WSPM, dan datetime atau hour", type="csv")
        if up is not None:
            try:
                win = pd.read_csv(up)
            except Exception as e:  # noqa: BLE001
                st.error(f"CSV tidak bisa dibaca: {e}")
    if win is not None:
        st.dataframe(win.tail(6), use_container_width=True, hide_index=True)
        if st.button("Prediksi", type="primary"):
            try:
                inference.validate_window(win)
                out = inference.run_pipeline(win, model=get_model())
            except inference.InputError as e:
                st.error(f"Masukan tidak valid: {e}")
            except ModuleNotFoundError as e:
                st.error(f"Pustaka belum terpasang ({e.name}). Pasang tensorflow lalu coba lagi.")
            except Exception as e:  # noqa: BLE001
                st.error(f"Prediksi gagal: {e}")
            else:
                f = out["fuzzy"]
                a, b, c = st.columns(3)
                a.metric("PM2.5 saat ini", f"{out['pm25_terakhir']:.1f}")
                b.metric(f"Prediksi +{config.HORIZON} jam", f"{out['prediksi_pm25']:.1f}",
                         f"{out['prediksi_pm25'] - out['pm25_terakhir']:+.1f}")
                c.metric("Keputusan fuzzy", f"{LABEL_ICON[f['label']]} {f['label']}")
                c.caption(f"Skor peringatan {f['skor']:.1f} / 100 (bukan persen akurasi)")
                if actual is not None:
                    st.metric("Nilai aktual +6 jam (data test)", f"{actual:.1f}")
                    st.caption(f"Selisih prediksi - aktual: {out['prediksi_pm25'] - actual:+.1f} ug/m3 (satu contoh, bukan ukuran akurasi model)")
                import altair as alt
                hist = pd.DataFrame({"jam": range(-23, 1), "pm25": win["PM2.5"].to_numpy(), "seri": "Riwayat 24 jam"})
                pts = [{"jam": config.HORIZON, "pm25": out["prediksi_pm25"], "seri": "Prediksi"}]
                if actual is not None:
                    pts.append({"jam": config.HORIZON, "pm25": actual, "seri": "Aktual"})
                pts = pd.DataFrame(pts)
                enc = dict(x=alt.X("jam:Q", title="Jam relatif terhadap jam terakhir (0)"),
                           y=alt.Y("pm25:Q", title="PM2.5 (ug/m3)", scale=alt.Scale(zero=False)),
                           color=alt.Color("seri:N", title=None))
                st.altair_chart(alt.Chart(hist).mark_line().encode(**enc)
                                + alt.Chart(pts).mark_point(size=160, filled=True).encode(**enc),
                                use_container_width=True)
                st.caption("Garis adalah riwayat PM2.5 24 jam terakhir. Titik adalah prediksi model untuk 6 jam setelah jam terakhir "
                           "(dan nilai aktualnya bila memakai contoh dari data test). Makin dekat kedua titik, makin baik prediksinya "
                           "untuk contoh ini; satu contoh belum mewakili akurasi model keseluruhan.")
                st.write(out["penjelasan"])
                st.dataframe(pd.DataFrame(f["aturan_aktif"]), use_container_width=True, hide_index=True)
    st.caption("Model final dilatih satu kali dengan seed tetap. Prediksi adalah estimasi, bukan peringatan resmi.")

# ============================================================ Model Comparison
elif page == "Model Comparison":
    st.title("Perbandingan Model")
    cmp = jload("model_comparison.json")
    if not cmp:
        missing("models/model_comparison.json belum ada (dibuat oleh notebooks/04_perbandingan.ipynb).")
    else:
        d = pd.DataFrame(cmp)
        st.markdown("Rata-rata ± simpangan baku dari 3 seed pelatihan ulang penuh, fitness murah tidak dipakai di sini.")
        st.dataframe(d, use_container_width=True, hide_index=True)
        d["rmse"] = d["test_RMSE"].str.split("±").str[0].astype(float)
        a, b = st.columns(2)
        a.subheader("RMSE test (lebih kecil lebih baik)")
        a.altair_chart(bar_chart(dict(zip(d["model"], d["rmse"])), "Model", "RMSE (ug/m3)"), use_container_width=True)
        b.subheader("Jumlah parameter NN")
        b.altair_chart(bar_chart(dict(zip(d["model"], d["parameter_NN"])), "Model", "Parameter"), use_container_width=True)
        base = int(d.loc[d["model"] == "Baseline NN", "parameter_NN"].iloc[0])
        red = {r.model: round(100 * (1 - r.parameter_NN / base)) for r in d.itertuples() if r.model != "Baseline NN"}
        st.info("Keempat model setara secara statistik: selisih RMSE test lebih kecil dari simpangan antar seed. "
                "Manfaat GA dan PSO ada pada ukuran model: pengurangan parameter terhadap baseline "
                + ", ".join(f"{k} {v}%" for k, v in red.items()) + ".")
    hist = jload("baseline_h6_results.json")
    if cmp:
        st.caption("Grafik kiri menunjukkan RMSE data uji tiap model, makin pendek makin baik. Grafik kanan menunjukkan jumlah "
                   "parameter, yaitu ukuran model. Kedua grafik dibaca bersama: akurasinya setara, tetapi ukurannya berbeda.")
    with st.expander("Kenapa nilai uji lebih tinggi daripada validasi?", expanded=True):
        st.markdown(
            "Nilai RMSE pada data uji memang lebih besar daripada data validasi. Ini **bukan tanda model rusak atau overfitting**, "
            "karena penyebabnya ada pada data, bukan pada model:\n"
            "1. **Pembagian data berdasarkan waktu.** Train, validation, dan test diambil berurutan menurut waktu, tidak diacak. "
            "Periode uji adalah periode yang berbeda dan lebih sulit.\n"
            "2. **Periode uji lebih tercemar dan lebih bervariasi.** RMSE dihitung dalam µg/m³ sehingga ikut membesar ketika kadar PM2.5 "
            "lebih tinggi dan lonjakannya lebih tajam, walaupun kualitas model sama.\n"
            "3. **Pembanding yang adil adalah persistence pada periode yang sama.** Tabel di bawah menunjukkan persistence juga "
            "memburuk dari validasi ke uji. Jika model dan persistence sama-sama naik, kenaikan itu berasal dari periodenya.\n\n"
            "Karena itu model dinilai dari selisihnya terhadap persistence pada data uji, bukan dari perbandingan angka uji dengan validasi."
        )
        ps = jload("pm25_split_stats.json")
        if ps:
            st.markdown("**Bukti dari data (PM2.5 mentah per periode):**")
            st.dataframe(pd.DataFrame([{"Periode": n, "Rentang": f"{ps[k]['mulai'][:10]} s.d. {ps[k]['selesai'][:10]}",
                                        "Jam terukur": f"{ps[k].get('jam_terukur', ps[k]['baris']):,}",
                                        "Rata-rata (µg/m³)": ps[k]["pm25_rata2"], "Varians": ps[k]["pm25_varians"],
                                        "Simpangan baku": ps[k]["pm25_simpangan_baku"]}
                                       for k, n in [("train", "Train"), ("val", "Validation"), ("test", "Test")]]),
                         use_container_width=True, hide_index=True)
            st.caption("Dihitung dari data mentah (bukan data yang sudah di-scaling), hanya pada jam yang benar-benar terukur. "
                       "Jumlah baris tiap periode adalah jumlah jam dikali 12 stasiun.")
            rv, rr = ps.get("rasio_varians_test_per_val"), ps.get("rasio_rata2_test_per_val")
            if rv and rr:
                arah_r = "lebih tinggi" if rr > 1 else "lebih rendah"
                arah_v = "lebih besar" if rv > 1 else "lebih kecil"
                st.caption(f"Rata-rata PM2.5 periode uji {rr:.2f} kali periode validasi ({arah_r}), dan variansnya {rv:.2f} kali "
                           f"({arah_v}). Angka ini dihitung langsung dari data, jadi penjelasan nomor 2 di atas hanya berlaku "
                           "jika kedua rasio memang di atas 1.")
    if hist:
        st.subheader("Acuan sederhana: persistence")
        st.caption("Persistence memakai PM2.5 jam terakhir sebagai prediksi. Hasil dari satu pelatihan baseline awal.")
        st.dataframe(pd.DataFrame([{"Model": m, "Split": s, **hist[m][s]} for m in ["persistence", "cnn_lstm"]
                                   for s in ["val", "test"]]), use_container_width=True, hide_index=True)
        st.caption("Tabel ini menunjukkan error persistence dan CNN-LSTM pada data validasi (val) dan uji (test). "
                   "Perhatikan bahwa kedua model sama-sama lebih besar errornya pada data uji, dan CNN-LSTM tetap sedikit lebih baik daripada persistence.")

# ============================================================ Tentang dan Batasan
elif page == "Tentang dan Batasan":
    st.title("Tentang dan Batasan")
    st.markdown("""
**Tujuan.** Tugas besar Kecerdasan Buatan: memprakirakan PM2.5 enam jam ke depan di Beijing dan mengubahnya menjadi
tingkat peringatan yang mudah dibaca.

**Metode.** CNN-LSTM, seleksi fitur dengan Genetic Algorithm, optimasi hyperparameter dengan Particle Swarm Optimization,
dan sistem fuzzy Mamdani untuk keputusan.

**Data.** Beijing Multi-Site Air Quality (UCI 501), 12 stasiun, per jam, Maret 2013 sampai Februari 2017.
Pembagian kronologis, scaler dan imputasi hanya memakai data train.

**Batasan yang perlu diketahui**
- Keempat model setara secara statistik (selisih RMSE test lebih kecil dari simpangan antar seed). Manfaat GA dan PSO ada pada model yang lebih kecil.
- Satu model untuk semua stasiun, horizon tetap +6 jam, dan hanya memakai data historis polutan dan cuaca.
- Fuzzy dinilai dari konsistensi aturan dan skenario, bukan dari akurasi prediksi.
- Batas kategori PM2.5 pada fuzzy masih perlu dicocokkan dengan standar rujukan sebelum dipakai di luar tugas ini.
- Prediksi adalah estimasi, **bukan peringatan resmi** kualitas udara.
- Mode "Isi manual" memakai nilai yang sama untuk seluruh 24 jam, hanya untuk simulasi.
""")
    st.markdown("Kode sumber: https://github.com/hadriandaffagaming1122334455-crypto/tubes-kb-kel10")
