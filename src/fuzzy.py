"""Sistem inferensi fuzzy (Mamdani) untuk keputusan peringatan PM2.5.

Input  : pm25  = PM2.5 prediksi +6 jam (ug/m3)
         trend = prediksi dikurangi PM2.5 jam terakhir (ug/m3, > 0 berarti naik)
         wind  = kecepatan angin jam terakhir (WSPM, m/s)
Output : skor peringatan 0-100, lalu label Aman / Waspada / Siaga / Bahaya.

Metode : fuzzifikasi dengan fungsi keanggotaan trapesium, AND = min, implikasi = min (clipping),
         agregasi = max, defuzzifikasi = centroid. Ditulis dengan numpy supaya tidak menambah
         dependensi.

Keputusan fuzzy adalah lapisan interpretasi atas keluaran NN. Fuzzy tidak dimaksudkan menaikkan
akurasi prediksi, dan kualitasnya dinilai dari konsistensi aturan dan skenario, bukan dari RMSE.

Batas kategori PM2.5 (PM_BREAKPOINTS) mengacu pada kategori kualitas udara harian: 35 dan 75 ug/m3
sesuai batas baku mutu GB 3095-2012 (kelas 1 dan 2), 150 dan 250 ug/m3 sesuai kategori AQI
(HJ 633-2012). Nilai 150 dan 250 perlu dicek ulang ke dokumen aslinya sebelum laporan final.
"""
import numpy as np

PM_BREAKPOINTS = (35, 75, 150, 250)  # hanya dokumentasi; bentuk himpunan ada di VARIABLES

# Himpunan fuzzy trapesium (a, b, c, d): naik a->b, datar b->c, turun c->d.
# Himpunan input membentuk partisi (jumlah keanggotaan = 1) sehingga setiap input memicu aturan.
VARIABLES = {
    "pm25": {
        "label": "PM2.5 prediksi +6 jam (ug/m3)", "range": (0.0, 500.0),
        "sets": {
            "Baik": (0, 0, 30, 40),
            "Sedang": (30, 40, 70, 80),
            "Tidak Sehat": (70, 80, 140, 160),
            "Sangat Tidak Sehat": (140, 160, 240, 260),
            "Berbahaya": (240, 260, 500, 500),
        },
    },
    "trend": {
        "label": "Tren 6 jam: prediksi - PM2.5 saat ini (ug/m3)", "range": (-300.0, 300.0),
        "sets": {
            "Turun": (-300, -300, -40, -10),
            "Stabil": (-40, -10, 10, 40),
            "Naik": (10, 40, 300, 300),
        },
    },
    "wind": {
        "label": "Kecepatan angin jam terakhir (m/s)", "range": (0.0, 12.0),
        "sets": {
            "Tenang": (0, 0, 1.0, 2.5),
            "Berangin": (1.0, 2.5, 12, 12),
        },
    },
    "alert": {
        "label": "Skor peringatan (0-100)", "range": (0.0, 100.0),
        "sets": {
            "Aman": (0, 0, 15, 30),
            "Waspada": (20, 38, 42, 60),
            "Siaga": (40, 58, 62, 80),
            "Bahaya": (65, 85, 100, 100),
        },
    },
}

ALERT_ORDER = ["Aman", "Waspada", "Siaga", "Bahaya"]
PM_BASE = {"Baik": 0, "Sedang": 1, "Tidak Sehat": 2, "Sangat Tidak Sehat": 3, "Berbahaya": 3}


def trapmf(x, a, b, c, d):
    """Fungsi keanggotaan trapesium (bahu kiri bila a == b, bahu kanan bila c == d)."""
    x = np.asarray(x, dtype=float)
    up = np.ones_like(x) if b <= a else np.clip((x - a) / (b - a), 0.0, 1.0)
    down = np.ones_like(x) if d <= c else np.clip((d - x) / (d - c), 0.0, 1.0)
    return np.minimum(up, down)


def rule_level(pm, trend, wind):
    """Tingkat peringatan (0 Aman ... 3 Bahaya) untuk satu kombinasi himpunan.

    Dasar = kategori PM2.5. Penyesuaian satu tingkat: naik dan tenang (polutan menumpuk) menaikkan,
    turun dan berangin (polutan tersebar) menurunkan. Kategori Berbahaya selalu Bahaya.
    """
    if pm == "Berbahaya":
        return 3
    lv = PM_BASE[pm]
    if trend == "Naik" and wind == "Tenang":
        lv += 1
    elif trend == "Turun" and wind == "Berangin":
        lv -= 1
    return int(min(max(lv, 0), 3))


def build_rules():
    """Basis aturan lengkap 5 x 3 x 2 = 30 aturan: (pm, trend, wind, keluaran)."""
    rules = []
    for pm in VARIABLES["pm25"]["sets"]:
        for tr in VARIABLES["trend"]["sets"]:
            for wd in VARIABLES["wind"]["sets"]:
                rules.append((pm, tr, wd, ALERT_ORDER[rule_level(pm, tr, wd)]))
    return rules


RULES = build_rules()
_Z = np.linspace(*VARIABLES["alert"]["range"], 1001)
_OUT_MF = {k: trapmf(_Z, *p) for k, p in VARIABLES["alert"]["sets"].items()}


def membership(var, x):
    """Derajat keanggotaan x pada setiap himpunan variabel var (x dipotong ke semesta)."""
    lo, hi = VARIABLES[var]["range"]
    x = float(np.clip(x, lo, hi))
    return {k: float(trapmf(x, *p)) for k, p in VARIABLES[var]["sets"].items()}


def curves(var, n=501):
    """Kurva keanggotaan untuk plot: (x, {himpunan: y})."""
    lo, hi = VARIABLES[var]["range"]
    x = np.linspace(lo, hi, n)
    return x, {k: trapmf(x, *p) for k, p in VARIABLES[var]["sets"].items()}


def label_from_score(score):
    """Label keluaran = himpunan dengan keanggotaan terbesar pada skor (seri: tingkat lebih tinggi)."""
    best, best_mu = ALERT_ORDER[0], -1.0
    for k in ALERT_ORDER:
        m = float(trapmf(score, *VARIABLES["alert"]["sets"][k]))
        if m >= best_mu:
            best, best_mu = k, m
    return best


def infer(pm25, trend, wind):
    """Inferensi Mamdani. Mengembalikan skor, label, keanggotaan input, aturan aktif, dan kurva agregasi."""
    mu = {"pm25": membership("pm25", pm25), "trend": membership("trend", trend),
          "wind": membership("wind", wind)}
    agg = np.zeros_like(_Z)
    fired = []
    for i, (pm, tr, wd, out) in enumerate(RULES, start=1):
        w = min(mu["pm25"][pm], mu["trend"][tr], mu["wind"][wd])
        if w > 1e-9:
            agg = np.maximum(agg, np.minimum(w, _OUT_MF[out]))
            fired.append({"no": i, "jika": f"PM2.5 {pm} DAN tren {tr} DAN angin {wd}",
                          "maka": out, "kekuatan": round(w, 4)})
    area = float(agg.sum())
    score = float((_Z * agg).sum() / area) if area > 0 else 0.0
    fired.sort(key=lambda r: -r["kekuatan"])
    return {"skor": round(score, 2), "label": label_from_score(score), "keanggotaan": mu,
            "aturan_aktif": fired, "z": _Z, "agregasi": agg,
            "input": {"pm25": float(pm25), "trend": float(trend), "wind": float(wind)}}


def explain(res):
    """Penjelasan keputusan dalam bahasa Indonesia."""
    mu = res["keanggotaan"]
    dom = {v: max(m, key=m.get) for v, m in mu.items()}
    x = res["input"]
    top = res["aturan_aktif"][0] if res["aturan_aktif"] else None
    teks = (f"PM2.5 diprakirakan {x['pm25']:.1f} ug/m3 (paling sesuai kategori {dom['pm25']}), "
            f"tren 6 jam {x['trend']:+.1f} ug/m3 ({dom['trend']}), angin {x['wind']:.1f} m/s ({dom['wind']}). "
            f"Skor peringatan {res['skor']:.1f} dari 100, sehingga keputusan: {res['label']}.")
    if top:
        teks += f" Aturan paling kuat: JIKA {top['jika']} MAKA {top['maka']} (kekuatan {top['kekuatan']:.2f})."
    return teks


# ----------------------------------------------------------------- validasi
def check_rule_base():
    """Kelengkapan dan konflik basis aturan."""
    keys = [(a, b, c) for a, b, c, _ in RULES]
    expected = (len(VARIABLES["pm25"]["sets"]) * len(VARIABLES["trend"]["sets"])
                * len(VARIABLES["wind"]["sets"]))
    conflict = len(keys) - len(set(keys))
    return {"jumlah_aturan": len(RULES), "aturan_diharapkan": expected,
            "lengkap": len(RULES) == expected, "aturan_bentrok": conflict}


def check_consistency(n=41, tol=2.0):
    """Uji monotonik pada grid: skor tidak turun saat PM2.5 atau tren naik, tidak naik saat angin naik.

    tol = toleransi pelanggaran (poin skor) akibat pembulatan centroid.
    """
    pms = np.linspace(0, 500, n)
    trs = np.linspace(-300, 300, n)
    wds = np.linspace(0, 12, n)
    ref_pm, ref_tr, ref_wd = [0, 40, 120, 300], [-100, 0, 100], [0.5, 2.0, 6.0]
    viol = {"pm25": 0, "trend": 0, "wind": 0}
    worst = {"pm25": 0.0, "trend": 0.0, "wind": 0.0}
    checks = {"pm25": 0, "trend": 0, "wind": 0}

    def scan(var, xs, fixed_list, make, sign):
        for fixed in fixed_list:
            prev = None
            for x in xs:
                s = infer(*make(x, *fixed))["skor"]
                if prev is not None:
                    checks[var] += 1
                    d = sign * (prev - s)  # > 0 berarti melanggar
                    if d > tol:
                        viol[var] += 1
                        worst[var] = max(worst[var], d)
                prev = s

    scan("pm25", pms, [(t, w) for t in ref_tr for w in ref_wd], lambda x, t, w: (x, t, w), +1)
    scan("trend", trs, [(p, w) for p in ref_pm for w in ref_wd], lambda x, p, w: (p, x, w), +1)
    scan("wind", wds, [(p, t) for p in ref_pm for t in ref_tr], lambda x, p, t: (p, t, x), -1)
    return {"toleransi": tol, "pengecekan": checks, "pelanggaran": viol,
            "pelanggaran_terbesar": {k: round(v, 3) for k, v in worst.items()}}


def check_coverage(n=31):
    """Setiap kombinasi input pada grid harus memicu minimal satu aturan."""
    uncovered = 0
    total = 0
    for p in np.linspace(0, 500, n):
        for t in np.linspace(-300, 300, n):
            for w in np.linspace(0, 12, 13):
                total += 1
                if not infer(p, t, w)["aturan_aktif"]:
                    uncovered += 1
    return {"titik_diuji": total, "tanpa_aturan_aktif": uncovered}


SCENARIOS = [
    ("Udara bersih, angin sedang", 20, 0, 3.0, ["Aman"]),
    ("Kategori sedang, stabil, berangin", 55, 0, 3.5, ["Waspada"]),
    ("Kategori sedang, turun, berangin kencang", 55, -50, 6.0, ["Aman"]),
    ("Kategori sedang, naik cepat, tenang", 55, 60, 0.5, ["Siaga"]),
    ("Tidak sehat, stabil, berangin", 110, 0, 3.5, ["Siaga"]),
    ("Tidak sehat, naik cepat, tenang", 110, 60, 0.5, ["Bahaya"]),
    ("Sangat tidak sehat, turun, berangin kencang", 200, -60, 6.0, ["Siaga"]),
    ("Berbahaya, stabil", 320, 0, 5.0, ["Bahaya"]),
    ("Ekstrem atas (PM2.5 500, naik 300, tenang)", 500, 300, 0.0, ["Bahaya"]),
    ("Ekstrem bawah (PM2.5 0, turun 300, berangin)", 0, -300, 12.0, ["Aman"]),
    ("Perbatasan Baik/Sedang (PM2.5 35)", 35, 0, 3.0, ["Aman", "Waspada"]),
    ("Perbatasan Sedang/Tidak Sehat (PM2.5 75)", 75, 0, 3.0, ["Waspada", "Siaga"]),
]


def run_scenarios():
    rows = []
    for name, p, t, w, expected in SCENARIOS:
        r = infer(p, t, w)
        rows.append({"skenario": name, "pm25": p, "tren": t, "angin": w, "skor": r["skor"],
                     "keputusan": r["label"], "diharapkan": " atau ".join(expected),
                     "sesuai": r["label"] in expected})
    return rows


def validation_report():
    """Ringkasan seluruh uji validasi (dipakai dashboard dan laporan)."""
    scen = run_scenarios()
    return {"basis_aturan": check_rule_base(), "konsistensi": check_consistency(),
            "cakupan": check_coverage(), "skenario": scen,
            "skenario_sesuai": sum(1 for s in scen if s["sesuai"]), "skenario_total": len(scen)}
