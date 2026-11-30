"""Definisi gen untuk GA seleksi fitur.

Satu gen = satu kelompok fitur (kolom sin/cos atau one-hot digabung jadi satu gen
supaya tidak terpecah). PM2.5 (riwayat target) selalu dipakai, tidak jadi gen.
Kromosom = vektor biner panjang 14: 1 = kelompok dipakai, 0 = dibuang.
"""
GENE_VARS = ["PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
FIXED = ["PM2.5"]


def gene_groups(feature_cols):
    """Dict urut: nama gen -> daftar kolom fitur."""
    g = {v: [v] for v in GENE_VARS}
    g["wd"] = ["wd_sin", "wd_cos"]
    g["hour"] = ["hour_sin", "hour_cos"]
    g["month"] = ["month_sin", "month_cos"]
    g["station"] = [c for c in feature_cols if c.startswith("st_")]
    return g


def gene_names(feature_cols):
    return list(gene_groups(feature_cols))


def mask_to_columns(mask, feature_cols):
    """Kromosom -> daftar kolom terpilih (urutan asli feature_cols, PM2.5 selalu ada)."""
    groups = gene_groups(feature_cols)
    if len(mask) != len(groups):
        raise ValueError(f"Panjang mask {len(mask)} != jumlah gen {len(groups)}")
    chosen = set(FIXED)
    for bit, name in zip(mask, groups):
        if int(bit):
            chosen.update(groups[name])
    return [c for c in feature_cols if c in chosen]


def columns_to_idx(cols, feature_cols):
    return [feature_cols.index(c) for c in cols]
