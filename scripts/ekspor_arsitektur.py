"""Ekspor struktur layer dan jumlah parameter model ke models/arsitektur_model.json."""
import json
from pathlib import Path

from tensorflow import keras

ROOT = Path(__file__).resolve().parent.parent
M = ROOT / "models"
NAMA = ["baseline_h6", "final_ga_pso_nn"]


def bentuk(layer):
    try:
        s = layer.output.shape
    except Exception:
        try:
            s = layer.output_shape
        except Exception:
            return None
    return [None if x is None else int(x) for x in list(s)]


def detail(layer):
    c = layer.get_config()
    keep = {}
    for k in ("filters", "kernel_size", "strides", "padding", "dilation_rate", "units", "rate",
              "activation", "return_sequences"):
        if k in c:
            v = c[k]
            keep[k] = list(v) if isinstance(v, (list, tuple)) else v
    return keep


hasil = {}
for nama in NAMA:
    p = M / f"{nama}.keras"
    if not p.exists():
        print("Lewati (tidak ada):", p.name)
        continue
    m = keras.models.load_model(p, compile=False)
    print("=====", nama)
    m.summary()
    hasil[nama] = {"total_parameter": int(m.count_params()),
                   "layers": [{"nama": l.name, "tipe": l.__class__.__name__, "output": bentuk(l),
                               "parameter": int(l.count_params()), "detail": detail(l)} for l in m.layers]}
(M / "arsitektur_model.json").write_text(json.dumps(hasil, indent=2, default=str), encoding="utf-8")
print("Tersimpan: models/arsitektur_model.json")
