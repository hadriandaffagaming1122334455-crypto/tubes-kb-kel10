"""Uji tanpa TensorFlow: preprocessing masukan, validasi, fuzzy, dan pipeline dengan model tiruan.
Jalankan: python -m pytest tests -q   (atau python tests/test_pipeline.py)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import fuzzy, inference  # noqa: E402


def window(pm=80.0, wind=1.5):
    return pd.DataFrame({"datetime": pd.date_range("2016-10-01 00:00", periods=24, freq="h"),
                         "PM2.5": pm, "PRES": 1012.0, "DEWP": 2.0, "RAIN": 0.0, "WSPM": wind})


class FakeModel:  # meniru keras: keluaran ter-scale
    def __init__(self, z): self.z = z
    def predict(self, x, verbose=0):
        assert x.shape == (1, 24, 7), x.shape
        return np.array([[self.z]])


def test_input_shape_and_scaling():
    art, cols = inference.load_artifacts()
    x = inference.build_input(window(), art, cols)
    assert x.shape == (1, 24, 7) and np.isfinite(x).all()
    assert abs(x[0, 0, cols.index("PM2.5")] - (80 - art["mu"]["PM2.5"]) / art["sd"]["PM2.5"]) < 1e-4


def test_validation_errors():
    import pytest
    with pytest.raises(inference.InputError): inference.validate_window(window().iloc[:23])
    with pytest.raises(inference.InputError): inference.validate_window(window().drop(columns="WSPM"))
    bad = window(); bad.loc[3, "PM2.5"] = -5
    with pytest.raises(inference.InputError): inference.validate_window(bad)
    nan = window(); nan.loc[0, "PRES"] = np.nan
    with pytest.raises(inference.InputError): inference.validate_window(nan)


def test_pipeline_end_to_end():
    art, _ = inference.load_artifacts()
    z = (200 - art["mu"]["PM2.5"]) / art["sd"]["PM2.5"]
    out = inference.run_pipeline(window(pm=100, wind=0.5), model=FakeModel(z))
    assert abs(out["prediksi_pm25"] - 200) < 1e-3
    assert out["fuzzy"]["label"] in fuzzy.ALERT_ORDER and out["penjelasan"]


def test_negative_prediction_clipped():
    out = inference.run_pipeline(window(), model=FakeModel(-10.0))
    assert out["prediksi_pm25"] == 0.0


def test_fuzzy_validation():
    r = fuzzy.validation_report()
    assert r["basis_aturan"]["lengkap"] and r["basis_aturan"]["aturan_bentrok"] == 0
    assert sum(r["konsistensi"]["pelanggaran"].values()) == 0
    assert r["cakupan"]["tanpa_aturan_aktif"] == 0
    assert r["skenario_sesuai"] == r["skenario_total"]


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            if n == "test_validation_errors":
                try: f()
                except ImportError: print("skip", n); continue
            else: f()
            print("ok", n)
