"""Metrik evaluasi dalam satuan asli (ug/m3) dan baseline persistence."""
import numpy as np


def inverse_pm25(a, mu, sd):
    """Kembalikan PM2.5 ter-scale ke ug/m3."""
    return np.asarray(a) * float(sd["PM2.5"]) + float(mu["PM2.5"])


def regression_metrics(y_true, y_pred, mu, sd):
    """MAE, RMSE, R2 dalam ug/m3. Input masih ter-scale."""
    yt, yp = inverse_pm25(y_true, mu, sd), inverse_pm25(y_pred, mu, sd)
    err = yt - yp
    return {
        "MAE": round(float(np.mean(np.abs(err))), 3),
        "RMSE": round(float(np.sqrt(np.mean(err ** 2))), 3),
        "R2": round(float(1 - np.sum(err ** 2) / np.sum((yt - yt.mean()) ** 2)), 4),
    }


def persistence_prediction(X, feature_cols):
    """Prediksi persistence: PM2.5 jam terakhir window dipakai sebagai prediksi."""
    return X[:, -1, feature_cols.index("PM2.5")]
