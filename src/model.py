"""Model CNN-LSTM, fitness untuk GA (mask fitur) dan PSO (hyperparameter), training penuh."""
import time

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from . import config
from .metrics import regression_metrics

# Konfigurasi baseline (sama dengan baseline M12)
BASELINE_PARAMS = {
    "filters": 32,        # jumlah filter Conv1D
    "kernel_size": 3,
    "lstm_units": 64,
    "dense_units": 32,
    "dropout": 0.2,
    "lr": 1e-3,
}


def build_cnn_lstm(n_feat, window=config.WINDOW, filters=32, kernel_size=3,
                   lstm_units=64, dense_units=32, dropout=0.2, lr=1e-3):
    """Dua Conv1D kausal, satu LSTM, dua Dense. Semua hyperparameter bisa diatur (PSO)."""
    m = keras.Sequential([
        layers.Input((window, n_feat)),
        layers.Conv1D(int(filters), int(kernel_size), padding="causal", activation="relu"),
        layers.Conv1D(int(filters), int(kernel_size), padding="causal", activation="relu"),
        layers.LSTM(int(lstm_units)),
        layers.Dropout(float(dropout)),
        layers.Dense(int(dense_units), activation="relu"),
        layers.Dense(1),
    ])
    m.compile(optimizer=keras.optimizers.Adam(float(lr)), loss="mse")
    return m


def train(model, data, epochs=30, batch_size=512, patience=5, verbose=2):
    """Latih dengan early stopping pada validation. Return history."""
    Xtr, ytr = data["train"]
    Xva, yva = data["val"]
    return model.fit(
        Xtr, ytr, validation_data=(Xva, yva), epochs=epochs, batch_size=batch_size,
        verbose=verbose,
        callbacks=[keras.callbacks.EarlyStopping(patience=patience, restore_best_weights=True)],
    )


def evaluate_config(params, data, mu, sd, train_frac=0.25, epochs=4,
                    batch_size=512, seed=config.SEED, feat_idx=None):
    """Fitness murah: latih di subset train, kembalikan RMSE validation (ug/m3).

    feat_idx: indeks kolom fitur yang dipakai (None = semua). Dipakai GA.
    params: hyperparameter NN (dipakai PSO).
    Anggaran dibuat SAMA untuk GA dan PSO (train_frac, epochs, seed); catat di laporan.
    """
    keras.backend.clear_session()
    np.random.seed(seed)
    tf.random.set_seed(seed)

    Xtr, ytr = data["train"]
    Xva, yva = data["val"]
    rng = np.random.default_rng(seed)  # subset yang sama untuk semua evaluasi
    sub = np.sort(rng.choice(len(Xtr), int(len(Xtr) * train_frac), replace=False))
    Xs, ys = Xtr[sub], ytr[sub]
    if feat_idx is not None:
        feat_idx = list(feat_idx)
        Xs, Xva = Xs[:, :, feat_idx], Xva[:, :, feat_idx]

    p = dict(BASELINE_PARAMS)
    p.update({k: v for k, v in params.items() if k in p})
    model = build_cnn_lstm(Xs.shape[2], Xs.shape[1], **p)
    model.fit(Xs, ys, epochs=epochs, batch_size=batch_size, verbose=0)
    pred = model.predict(Xva, batch_size=1024, verbose=0).ravel()
    return regression_metrics(yva, pred, mu, sd)["RMSE"]


def evaluate_mask(mask, data, mu, sd, feature_cols, lam=2.0, **kw):
    """Fitness GA = RMSE_val + lam * (gen terpilih / total gen). Diminimalkan.

    Hanya memakai train dan validation. Test tidak pernah disentuh.
    """
    from .features import columns_to_idx, mask_to_columns
    cols = mask_to_columns(mask, feature_cols)
    rmse = evaluate_config({}, data, mu, sd, feat_idx=columns_to_idx(cols, feature_cols), **kw)
    k, K = int(np.sum(mask)), len(mask)
    return {"fitness": rmse + lam * k / K, "rmse_val": rmse, "n_genes": k, "n_features": len(cols)}


def fit_full(data, feat_idx, mu, sd, params=None, epochs=30, batch_size=512, patience=5,
             seed=config.SEED, eval_test=False, verbose=0):
    """Training penuh (seluruh train, early stopping) untuk tabel perbandingan model.

    Default hanya menghitung metrik VALIDATION. Test baru dihitung (eval_test=True)
    di evaluasi akhir, setelah semua pilihan model dikunci.
    Return (hasil: dict, model).
    """
    keras.backend.clear_session()
    np.random.seed(seed)
    tf.random.set_seed(seed)
    idx = list(feat_idx)
    Xtr, ytr = data["train"][0][:, :, idx], data["train"][1]
    Xva, yva = data["val"][0][:, :, idx], data["val"][1]

    p = dict(BASELINE_PARAMS)
    p.update(params or {})
    model = build_cnn_lstm(len(idx), Xtr.shape[1], **p)
    t0 = time.time()
    hist = model.fit(
        Xtr, ytr, validation_data=(Xva, yva), epochs=epochs, batch_size=batch_size,
        verbose=verbose,
        callbacks=[keras.callbacks.EarlyStopping(patience=patience, restore_best_weights=True)],
    )
    out = {
        "n_features": len(idx),
        "params": int(model.count_params()),
        "epochs_run": len(hist.history["loss"]),
        "best_epoch": int(np.argmin(hist.history["val_loss"]) + 1),
        "train_time_s": round(time.time() - t0, 1),
        "val": regression_metrics(yva, model.predict(Xva, batch_size=1024, verbose=0).ravel(), mu, sd),
        "history": {k: [float(a) for a in v] for k, v in hist.history.items()},
    }
    if eval_test:
        Xte, yte = data["test"][0][:, :, idx], data["test"][1]
        out["test"] = regression_metrics(yte, model.predict(Xte, batch_size=1024, verbose=0).ravel(), mu, sd)
    return out, model
