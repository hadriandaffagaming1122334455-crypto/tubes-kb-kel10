"""Particle Swarm Optimization (tanpa library eksternal) untuk hyperparameter CNN-LSTM.

Partikel: posisi x di [0,1]^5, didekode menjadi (filters, kernel_size, lstm_units, dropout, lr).
Update: v = w*v + c1*r1*(pbest - x) + c2*r2*(gbest - x); x = x + v, dengan velocity clamping
dan batas posisi (partikel yang menabrak batas ditahan dan kecepatannya di-nol-kan).
Stopping: maks iterasi atau gbest tidak membaik selama `patience` iterasi.
Cache evaluasi (JSON) per konfigurasi terdekode, aman untuk dilanjutkan jika sesi putus.
"""
import json
import time

import numpy as np

from .ga import _load_cache, _py, _save_cache

# nama -> (min, max, tipe). Tipe: int, float, log (skala log10)
SPACE = {
    "filters": (8, 64, "int"),
    "kernel_size": (2, 7, "int"),
    "lstm_units": (16, 128, "int"),
    "dropout": (0.0, 0.5, "float"),
    "lr": (1e-4, 1e-2, "log"),
}


def space_as_json(space=SPACE):
    return {k: list(v) for k, v in space.items()}


def decode(x, space=SPACE):
    """Posisi ternormalisasi [0,1]^D -> dict hyperparameter (dibulatkan agar cache efektif)."""
    p = {}
    for xi, (name, (lo, hi, kind)) in zip(x, space.items()):
        xi = float(np.clip(xi, 0.0, 1.0))
        if kind == "int":
            p[name] = int(round(lo + xi * (hi - lo)))
        elif kind == "log":
            val = 10 ** (np.log10(lo) + xi * (np.log10(hi) - np.log10(lo)))
            p[name] = float(f"{val:.3g}")
        else:
            p[name] = round(lo + xi * (hi - lo), 2)
    return p


def _key(p):
    return json.dumps(p, sort_keys=True)


def run_pso(fitness_fn, swarm=10, n_iter=10, w=0.729, c1=1.494, c2=1.494, vmax=0.25,
            patience=4, seed=0, cache_path=None, meta=None, verbose=True, space=SPACE):
    """fitness_fn(params: dict) -> dict dengan minimal 'fitness' (kecil = baik)."""
    meta = meta or {}
    rng = np.random.default_rng(seed)
    D = len(space)
    cache = _load_cache(cache_path, meta)
    stats = {"new": 0, "calls": 0}

    def evaluate(p):
        stats["calls"] += 1
        k = _key(p)
        if k not in cache:
            t0 = time.time()
            out = {a: _py(b) for a, b in fitness_fn(dict(p)).items()}
            out["eval_time_s"] = round(time.time() - t0, 1)
            cache[k] = out
            stats["new"] += 1
            if cache_path:
                _save_cache(cache_path, meta, cache)
        return cache[k]["fitness"]

    x = rng.random((swarm, D))
    v = rng.uniform(-vmax, vmax, (swarm, D))
    pbest_x, pbest_f = x.copy(), np.full(swarm, np.inf)
    gbest_x, gbest_f, stall, stopped_by = None, np.inf, 0, "max_iter"
    history, t_start = [], time.time()

    for it in range(n_iter):
        new_before = stats["new"]
        f = np.array([evaluate(decode(xi, space)) for xi in x])
        better = f < pbest_f
        pbest_x[better], pbest_f[better] = x[better], f[better]
        g = int(np.argmin(pbest_f))
        if pbest_f[g] < gbest_f - 1e-9:
            gbest_f, gbest_x, stall = float(pbest_f[g]), pbest_x[g].copy(), 0
        else:
            stall += 1
        history.append({"iter": it + 1, "gbest": gbest_f, "best_iter": float(f.min()),
                        "mean": float(f.mean()), "n_new_evals": stats["new"] - new_before,
                        "elapsed_s": round(time.time() - t_start, 1)})
        if verbose:
            h = history[-1]
            print(f"[PSO seed {seed}] iter {h['iter']:>2}: gbest {h['gbest']:.3f} | best_iter {h['best_iter']:.3f} | "
                  f"mean {h['mean']:.3f} | evaluasi baru {h['n_new_evals']} | {h['elapsed_s']:.0f}s", flush=True)
        if stall >= patience:
            stopped_by = "patience"
            break
        if it == n_iter - 1:
            break
        r1, r2 = rng.random((2, swarm, D))
        v = np.clip(w * v + c1 * r1 * (pbest_x - x) + c2 * r2 * (gbest_x - x), -vmax, vmax)
        x = x + v
        out = (x < 0) | (x > 1)
        x = np.clip(x, 0.0, 1.0)
        v[out] = 0.0

    best_params = decode(gbest_x, space)
    return {
        "seed": seed,
        "params": {"swarm": swarm, "n_iter": n_iter, "w": w, "c1": c1, "c2": c2, "vmax": vmax,
                   "patience": patience},
        "space": space_as_json(space),
        "meta": meta,
        "best_params": best_params,
        "best_fitness": gbest_f,
        "best_info": cache[_key(best_params)],
        "history": history,
        "n_new_evals": stats["new"],
        "n_fitness_calls": stats["calls"],
        "total_time_s": round(time.time() - t_start, 1),
        "stopped_by": stopped_by,
    }
