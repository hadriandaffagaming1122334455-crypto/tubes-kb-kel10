"""Genetic Algorithm biner (tanpa library eksternal) untuk seleksi fitur.

Komponen: encoding biner, fitness (diminimalkan), seleksi turnamen, uniform crossover,
mutasi bit-flip, elitism, stopping (maks generasi atau tanpa perbaikan `patience` generasi).

Cache: hasil fitness tiap kromosom disimpan ke JSON (checkpoint). Kalau sesi Colab putus,
jalankan ulang dan kromosom yang sudah dihitung tidak dilatih lagi. Cache juga dipakai
bersama antar seed (kromosom sama = fitness sama karena seed training NN tetap).
`meta` menyimpan pengaturan fitness; kalau berubah, cache lama ditolak supaya tidak tercampur.
"""
import json
import time
from pathlib import Path

import numpy as np


def _key(mask):
    return "".join(str(int(b)) for b in mask)


def _py(v):
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def _load_cache(path, meta):
    if path is None or not Path(path).exists():
        return {}
    obj = json.load(open(path))
    if obj.get("meta") != meta:
        raise ValueError(
            f"Pengaturan fitness berbeda dari cache {path}.\n"
            f"cache: {obj.get('meta')}\nsekarang: {meta}\n"
            "Hapus file cache (dan ga_seed*.json lama) kalau memang sengaja mengubahnya.")
    return obj["evals"]


def _save_cache(path, meta, evals):
    tmp = str(path) + ".tmp"
    json.dump({"meta": meta, "evals": evals}, open(tmp, "w"))
    Path(tmp).replace(path)


def _tournament(rng, fit, k):
    cand = rng.choice(len(fit), size=min(k, len(fit)), replace=False)
    return int(cand[np.argmin(fit[cand])])


def run_ga(fitness_fn, n_genes, pop_size=10, n_gen=8, pc=0.8, pm=None, n_elite=2,
           tournament_k=3, patience=3, seed=0, cache_path=None, meta=None, verbose=True):
    """Jalankan GA. fitness_fn(mask: np.ndarray 0/1) -> dict berisi minimal 'fitness' (kecil = baik).

    Return dict (siap di-json): best_mask, best_fitness, best_info, history, n_new_evals, dll.
    """
    meta = meta or {}
    rng = np.random.default_rng(seed)
    pm = 1.0 / n_genes if pm is None else pm
    cache = _load_cache(cache_path, meta)
    stats = {"new": 0, "calls": 0}

    def evaluate(ind):
        stats["calls"] += 1
        k = _key(ind)
        if k not in cache:
            t0 = time.time()
            out = {a: _py(b) for a, b in fitness_fn(np.array(ind, dtype=int)).items()}
            out["eval_time_s"] = round(time.time() - t0, 1)
            cache[k] = out
            stats["new"] += 1
            if cache_path:
                _save_cache(cache_path, meta, cache)
        return cache[k]["fitness"]

    pop = rng.integers(0, 2, size=(pop_size, n_genes))
    best_fit, best_mask, stall, stopped_by = np.inf, None, 0, "max_gen"
    history, t_start = [], time.time()

    for g in range(n_gen):
        new_before = stats["new"]
        fit = np.array([evaluate(ind) for ind in pop])
        order = np.argsort(fit)
        if fit[order[0]] < best_fit - 1e-9:
            best_fit, best_mask, stall = float(fit[order[0]]), pop[order[0]].copy(), 0
        else:
            stall += 1
        history.append({"gen": g + 1, "best": float(fit.min()), "mean": float(fit.mean()),
                        "worst": float(fit.max()), "best_so_far": best_fit,
                        "n_new_evals": stats["new"] - new_before,
                        "elapsed_s": round(time.time() - t_start, 1)})
        if verbose:
            h = history[-1]
            print(f"[seed {seed}] gen {h['gen']:>2}: best {h['best']:.3f} | mean {h['mean']:.3f} | "
                  f"best_so_far {h['best_so_far']:.3f} | evaluasi baru {h['n_new_evals']} | "
                  f"{h['elapsed_s']:.0f}s", flush=True)
        if stall >= patience:
            stopped_by = "patience"
            break
        if g == n_gen - 1:
            break

        nxt = [pop[i].copy() for i in order[:n_elite]]  # elitism
        while len(nxt) < pop_size:
            p1, p2 = pop[_tournament(rng, fit, tournament_k)], pop[_tournament(rng, fit, tournament_k)]
            if rng.random() < pc:  # uniform crossover
                swap = rng.random(n_genes) < 0.5
                c1, c2 = np.where(swap, p2, p1), np.where(swap, p1, p2)
            else:
                c1, c2 = p1.copy(), p2.copy()
            for c in (c1, c2):
                flip = rng.random(n_genes) < pm  # mutasi bit-flip
                nxt.append(np.where(flip, 1 - c, c))
                if len(nxt) >= pop_size:
                    break
        pop = np.array(nxt[:pop_size])

    return {
        "seed": seed,
        "params": {"pop_size": pop_size, "n_gen": n_gen, "pc": pc, "pm": pm, "n_elite": n_elite,
                   "tournament_k": tournament_k, "patience": patience},
        "meta": meta,
        "best_mask": [int(b) for b in best_mask],
        "best_fitness": best_fit,
        "best_info": cache[_key(best_mask)],
        "history": history,
        "n_new_evals": stats["new"],
        "n_fitness_calls": stats["calls"],
        "total_time_s": round(time.time() - t_start, 1),
        "stopped_by": stopped_by,
    }
