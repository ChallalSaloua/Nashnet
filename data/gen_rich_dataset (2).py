#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_rich_dataset.py -- jeux ETIQUETES (equilibres de Nash verifies) pour enrichir le dataset de la Partie II.

  * 20 familles (24 avec --include_heldout), des plus faciles (equilibre pur, dominance) aux plus dures
    (egalites/degeneres, equilibre completement mixte, cycles, beaucoup d'equilibres), poids plus forts sur les
    familles ou le reseau echoue le plus ;
  * tailles tirees UNIFORMEMENT entre --min_size et --max_size (pas de zone oubliee), 30 % de jeux non carres
    dont 10 % tres rectangulaires ;
  * etiquettes : Lemke-Howson + polissage (gen_dataset_ext.py) ; un jeu n'est garde que si au moins un
    equilibre verifie epsilon <= 1e-6 existe ; 95 % -> train, 5 % -> val (les ensembles de TEST ne changent pas).

Fichiers necessaires dans le meme dossier : gen_dataset_ext.py, nash_families.py

    python gen_rich_dataset.py --n_games 12000 --workers 2 --seed 201 --base nashbench_ext.npz --out nashbench_ext_rich.npz
"""
import argparse, time
import numpy as np
from multiprocessing import Pool
import gen_dataset_ext as G
import nash_families as NF

NMAX, K = G.NMAX, G.K


def make_game(idx, seed, lo, hi, heldout):
    rng = np.random.default_rng([seed, idx])
    m = int(rng.integers(lo, hi + 1))
    r = rng.random()
    if r < 0.70:   n = m
    elif r < 0.90: n = int(np.clip(m + rng.integers(-6, 7), lo, hi))
    else:          n = int(rng.integers(max(2, lo // 3), hi + 1))            # tres rectangulaire
    fam, A, B = NF.random_game(rng, m, n, include_heldout=heldout)
    A, B = A[:NMAX, :NMAX], B[:NMAX, :NMAX]
    eqs = G.solve_game(A, B, rng)
    return idx, fam, A, B, eqs


def _worker(a):
    return make_game(*a)


def fit(arr, tail, dtype):
    out = np.zeros((arr.shape[0],) + tuple(tail), dtype)
    sl = tuple(slice(0, min(a, b)) for a, b in zip(arr.shape[1:], tail))
    out[(slice(None),) + sl] = arr[(slice(None),) + sl].astype(dtype)
    return out


def pack(items, names, splits):
    N = len(items)
    d = dict(A=np.zeros((N, NMAX, NMAX), np.float32), B=np.zeros((N, NMAX, NMAX), np.float32),
             m=np.zeros(N, np.int8), n=np.zeros(N, np.int8), family=np.zeros(N, np.int8), split=np.asarray(splits, np.int8),
             eq_x=np.zeros((N, K, NMAX), np.float32), eq_y=np.zeros((N, K, NMAX), np.float32),
             eq_valid=np.zeros((N, K), bool), eq_eps=np.zeros((N, K), np.float32), eq_is_pure=np.zeros((N, K), bool),
             n_eq=np.zeros(N, np.int16), eq_complete=np.zeros(N, bool),
             union_x=np.zeros((N, NMAX), np.float32), union_y=np.zeros((N, NMAX), np.float32),
             supp_union_x=np.zeros((N, NMAX), bool), supp_union_y=np.zeros((N, NMAX), bool))
    for i, (f, A, B, eqs) in enumerate(items):
        m, n = A.shape
        d["A"][i, :m, :n] = A; d["B"][i, :m, :n] = B; d["m"][i], d["n"][i] = m, n; d["family"][i] = names.index(f)
        eqs = sorted(eqs, key=lambda e: -(e[0].max() * e[1].max()))[:K]
        d["n_eq"][i] = len(eqs)
        for q, (x, y, e) in enumerate(eqs):
            d["eq_x"][i, q, :m] = x; d["eq_y"][i, q, :n] = y; d["eq_valid"][i, q] = True; d["eq_eps"][i, q] = e
            d["eq_is_pure"][i, q] = (x.max() > 1 - 1e-6) and (y.max() > 1 - 1e-6)
        d["union_x"][i, :m] = np.mean([e[0] for e in eqs], 0); d["union_y"][i, :n] = np.mean([e[1] for e in eqs], 0)
        d["supp_union_x"][i, :m] = np.any([e[0] > 1e-6 for e in eqs], 0)
        d["supp_union_y"][i, :n] = np.any([e[1] > 1e-6 for e in eqs], 0)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_games", type=int, default=12000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=201, help="CHANGER a chaque nouvelle execution")
    ap.add_argument("--min_size", type=int, default=4)
    ap.add_argument("--max_size", type=int, default=30, help="30 : les tailles 31-50 restent 'jamais vues'")
    ap.add_argument("--include_heldout", action="store_true", help="ajoute traveler, war_attr, dispersion, blotto")
    ap.add_argument("--val_frac", type=float, default=0.05)
    ap.add_argument("--base", type=str, default=None)
    ap.add_argument("--out", type=str, default="nashbench_ext_rich.npz")
    a = ap.parse_args()

    jobs = [(i, a.seed, a.min_size, a.max_size, a.include_heldout) for i in range(a.n_games)]
    items, miss, t0 = [], 0, time.time()
    with Pool(a.workers) as pool:
        for c, (i, f, A, B, eqs) in enumerate(pool.imap_unordered(_worker, jobs, chunksize=4), 1):
            if eqs: items.append((f, A, B, eqs))
            else: miss += 1
            if c % 250 == 0 or c == a.n_games:
                el = time.time() - t0
                print(f"[{c}/{a.n_games}] {el:6.0f}s (reste ~{el / c * (a.n_games - c):6.0f}s) sans equilibre : {miss}", flush=True)
    rng = np.random.default_rng(a.seed + 7)
    splits = np.where(rng.random(len(items)) < a.val_frac, 1, 0)

    if a.base:
        old = np.load(a.base, allow_pickle=True); names = [str(s) for s in old["family_names"]]
    else:
        names = list(G.FAMILY_NAMES)
    for f, *_ in items:
        if f not in names: names.append(f)
    new = pack(items, names, splits)
    if a.base:
        out, extra = {}, []
        for k in old.files:
            if k in ("family_names", "split_names"): continue
            o = old[k]
            if k in new: nv = fit(new[k], o.shape[1:], o.dtype)
            else: nv = np.zeros((len(items),) + o.shape[1:], o.dtype); extra.append(k)
            out[k] = np.concatenate([o, nv])
        if extra: print("attention : cles du fichier de base remplies par des zeros :", extra)
        out.update(family_names=np.array(names), split_names=old["split_names"])
    else:
        out = dict(new); out.update(family_names=np.array(names), split_names=np.array(G.SPLIT_NAMES))
    np.savez_compressed(a.out, **out)

    print("\n=== RESUME (nouveaux jeux) ===")
    print(f"gardes : {len(items)} / {a.n_games} | train {int((splits == 0).sum())} | val {int((splits == 1).sum())}")
    sz = np.array([max(it[1].shape) for it in items])
    print("tailles :", " ".join(f"{lo}-{hi}:{int(((sz >= lo) & (sz <= hi)).sum())}" for lo, hi in [(2, 8), (9, 15), (16, 22), (23, 30), (31, 50)]))
    for f in sorted({it[0] for it in items}):
        sel = [it for it in items if it[0] == f]
        print(f"  {f:13s} n={len(sel):5d}  eq moyen={np.mean([min(len(it[3]), K) for it in sel]):5.1f}  eps max={max(e[2] for it in sel for e in it[3]):.1e}")
    print("fichier ecrit :", a.out, "| total jeux :", len(out['m']))


if __name__ == "__main__":
    main()
