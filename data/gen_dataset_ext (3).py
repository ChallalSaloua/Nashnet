#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_dataset_ext.py  --  Construction du dataset ETENDU (nashbench_ext.npz)
=========================================================================
Complete nashbench (tailles <= 12) avec :
  * des jeux de taille 10 a 50 etiquetes par les solveurs de la Partie I
      - Lemke-Howson depuis (presque) toutes les etiquettes de depart
      - Lemke-Howson sur jeux perturbes + polissage par systeme d'indifference
  * des familles DIFFICILES : shapley (cyclique), blotto, traveler (dilemme du
    voyageur), war_attr (guerre d'usure), dispersion, sparse, groupes
    (polymatriciel), fullmix (equilibre completement mixte), multiblock
    (>= 3 equilibres)
  * eq_complete = False partout (listes d'equilibres non garanties completes)

Format de sortie IDENTIQUE a nashbench.npz (memes cles), avec :
  A, B (N,50,50)  matrices de gains (normalisees dans [0,1], remplies de 0)
  m, n, family, split
  eq_x (N,K,50), eq_y (N,K,50), eq_valid (N,K), eq_eps (N,K), eq_is_pure (N,K)
  n_eq, eq_complete, union_x, union_y (moyenne des equilibres),
  supp_union_x, supp_union_y (union des supports)
  family_names, split_names
Splits : 0 train | 1 val | 2 test (tailles 10-30, familles vues)
         3 test_size_unseen (tailles 31-50) | 4 test_family_unseen
         (traveler, war_attr, dispersion jamais vues a l'entrainement)

Utilisation (terminal / Colab) :
    python gen_dataset_ext.py --n_games 4000 --workers 2 --out nashbench_ext.npz
Test rapide :
    python gen_dataset_ext.py --n_games 40 --workers 2 --out smoke.npz
"""
import argparse, time, itertools, sys
import numpy as np
from multiprocessing import Pool

NMAX = 50
K = 32  # nombre max d'equilibres stockes par jeu

FAMILY_NAMES = ["random", "gaussian", "covariant", "zerosum", "shapley", "blotto",
                "traveler", "war_attr", "dispersion", "sparse", "groupes",
                "fullmix", "multiblock"]
FID = {n: i for i, n in enumerate(FAMILY_NAMES)}
SPLIT_NAMES = ["train", "val", "test", "test_size_unseen", "test_family_unseen"]
UNSEEN_FAMILIES = {"traveler", "war_attr", "dispersion"}
WEIGHTS = {"random": .10, "gaussian": .07, "covariant": .08, "zerosum": .06,
           "shapley": .06, "blotto": .05, "traveler": .06, "war_attr": .05,
           "dispersion": .06, "sparse": .08, "groupes": .06, "fullmix": .08,
           "multiblock": .19}


# ----------------------------------------------------------------------------
# Outils
# ----------------------------------------------------------------------------
def norm01(M):
    lo, hi = M.min(), M.max()
    return (M - lo) / (hi - lo) if hi > lo else np.full_like(M, .5)


def eps_nash(A, B, x, y):
    """epsilon = max des regrets (gain max d'une deviation pure) des 2 joueurs."""
    Ay, xB = A @ y, x @ B
    return float(max(Ay.max() - x @ Ay, xB.max() - xB @ y))


# ----------------------------------------------------------------------------
# Lemke-Howson (von Stengel) : tableaux, etiquettes 0..m-1 (lignes), m..m+n-1
# ----------------------------------------------------------------------------
def _pivot(T, rhs, basis, l):
    col = T[:, l]
    mask = col > 1e-12
    if not mask.any():
        return None
    ratios = np.where(mask, rhs / np.where(mask, col, 1.0), np.inf)
    r = int(np.argmin(ratios))
    leave = int(basis[r])
    piv = T[r, l]
    T[r] /= piv
    rhs[r] /= piv
    f = T[:, l].copy()
    f[r] = 0.0
    T -= np.outer(f, T[r])
    rhs -= f * rhs[r]
    basis[r] = l
    return leave


def lemke_howson(A, B, k, rng, max_pivots=5000):
    m, n = A.shape
    A1, B1 = A + 1.0, B + 1.0                     # gains strictement positifs
    T1 = np.hstack([B1.T, np.eye(n)]); b1 = np.arange(m, m + n)
    T2 = np.hstack([np.eye(m), A1]);   b2 = np.arange(m)
    r1 = 1.0 + 1e-9 * rng.random(n)               # perturbation anti-degenerescence
    r2 = 1.0 + 1e-9 * rng.random(m)
    tabs = [(T1, r1, b1), (T2, r2, b2)]
    cur = 0 if k < m else 1
    ent = k
    for _ in range(max_pivots):
        T, r, b = tabs[cur]
        leave = _pivot(T, r, b, ent)
        if leave is None:
            return None
        if leave == k:
            break
        ent, cur = leave, 1 - cur
    else:
        return None
    x = np.zeros(m); y = np.zeros(n)
    for row, lab in enumerate(b1):
        if lab < m: x[lab] = r1[row]
    for row, lab in enumerate(b2):
        if lab >= m: y[lab - m] = r2[row]
    if x.sum() < 1e-12 or y.sum() < 1e-12:
        return None
    return x / x.sum(), y / y.sum()


def polish(A, B, x, y, thr=1e-7):
    """Devine les supports de (x,y), resout l'indifference (moindres carres)."""
    Sx = np.where(x > thr)[0]; Sy = np.where(y > thr)[0]
    if len(Sx) == 0 or len(Sy) == 0:
        return x, y
    # y sur Sy : A[Sx,Sy] y - v = 0, sum y = 1
    M = np.zeros((len(Sx) + 1, len(Sy) + 1)); M[:-1, :-1] = A[np.ix_(Sx, Sy)]
    M[:-1, -1] = -1.0; M[-1, :-1] = 1.0
    rhs = np.zeros(len(Sx) + 1); rhs[-1] = 1.0
    ys = np.linalg.lstsq(M, rhs, rcond=None)[0][:-1]
    M = np.zeros((len(Sy) + 1, len(Sx) + 1)); M[:-1, :-1] = B[np.ix_(Sx, Sy)].T
    M[:-1, -1] = -1.0; M[-1, :-1] = 1.0
    rhs = np.zeros(len(Sy) + 1); rhs[-1] = 1.0
    xs = np.linalg.lstsq(M, rhs, rcond=None)[0][:-1]
    if ys.min() < -1e-9 or xs.min() < -1e-9:
        return x, y
    x2 = np.zeros_like(x); y2 = np.zeros_like(y)
    x2[Sx] = np.clip(xs, 0, None); y2[Sy] = np.clip(ys, 0, None)
    return x2 / x2.sum(), y2 / y2.sum()


def solve_game(A, B, rng, tol=1e-6):
    """Retourne la liste d'equilibres (x,y,eps) distincts."""
    m, n = A.shape
    found = []

    def add(x, y):
        e = eps_nash(A, B, x, y)
        if e > tol:
            x, y = polish(A, B, x, y)
            e = eps_nash(A, B, x, y)
            if e > tol:
                return
        v = np.concatenate([x, y])
        for (fx, fy, _) in found:
            if np.abs(v - np.concatenate([fx, fy])).sum() < 1e-4:
                return
        found.append((x, y, e))

    labels = np.arange(m + n)
    if m + n > 40:
        labels = rng.choice(labels, 40, replace=False)
    # 1) Lemke-Howson depuis les etiquettes de depart
    for k in labels:
        r = lemke_howson(A, B, int(k), rng)
        if r is not None:
            add(*r)
    # 2) LH sur jeux perturbes + polissage sur le jeu reel
    for _ in range(6):
        sc = 0.03
        Ap = np.clip(A + sc * rng.standard_normal(A.shape), 0, 1)
        Bp = np.clip(B + sc * rng.standard_normal(B.shape), 0, 1)
        for k in rng.choice(m + n, min(8, m + n), replace=False):
            r = lemke_howson(Ap, Bp, int(k), rng)
            if r is not None:
                x, y = polish(A, B, *r)
                add(x, y)
    return found


# ----------------------------------------------------------------------------
# Generateurs de familles   gen(rng, m, n) -> (A, B)
# ----------------------------------------------------------------------------
def g_random(rng, m, n):
    return rng.random((m, n)), rng.random((m, n))

def g_gaussian(rng, m, n):
    return rng.standard_normal((m, n)), rng.standard_normal((m, n))

def g_covariant(rng, m, n):
    rho = rng.uniform(-0.9, 0.9)
    A = rng.standard_normal((m, n)); Z = rng.standard_normal((m, n))
    return A, rho * A + np.sqrt(1 - rho ** 2) * Z

def g_zerosum(rng, m, n):
    A = rng.standard_normal((m, n)); return A, -A

def g_shapley(rng, m, n):                      # cyclique type Shapley (carre)
    k = m
    P = np.roll(np.eye(k), 1, axis=1)
    return P + 0.02 * rng.random((k, k)), np.roll(np.eye(k), 2, axis=1) + 0.02 * rng.random((k, k))

def g_blotto(rng, S, F):                       # Colonel Blotto (somme nulle)
    strat = [c for c in itertools.product(range(S + 1), repeat=F) if sum(c) == S]
    s = np.array(strat); k = len(s)
    A = np.zeros((k, k))
    for i in range(k):
        A[i] = (np.sign(s[i][None, :] - s) ).sum(axis=1)
    A = A + 1e-6 * rng.standard_normal((k, k))
    return A, -A

def g_traveler(rng, m, n):                     # dilemme du voyageur (symetrique)
    k = m; c = np.arange(2, 2 + k, dtype=float); R = 2.0
    A = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            A[i, j] = c[i] if i == j else (c[i] + R if c[i] < c[j] else c[j] - R)
    A = A + 1e-6 * rng.standard_normal((k, k))
    return A, A.T.copy()

def g_war_attr(rng, m, n):                     # guerre d'usure (symetrique)
    k = m; V = rng.uniform(k * 0.5, k * 1.5); t = np.arange(1, k + 1, dtype=float)
    A = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            A[i, j] = V - t[j] if i > j else (-t[i] if i < j else V / 2 - t[i])
    A = A + 1e-6 * rng.standard_normal((k, k))
    return A, A.T.copy()

def g_dispersion(rng, m, n):                   # jeu de dispersion (symetrique)
    k = m; v = np.sort(rng.uniform(0.2, 1.0, k))[::-1]
    A = np.repeat(v[:, None], k, axis=1); A[np.arange(k), np.arange(k)] = v / 2
    A = A + 1e-6 * rng.standard_normal((k, k))
    return A, A.T.copy()

def g_sparse(rng, m, n):
    p = rng.uniform(0.05, 0.2)
    return (rng.random((m, n)) < p) * rng.random((m, n)), (rng.random((m, n)) < p) * rng.random((m, n))

def g_groupes(rng, m, n):                      # structure additive par groupes
    g = int(rng.integers(3, 7))
    gc = rng.integers(0, g, n); gr = rng.integers(0, g, m)
    A = rng.random((m, g))[:, gc] + 0.1 * rng.random((m, n))
    B = rng.random((g, n))[gr, :] + 0.1 * rng.random((m, n))
    return A, B

def g_fullmix(rng, m, n):                      # equilibre completement mixte plante
    xs = rng.dirichlet(3 * np.ones(m)); ys = rng.dirichlet(3 * np.ones(n))
    A = rng.random((m, n)); B = rng.random((m, n))
    A -= ((A @ ys) - (A @ ys).mean())[:, None] * ys[None, :] / (ys @ ys)
    B -= xs[:, None] * ((xs @ B) - (xs @ B).mean())[None, :] / (xs @ xs)
    return A, B

def g_multiblock(rng, m, n):                   # blocs diagonaux -> >= 3 equilibres
    kb = int(rng.integers(2, 5))
    cm = np.sort(rng.choice(np.arange(1, m), kb - 1, replace=False)) if m > kb else np.arange(1, kb)
    cn = np.sort(rng.choice(np.arange(1, n), kb - 1, replace=False)) if n > kb else np.arange(1, kb)
    rm = np.split(np.arange(m), cm); rn = np.split(np.arange(n), cn)
    A = 0.05 * rng.random((m, n)); B = 0.05 * rng.random((m, n))
    for a, b in zip(rm, rn):
        A[np.ix_(a, b)] = rng.uniform(0.4, 1.0, (len(a), len(b)))
        B[np.ix_(a, b)] = rng.uniform(0.4, 1.0, (len(a), len(b)))
    return A, B

GENS = {"random": g_random, "gaussian": g_gaussian, "covariant": g_covariant,
        "zerosum": g_zerosum, "shapley": g_shapley, "traveler": g_traveler,
        "war_attr": g_war_attr, "dispersion": g_dispersion, "sparse": g_sparse,
        "groupes": g_groupes, "fullmix": g_fullmix, "multiblock": g_multiblock}
SQUARE = {"shapley", "traveler", "war_attr", "dispersion", "zerosum_sq"}


def sample_size(rng):
    return int(rng.integers(10, 31)) if rng.random() < 0.75 else int(rng.integers(31, NMAX + 1))


def make_game(idx, seed):
    rng = np.random.default_rng([seed, idx])
    fam = rng.choice(FAMILY_NAMES, p=np.array([WEIGHTS[f] for f in FAMILY_NAMES]) / sum(WEIGHTS.values()))
    if fam == "blotto":
        S, F = [(3, 3), (4, 3), (5, 3), (6, 3), (7, 3), (8, 3), (3, 4), (4, 4)][int(rng.integers(0, 8))]
        A, B = g_blotto(rng, S, F); m, n = A.shape
    else:
        m = sample_size(rng)
        n = m if (fam in SQUARE or rng.random() > 0.3) else int(np.clip(m + rng.integers(-4, 5), 10, NMAX))
        A, B = GENS[fam](rng, m, n)
    A, B = norm01(A), norm01(B)
    t0 = time.time()
    eqs = solve_game(A, B, rng)
    return idx, fam, A, B, eqs, time.time() - t0


# ----------------------------------------------------------------------------
# Assemblage
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_games", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=str, default="nashbench_ext.npz")
    a = ap.parse_args()
    N = a.n_games
    rng_split = np.random.default_rng(a.seed + 1)

    Aall = np.zeros((N, NMAX, NMAX), np.float32); Ball = np.zeros_like(Aall)
    mm = np.zeros(N, np.int8); nn = np.zeros(N, np.int8)
    fam = np.zeros(N, np.int8); split = np.zeros(N, np.int8)
    eq_x = np.zeros((N, K, NMAX), np.float32); eq_y = np.zeros_like(eq_x)
    eq_valid = np.zeros((N, K), bool); eq_eps = np.zeros((N, K), np.float32)
    eq_pure = np.zeros((N, K), bool); n_eq = np.zeros(N, np.int16)
    uni_x = np.zeros((N, NMAX), np.float32); uni_y = np.zeros_like(uni_x)
    sup_x = np.zeros((N, NMAX), bool); sup_y = np.zeros_like(sup_x)
    miss = 0; t_start = time.time()

    with Pool(a.workers) as pool:
        for c, (i, f, A, B, eqs, dt) in enumerate(pool.imap_unordered(
                _worker, [(i, a.seed) for i in range(N)], chunksize=4), 1):
            m, n = A.shape
            Aall[i, :m, :n] = A; Ball[i, :m, :n] = B
            mm[i], nn[i], fam[i] = m, n, FID[f]
            if f in UNSEEN_FAMILIES: split[i] = 4
            elif max(m, n) > 30: split[i] = 3
            else:
                r = rng_split.random(); split[i] = 0 if r < .8 else (1 if r < .9 else 2)
            eqs = sorted(eqs, key=lambda e: -(e[0].max() * e[1].max()))[:K]  # purs d'abord
            n_eq[i] = len(eqs)
            if not eqs: miss += 1
            for q, (x, y, e) in enumerate(eqs):
                eq_x[i, q, :m] = x; eq_y[i, q, :n] = y
                eq_valid[i, q] = True; eq_eps[i, q] = e
                eq_pure[i, q] = (x.max() > 1 - 1e-6) and (y.max() > 1 - 1e-6)
            if eqs:
                uni_x[i, :m] = np.mean([e[0] for e in eqs], 0); uni_y[i, :n] = np.mean([e[1] for e in eqs], 0)
                sup_x[i, :m] = np.any([e[0] > 1e-6 for e in eqs], 0); sup_y[i, :n] = np.any([e[1] > 1e-6 for e in eqs], 0)
            if c % 50 == 0 or c == N:
                el = time.time() - t_start
                print(f"[{c}/{N}] {el:6.0f}s  (reste ~{el / c * (N - c):6.0f}s)  jeux sans eq: {miss}", flush=True)

    ok = n_eq > 0                                   # on retire les jeux sans equilibre trouve
    np.savez_compressed(
        a.out, A=Aall[ok], B=Ball[ok], m=mm[ok], n=nn[ok], family=fam[ok], split=split[ok],
        eq_x=eq_x[ok], eq_y=eq_y[ok], eq_valid=eq_valid[ok], eq_eps=eq_eps[ok],
        eq_is_pure=eq_pure[ok], n_eq=n_eq[ok], eq_complete=np.zeros(ok.sum(), bool),
        union_x=uni_x[ok], union_y=uni_y[ok], supp_union_x=sup_x[ok], supp_union_y=sup_y[ok],
        family_names=np.array(FAMILY_NAMES), split_names=np.array(SPLIT_NAMES))

    # ---- resume
    print("\n=== RESUME ===")
    print(f"jeux gardes : {ok.sum()} / {N}   (taille {mm[ok].min()}-{mm[ok].max()})")
    for s, sn in enumerate(SPLIT_NAMES):
        print(f"  split {s} {sn:20s}: {(split[ok] == s).sum()}")
    print(f"  jeux avec >= 2 eq : {(n_eq[ok] >= 2).mean() * 100:.1f} %   >= 3 eq : {(n_eq[ok] >= 3).mean() * 100:.1f} %")
    print(f"  eps max : {eq_eps[ok][eq_valid[ok]].max():.2e}")
    for f in FAMILY_NAMES:
        s = fam[ok] == FID[f]
        if s.any():
            print(f"  {f:11s} n={s.sum():5d}  eq moyen={n_eq[ok][s].mean():5.1f}  >=3 eq={(n_eq[ok][s] >= 3).mean() * 100:4.0f} %")
    print("Ecrit :", a.out)


def _worker(args):
    return make_game(*args)


if __name__ == "__main__":
    main()
