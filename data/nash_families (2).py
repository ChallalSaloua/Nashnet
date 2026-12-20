# -*- coding: utf-8 -*-
"""
nash_families.py -- bibliotheque de familles de jeux bimatrices (numpy seulement, aucun solveur).

Utilisee par :
  * gen_rich_dataset.py  (jeux ETIQUETES, solveur Lemke-Howson de gen_dataset_ext.py)
  * le notebook, pour generer a la volee des jeux SANS etiquette (perte = exploitabilite) de toutes les familles.

random_game(rng, m, n) -> (famille, A, B)  avec A, B dans [0, 1].
"""
import itertools
import numpy as np

# --------------------------------------------------------------------------- familles de base
def g_random(rng, m, n):      return rng.random((m, n)), rng.random((m, n))
def g_gaussian(rng, m, n):    return rng.standard_normal((m, n)), rng.standard_normal((m, n))

def g_covariant(rng, m, n):
    rho = rng.uniform(-0.9, 0.9); A = rng.standard_normal((m, n)); Z = rng.standard_normal((m, n))
    return A, rho * A + np.sqrt(1 - rho ** 2) * Z

def g_zero_sum(rng, m, n):
    A = rng.standard_normal((m, n)); return A, -A

def g_shapley(rng, m, n):                       # cyclique (carre)
    k = m
    return (np.roll(np.eye(k), 1, axis=1) + 0.02 * rng.random((k, k)),
            np.roll(np.eye(k), 2, axis=1) + 0.02 * rng.random((k, k)))

def g_sparse(rng, m, n):
    p = rng.uniform(0.05, 0.2)
    return (rng.random((m, n)) < p) * rng.random((m, n)), (rng.random((m, n)) < p) * rng.random((m, n))

def g_groupes(rng, m, n):                       # structure additive par groupes
    g = int(rng.integers(3, 7)); gc = rng.integers(0, g, n); gr = rng.integers(0, g, m)
    return rng.random((m, g))[:, gc] + 0.1 * rng.random((m, n)), rng.random((g, n))[gr, :] + 0.1 * rng.random((m, n))

def g_fullmix(rng, m, n):                       # equilibre completement mixte plante
    xs = rng.dirichlet(3 * np.ones(m)); ys = rng.dirichlet(3 * np.ones(n))
    A = rng.random((m, n)); B = rng.random((m, n))
    A -= ((A @ ys) - (A @ ys).mean())[:, None] * ys[None, :] / (ys @ ys)
    B -= xs[:, None] * ((xs @ B) - (xs @ B).mean())[None, :] / (xs @ xs)
    return A, B

def g_multiblock(rng, m, n):                    # blocs diagonaux -> plusieurs equilibres
    kb = int(rng.integers(2, 5))
    cm = np.sort(rng.choice(np.arange(1, m), kb - 1, replace=False)) if m > kb else np.arange(1, kb)
    cn = np.sort(rng.choice(np.arange(1, n), kb - 1, replace=False)) if n > kb else np.arange(1, kb)
    A = 0.05 * rng.random((m, n)); B = 0.05 * rng.random((m, n))
    for a, b in zip(np.split(np.arange(m), cm), np.split(np.arange(n), cn)):
        A[np.ix_(a, b)] = rng.uniform(0.4, 1.0, (len(a), len(b))); B[np.ix_(a, b)] = rng.uniform(0.4, 1.0, (len(a), len(b)))
    return A, B

# --------------------------------------------------------------------------- familles "difficiles"
def g_ordinal(rng, m, n):                       # gains = rangs, ou peu de niveaux (beaucoup d'egalites)
    if rng.random() < 0.5:
        return rng.permutation(m * n).reshape(m, n).astype(float), rng.permutation(m * n).reshape(m, n).astype(float)
    L = int(rng.integers(3, 7))
    return rng.integers(0, L, (m, n)).astype(float), rng.integers(0, L, (m, n)).astype(float)

def g_coordination(rng, m, n):                  # bonus sur un appariement ligne<->colonne
    A = rng.random((m, n)); B = 0.5 * A + 0.5 * rng.random((m, n)); k = min(m, n)
    pr, pc = rng.permutation(m)[:k], rng.permutation(n)[:k]
    A[pr, pc] += rng.uniform(0.5, 1.5, k); B[pr, pc] += rng.uniform(0.5, 1.5, k)
    return A, B

def g_anticoord(rng, m, n):                     # on est puni quand on joue "la meme chose"
    A, B = rng.random((m, n)), rng.random((m, n)); k = min(m, n)
    pr, pc = rng.permutation(m)[:k], rng.permutation(n)[:k]
    A[pr, pc] -= rng.uniform(0.3, 1.0, k); B[pr, pc] -= rng.uniform(0.3, 1.0, k)
    return A, B

def g_planted(rng, m, n):                       # equilibre plante a support PARTIEL
    kx, ky = int(rng.integers(2, max(3, m // 2) + 1)), int(rng.integers(2, max(3, n // 2) + 1))
    kx, ky = min(kx, m), min(ky, n)
    Sx, Sy = rng.choice(m, kx, replace=False), rng.choice(n, ky, replace=False)
    xs = np.zeros(m); ys = np.zeros(n)
    xs[Sx] = rng.dirichlet(3 * np.ones(kx)); ys[Sy] = rng.dirichlet(3 * np.ones(ky))
    A, B = rng.random((m, n)), rng.random((m, n))
    ay = A @ ys; c = ay[Sx].mean(); d = np.zeros(m); d[Sx] = ay[Sx] - c
    out = np.setdiff1d(np.arange(m), Sx); d[out] = np.maximum(0, ay[out] - c + 0.05)
    A = A - d[:, None] * ys[None, :] / (ys @ ys)
    xb = xs @ B; c = xb[Sy].mean(); d = np.zeros(n); d[Sy] = xb[Sy] - c
    out = np.setdiff1d(np.arange(n), Sy); d[out] = np.maximum(0, xb[out] - c + 0.05)
    B = B - xs[:, None] * d[None, :] / (xs @ xs)
    return A, B

def g_dominance(rng, m, n):                     # strategies strictement dominees
    A, B = rng.random((m, n)), rng.random((m, n))
    for i in rng.choice(m, int(rng.integers(1, max(2, m // 2))), replace=False):
        j = int(rng.integers(m)); A[i] = A[j] - rng.uniform(0.05, 0.3)
    for j in rng.choice(n, int(rng.integers(1, max(2, n // 2))), replace=False):
        k = int(rng.integers(n)); B[:, j] = B[:, k] - rng.uniform(0.05, 0.3)
    return A, B

def g_low_rank(rng, m, n):
    r = int(rng.integers(1, 4))
    return (rng.standard_normal((m, r)) @ rng.standard_normal((r, n)) + 0.02 * rng.standard_normal((m, n)),
            rng.standard_normal((m, r)) @ rng.standard_normal((r, n)) + 0.02 * rng.standard_normal((m, n)))

def g_potential(rng, m, n):                     # jeu a potentiel : A = P + f(colonne), B = P + g(ligne)
    P = rng.standard_normal((m, n))
    return P + rng.standard_normal(n)[None, :], P + rng.standard_normal(m)[:, None]

def g_team(rng, m, n):
    A = rng.standard_normal((m, n)); return A, A.copy()

def g_binary(rng, m, n):
    p = rng.uniform(0.2, 0.8); return (rng.random((m, n)) < p) * 1.0, (rng.random((m, n)) < p) * 1.0

def g_quantized(rng, m, n):
    L = int(rng.integers(3, 9)); return np.round(rng.random((m, n)) * L), np.round(rng.random((m, n)) * L)

def g_symmetric(rng, m, n):
    A = rng.standard_normal((m, m)); return A, A.T.copy()

# --------------------------------------------------------------------------- familles "classiques" (carrees)
def g_traveler(rng, m, n):
    k = m; c = np.arange(2, 2 + k, dtype=float); R = 2.0; A = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            A[i, j] = c[i] if i == j else (c[i] + R if c[i] < c[j] else c[j] - R)
    A = A + 1e-6 * rng.standard_normal((k, k)); return A, A.T.copy()

def g_war_attr(rng, m, n):
    k = m; V = rng.uniform(k * 0.5, k * 1.5); t = np.arange(1, k + 1, dtype=float); A = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            A[i, j] = V - t[j] if i > j else (-t[i] if i < j else V / 2 - t[i])
    A = A + 1e-6 * rng.standard_normal((k, k)); return A, A.T.copy()

def g_dispersion(rng, m, n):
    k = m; v = np.sort(rng.uniform(0.2, 1.0, k))[::-1]
    A = np.repeat(v[:, None], k, axis=1); A[np.arange(k), np.arange(k)] = v / 2
    A = A + 1e-6 * rng.standard_normal((k, k)); return A, A.T.copy()

BLOTTO_SIZES = {(3, 3): 10, (4, 3): 15, (3, 4): 20, (5, 3): 21, (6, 3): 28, (4, 4): 35, (7, 3): 36, (8, 3): 45}

def g_blotto(rng, m, n):
    """Colonel Blotto : la taille est imposee par (S, F) ; on prend la plus grande taille <= max(m, n)."""
    ok = [(sf, k) for sf, k in BLOTTO_SIZES.items() if k <= max(m, n)]
    if not ok:
        return g_zero_sum(rng, m, n)
    S, F = ok[int(rng.integers(len(ok)))][0]
    s = np.array([c for c in itertools.product(range(S + 1), repeat=F) if sum(c) == S]); k = len(s)
    A = np.zeros((k, k))
    for i in range(k):
        A[i] = np.sign(s[i][None, :] - s).sum(axis=1)
    A = A + 1e-6 * rng.standard_normal((k, k)); return A, -A

# nom -> (generateur, poids)  : poids plus forts pour les familles ou le reseau echoue le plus
FAMILIES = {
    "random": (g_random, 1.6), "gaussian": (g_gaussian, 1.4), "covariant": (g_covariant, 0.8), "zero_sum": (g_zero_sum, 0.8),
    "shapley": (g_shapley, 1.2), "sparse": (g_sparse, 1.2), "groupes": (g_groupes, 1.2), "fullmix": (g_fullmix, 1.0),
    "multiblock": (g_multiblock, 0.6), "ordinal": (g_ordinal, 1.3), "coordination": (g_coordination, 0.9),
    "anticoord": (g_anticoord, 0.7), "planted": (g_planted, 1.3), "dominance": (g_dominance, 1.0), "low_rank": (g_low_rank, 0.5),
    "potential": (g_potential, 0.4), "team": (g_team, 0.4), "binary": (g_binary, 0.7), "quantized": (g_quantized, 0.7),
    "symmetric": (g_symmetric, 0.6),
}
HELDOUT = {"traveler": (g_traveler, 0.8), "war_attr": (g_war_attr, 0.8), "dispersion": (g_dispersion, 0.8), "blotto": (g_blotto, 1.0)}
SQUARE = {"shapley", "symmetric", "traveler", "war_attr", "dispersion", "blotto"}      # jeux carres uniquement
HARDEN = {"random", "gaussian", "covariant", "sparse", "groupes", "ordinal", "dominance"}


def minmax(M):
    return (M - M.min()) / (M.max() - M.min() + 1e-12)


def harden(rng, A, B):
    """Difficulte supplementaire : quantification (egalites / jeux degeneres) ou petit bruit sur des egalites."""
    r = rng.random()
    if r < 0.15:
        L = int(rng.integers(3, 9)); return np.round(minmax(A) * L), np.round(minmax(B) * L)
    if r < 0.25:
        return A * (rng.random(A.shape) < 0.7), B * (rng.random(B.shape) < 0.7)      # trous (gains nuls)
    return A, B


def random_game(rng, m, n, include_heldout=True, families=None):
    """Tire une famille (selon les poids), un jeu de taille ~ (m, n). Renvoie (famille, A, B) avec A, B dans [0, 1]."""
    pool = dict(FAMILIES)
    if include_heldout:
        pool.update(HELDOUT)
    if families is not None:
        pool = {k: v for k, v in pool.items() if k in families}
    names = list(pool); w = np.array([pool[k][1] for k in names], float)
    fam = str(rng.choice(names, p=w / w.sum()))
    if fam in SQUARE:
        m = n = min(m, n) if fam != "blotto" else max(m, n)
    A, B = pool[fam][0](rng, m, n)
    if fam in HARDEN:
        A, B = harden(rng, A, B)
    return fam, minmax(np.asarray(A, float)), minmax(np.asarray(B, float))
