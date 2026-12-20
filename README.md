<h1 align="center">NashNet</h1>

<p align="center">
  <b>Prédire l'équilibre de Nash en stratégies mixtes :<br>optimisation convexe (CGLS) + réseau de neurones équivariant</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Game%20Theory-Nash%20Equilibrium-6f42c1" alt="Game theory">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="License">
  <a href="https://colab.research.google.com/github/VOTRE-COMPTE/nashnet/blob/main/notebooks/nash_mini_projet.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a>
</p>

<p align="center">
  <a href="report/Rapport_Nash_Mini_Projet.pdf">📄 Rapport</a> ·
  <a href="notebooks/nash_mini_projet.ipynb">📓 Notebook</a> ·
  <a href="#4-comparaisons-et-choix-retenus">📊 Comparaisons</a> ·
  <a href="#7-reproduire-les-résultats">🚀 Reproduire</a>
</p>

---

## ✨ En bref

| 98,7 % | 3,2 ms | ×270 | 100 % | 80×80 |
|:---:|:---:|:---:|:---:|:---:|
| jeux résolus par le réseau seul (ε < 0,01), contre 68,0 % pour la baseline | pour prédire un équilibre | plus rapide que le solveur exact | de jeux certifiés avec le solveur de secours | taille maximale testée, jamais vue à l'entraînement |

Chaque réponse est accompagnée d'un **certificat d'équilibre vérifiable sans solveur** (l'exploitabilité ε).

## 🎯 Énoncé du projet

> **Projet 3 — « Game theory in computer vision, machine learning and imaging »**
>
> This project gives students an open, hands-on environment to design, implement, and evaluate imaging solutions for specific computer vision and machine learning tasks, using game-theoretic concepts (such as equilibria, adversarial and cooperative games) and rigorous mathematical modeling. Each submission must include an explanatory report covering the problem formulation, the game-theoretic model, the methodology, experiments, and analysis of results, as well as a GitHub repository with well-documented, reproducible code.

| | |
|---|---|
| **Université** | USTHB — Master 2 MIV — Année universitaire 2026–2027 |
| **Réalisé par** | REHAL Amel · GHEMMOUR Lehna · CHALLAL Saloua |
| **Encadré par** | SAHNOUNE Abdelkrim |

## 🧭 Vue d'ensemble

```mermaid
flowchart LR
    G["Jeu (A, B)"] --> P1
    subgraph P1["Partie I : optimisation"]
        S["Support : suivi de chemin QRE (Newton)"] --> C["Système Sz = r : CGLS (repli LSQR)"]
    end
    P1 -->|"étiquettes certifiées"| D[("34 160 jeux, 28 familles")]
    D --> N["Partie II : réseau équivariant (K = 4 hypothèses)"]
    G --> N
    N --> E{"ε < seuil ?"}
    E -->|oui| OK["Équilibre certifié"]
    E -->|non| R["Raffinement puis solveur Partie I"]
    R --> OK
```

## 📑 Sommaire

1. [Problème](#1-problème) · 2. [Modèle théorique](#2-modèle-théorique-théorie-des-jeux) · 3. [Méthode](#3-méthode) · 4. [Comparaisons et choix](#4-comparaisons-et-choix-retenus) · 5. [Résultats](#5-résultats-principaux) · 6. [Structure](#6-structure-du-dépôt) · 7. [Reproduire](#7-reproduire-les-résultats)

---

## 1. Problème

Un jeu à deux joueurs est décrit par deux matrices de gains `A` et `B` (de taille m×n). Un **équilibre de Nash en stratégies mixtes** est un couple de distributions de probabilité `(x, y)` tel qu'aucun joueur ne peut gagner plus en changeant seul de stratégie.

Nous mesurons la qualité d'une solution par l'**exploitabilité** (certificat de Nash) :

```
ε(x, y) = max( max_i (A y)_i − xᵀAy ,  max_j (xᵀB)_j − xᵀBy )
```

`ε = 0` si et seulement si `(x, y)` est un équilibre. Les gains sont normalisés dans [0, 1] : `ε < 0,01` signifie qu'aucune déviation ne rapporte plus de 1 % de l'amplitude des gains.

## 2. Modèle théorique (théorie des jeux)

Le projet utilise la théorie des jeux non coopératifs : équilibre de Nash, stratégies mixtes, condition d'**indifférence au support** (à l'équilibre, toutes les stratégies jouées rapportent exactement le même gain `v`, et celles non jouées rapportent moins), et équilibre de **réponse quantale (QRE)** logit comme version lissée de la meilleure réponse.

## 3. Méthode

### Partie I — Résolution par optimisation

1. **Du jeu au système linéaire.** Pour un support `(I, J)` fixé, l'indifférence s'écrit `S z = r`, où `z` contient les probabilités du support et les gains d'équilibre.
2. **Objectif convexe** `f(z) = ½‖Sz − r‖²` : pas de minimum local parasite, `f(z)=0 ⇔ Sz=r`.
3. **Algorithme : CGLS** (gradient conjugué sur les équations normales), avec repli sur **LSQR** pour les systèmes mal conditionnés. Comparé à six autres méthodes (`lstsq`, descente de gradient, gradient accéléré de Nesterov, L-BFGS, BVLS, LU).
4. **Trouver le support** (le vrai verrou combinatoire : `C(2n,n) − 1` supports possibles) :
   - petits jeux : énumération exhaustive des supports ;
   - grands jeux : **suivi de chemin du QRE logit** résolu par la méthode de Newton, puis polissage exact par CGLS, avec une cascade de secours (programmation linéaire pour la somme nulle, chemins alternatifs, supports aléatoires).
5. **Résultat** : tous les jeux testés (jusqu'à 50 stratégies) sont résolus et certifiés, exploitabilité maximale ≈ 10⁻¹³.

### Partie II — Prédiction par réseau de neurones

1. **Jeu de données** : 34 160 jeux étiquetés issus de 28 familles, équilibres certifiés (énumération des supports, Lemke-Howson + polissage), complétés par des jeux classiques et des jeux générés sans étiquette. Découpage : `train / val / test / ood_size / ood_family` (tailles et familles jamais vues).
2. **Représentation** : canevas masqué à 10 canaux, pour traiter des jeux de tailles variables.
3. **Architecture** : réseau **équivariant aux permutations** ; ses 297 540 paramètres ne dépendent ni de `m` ni de `n`.
4. **Perte à plusieurs hypothèses** : distance à l'équilibre connu le plus proche + exploitabilité (gère la non-unicité des équilibres ; l'exploitabilité seule suffit pour les jeux sans étiquette).
5. **Hybride** : réseau + solveur de la Partie I.

## 4. Comparaisons et choix retenus

Toutes les valeurs ci-dessous proviennent des expériences du rapport (mêmes jeux, mêmes graines pour chaque comparaison). La ligne **en gras** est le choix retenu.

### 4.1 Méthodes d'optimisation testées pour résoudre `Sz = r`

Support de taille k = 128. Critères : précision (résidu ‖Sz − r‖) et temps de calcul. Objectif minimisé : `f(z) = ½‖Sz − r‖²`.

| Méthode | Principe | Résidu ‖Sz − r‖ | Temps (ms) | Verdict |
|---|---|---|---|---|
| **CGLS (retenue)** | directions conjuguées sur les équations normales, solution de norme minimale | **1e−14** | **4,3** | la plus précise et la plus rapide ; repli LSQR si κ(S) est extrême |
| LSQR | bidiagonalisation de Golub-Kahan | 8e−12 | 13,0 | stable, environ 3× plus lente : gardée comme repli |
| L-BFGS | quasi-Newton | 9e−10 | 2 337 | précision correcte mais plus de 500× plus lente |
| Descente de gradient | pas constant 1/L | 2e−01 | 318 | n'atteint pas la précision (vitesse gouvernée par κ(S)²) : rejetée |
| Gradient accéléré (Nesterov) | gradient avec élan | 2e−01 | 221 | n'atteint pas la précision : rejetée |
| BVLS | moindres carrés avec bornes p ≥ 0 | 5e−01 | 412 | coûteuse : la positivité est traitée par une boucle de réparation du support |
| `lstsq` (SVD), LU | résolution directe | — | — | références de précision, ne sont pas des méthodes d'optimisation |

**Pourquoi pas une optimisation directe de l'exploitabilité ε ?** Objectif non convexe : minima locaux. Jeux résolus (ε < 10⁻⁶) sur 20, L-BFGS avec 10 départs aléatoires :

| n | 3 | 5 | 8 | 12 | 20 | 30 |
|---|---|---|---|---|---|---|
| Optimisation directe de ε | 17 | 20 | 15 | 10 | 5 | 3 |
| **Notre chaîne (QRE + CGLS)** | **20** | **20** | **20** | **20** | **20** | **20** |

### 4.2 Fonctions de perte testées pour le réseau (Partie II)

Même protocole pour toutes les variantes (mêmes jeux, mêmes graines, 8 époques), évaluées sur les jeux ayant au moins 3 équilibres. « Échec » = jeux avec ε > 0,05.

| Fonction de perte | Échec (%) | Lecture |
|---|---|---|
| Erreur quadratique vers la moyenne des équilibres | 7,2 | la moyenne d'équilibres n'est pas un équilibre (ε = 0,148 sur la bataille des sexes) |
| Équilibre le plus proche seul | 5,0 | guide le réseau sans critère d'équilibre |
| Erreur quadratique vers le premier équilibre | 3,8 | la cible dépend d'un ordre arbitraire |
| Exploitabilité seule | 2,8 | critère exact, mais sans guidage supervisé |
| **Perte retenue : équilibre le plus proche + exploitabilité, K = 4** | **0.2** | **meilleur compromis : ε moyen le plus bas (0,0044), couverture élevée** |
| Une seule hypothèse (K = 1) | 19,8 | les hypothèses ne se spécialisent pas |

Forme de la perte retenue, pour chaque jeu : `L = min_k ℓ_k`, avec `ℓ_k = distance à l'équilibre connu le plus proche + λ·E_k` (jeu sans étiquette : `ℓ_k = λ·E_k`), où `E_k` est l'exploitabilité de l'hypothèse k.

### 4.3 Choix des hyperparamètres de la perte (λ et α)

| Réglage | Échec (%) | Diversité des hypothèses |
|---|---|---|
| λ = 1 | 3,2 | 0,634 |
| **λ = 5, α = 1 (retenu)** | **1,3** | **0,966** |
| λ = 20 | 2,5 | 0,404 |
| λ = 100 | 3,2 | 0,589 |
| α = 0 (moyenne des hypothèses seule) | 19,2 | 0,007 |

Supprimer le minimum sur les hypothèses (α = 0 ou K = 1) multiplie le taux d'échec par environ huit.

### 4.4 Paramètres d'entraînement retenus

| Paramètre | Valeur | Raison |
|---|---|---|
| Nombre d'hypothèses K | 4 | plusieurs équilibres possibles, coût linéaire en K |
| Largeur · profondeur | 64 · 5 couches équivariantes | 297 540 paramètres : assez expressif, rapide |
| Optimiseur | AdamW, lr = 2×10⁻³, weight decay = 10⁻⁵ | robuste, régularisation légère |
| Taux d'apprentissage | cosinus (cosine annealing) | grands pas au début, fin précise |
| Écrêtage du gradient | norme ≤ 1 | stabilise une perte à base de regrets |
| Perte | λ = 5, w = 1, α = 1 | choisis par ablation |
| Jeux sans étiquette | 50 % (30 époques), 100 % (60 époques) | données illimitées, sans solveur |
| Époques | 30 (modèle honnête), 60 (modèle final) | ε de validation stabilisé : 0,0049 puis 0,0034 |
| Graine aléatoire | 0 | reproductibilité |

## 5. Résultats principaux

| Mesure | Résultat |
|---|---|
| Solveur Partie I (jusqu'à 50 stratégies) | tous les jeux testés résolus et certifiés, ε max ≈ 10⁻¹³ |
| Réseau seul, réussite à ε < 0,01 | **98,7 %** (baseline triviale : 68,0 %) |
| Temps de prédiction du réseau | 3,2 ms |
| Généralisation en taille | efficace jusqu'à 80 stratégies |
| Réseau + solveur de la Partie I | **100 %** certifiés |

Le détail des expériences, des courbes et de l'analyse se trouve dans le rapport.

## 6. Structure du dépôt

```
nashnet/
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── .gitignore
├── report/
│   ├── Rapport_Nash_Mini_Projet.pdf
│   └── Rapport_Nash_Mini_Projet.docx
├── notebooks/
│   ├── nash_mini_projet.ipynb      # Partie I + Partie II
│   └── nash_families.py            # générateurs des 28 familles de jeux
├── data/
│   └── README.md                   # fichiers .npz ou lien de téléchargement
└── figures/                        # figures du rapport (optionnel)
```

## 7. Reproduire les résultats

```bash
git clone https://github.com/VOTRE-COMPTE/nashnet.git
cd nashnet
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/nash_mini_projet.ipynb
```

Puis **Kernel → Restart & Run All**. Ou, sans rien installer : cliquez sur le badge **Open in Colab** en haut de la page.

- Le notebook cherche les données dans `Drive/MyDrive/NashBench` (Colab) ou à côté du notebook (local) : placez `nash_families.py` et les fichiers `.npz` dans `notebooks/` ou adaptez `DRIVE_DIR`.
- Les graines aléatoires sont fixées (graine 0) pour la reproductibilité.

## 8. Dépendances

`numpy`, `scipy`, `pandas`, `matplotlib`, `torch`, `jupyter`

## 9. Mots-clés

Équilibre de Nash · stratégies mixtes · condition d'indifférence · moindres carrés · gradient conjugué (CGLS) · équilibre de réponse quantale · réseau de neurones équivariant · apprentissage à choix multiples · exploitabilité · généralisation.

## 📚 Citation

Si vous utilisez ce travail, voir [`CITATION.cff`](CITATION.cff) (GitHub affiche un bouton « Cite this repository »).

## 📝 Licence

MIT, voir [`LICENSE`](LICENSE).
