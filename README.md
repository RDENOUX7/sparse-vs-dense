# Sparse vs Dense

**À partir de quelle densité une matrice creuse cesse-t-elle d'être intéressante ? Fondements d'algèbre linéaire, implémentation du format CSR, benchmarks et application à un vrai réseau d'e-mails.**

Une matrice creuse ne stocke que ses valeurs non nulles. Sur le papier, c'est toujours un gain. En pratique, chaque valeur stockée coûte plus cher (il faut aussi retenir sa position) et le calcul devient moins régulier pour le processeur. Il existe donc une **densité de bascule** au-delà de laquelle le format dense redevient préférable.

Ce projet la mesure, pour le temps de calcul et pour la mémoire, après avoir reconstruit les outils d'algèbre linéaire nécessaires. Il applique ensuite le tout à un graphe réel de 1 005 personnes.

<p align="center">
  <img src="docs/figures/benchmark_performance.png" width="80%" alt="Temps du produit matrice-vecteur dense et CSR selon la densité">
  <br><em>Produit matrice-vecteur : la courbe CSR (tirets) croise la courbe dense (trait plein) vers 10–14 % de densité.</em>
</p>

---

## Ce que montre le projet

| Question | Réponse |
|---|---|
| Quand CSR cesse-t-il d'être **plus rapide** ? | Entre **10 et 14 %** de densité, pour des matrices de 500 à 2 000 lignes. |
| Quand CSR cesse-t-il d'être **plus économe en mémoire** ? | À **2/3 de densité**, une valeur qui se calcule exactement à l'avance (§3.3). Pour COO, c'est 1/2. |
| Conséquence ? | Entre 14 % et 67 % de densité, CSR **économise de la mémoire mais ralentit le calcul**. Le « meilleur format » dépend de ce que l'on cherche à optimiser. |
| Sur un vrai réseau d'e-mails ? | 97,5 % de zéros : CSR occupe **19 fois moins** de mémoire, et même **26 fois moins** avec des indices sur 32 bits. |
| Quel Laplacien choisir pour visualiser le graphe ? | Le normalisé. Avec le Laplacien combinatoire, un vecteur propre se concentre presque entièrement sur **un seul sommet** (support effectif 1,2) ; avec le normalisé, il se répartit sur environ 68 sommets. |

---

## Sommaire

1. [Fondements d'algèbre linéaire](#1-fondements-dalgèbre-linéaire)
2. [Inverse et conditionnement](#2-inverse-et-conditionnement)
3. [Matrices creuses : formats, temps et mémoire](#3-matrices-creuses--formats-temps-et-mémoire)
4. [Application à un graphe réel : Email-Eu-core](#4-application-à-un-graphe-réel--email-eu-core)
5. [Validation](#5-validation)
6. [Limites et pistes](#6-limites-et-pistes)
7. [Installation et reproduction](#7-installation-et-reproduction)

---

## 1. Fondements d'algèbre linéaire

### 1.1 Opérations matricielles — `matrix_operations.py`

Les trois opérations suivantes sont implémentées sans les fonctions matricielles de NumPy, puis comparées à NumPy :

| Opération | Méthode | Complexité |
|---|---|---|
| Produit matriciel | trois boucles imbriquées, matrices rectangulaires acceptées | $`O(n^3)`$ |
| Trace | somme de la diagonale | $`O(n)`$ |
| Déterminant | élimination de Gauss avec pivot partiel ; chaque échange de lignes change le signe | $`O(n^3)`$ |

### 1.2 Rang, noyau et image — `linear_maps.py`

- `matrix_rank` : rang par élimination de Gauss avec pivot partiel ;
- `matrix_null_space` : base du noyau par Gauss-Jordan, construite à partir des variables libres ;
- `matrix_column_space` : base de l'image, formée des colonnes pivots de la matrice d'origine.

Les tests vérifient le **théorème du rang**, $`\mathrm{rang}(A) + \dim\ker(A) = n`$, et que chaque vecteur renvoyé vérifie $`Av \approx 0`$.

La tolérance utilisée est **relative à l'échelle de la matrice** ($`10^{-12} \times \max_{ij}|a_{ij}|`$) : multiplier la matrice par une constante ne change pas le résultat, et un test le vérifie. Une matrice mal conditionnée peut toutefois rester délicate (§2).

### 1.3 Changement de base et matrices semblables — `change_of_basis.py`

Une même transformation linéaire s'écrit différemment selon la base choisie. Si $`P`$ est la matrice de passage, la transformation $`A`$ s'écrit dans la nouvelle base

```math
A' = P^{-1} A P .
```

`similarity_transform` calcule $`A'`$ **sans jamais former $`P^{-1}`$** : elle résout des systèmes linéaires par Gauss avec pivot partiel, ce qui est plus stable et moins coûteux. Les tests vérifient que la trace, le déterminant et le rang ne changent pas.

**Limite :** `change_of_basis_matrix` ne vérifie pas que les vecteurs fournis forment bien une base. Une famille liée n'est détectée qu'au moment de résoudre le système, dans `standard_to_coordinates` ou `similarity_transform`.

Deux exemples avec la base $`B' = \lbrace (1,1), (1,-1)\rbrace`$ :

| Transformation | Base canonique | Base $`B'`$ |
|---|---|---|
| Rotation de 90° | $`\begin{pmatrix} 0 & -1 \cr  1 & 0 \end{pmatrix}`$ | $`\begin{pmatrix} 0 & 1 \cr  -1 & 0 \end{pmatrix}`$ |
| Projection sur l'axe des abscisses | $`\begin{pmatrix} 1 & 0 \cr  0 & 0 \end{pmatrix}`$ | $`\begin{pmatrix} 0{,}5 & 0{,}5 \cr  0{,}5 & 0{,}5 \end{pmatrix}`$ |

Les matrices changent, mais la transformation géométrique reste la même. Dans la base $`B'`$, la rotation tourne dans l'autre sens, parce que $`B'`$ est orientée dans le sens inverse de la base canonique (son déterminant vaut $`-2`$).

---

## 2. Inverse et conditionnement

- Une matrice carrée est inversible si et seulement si son déterminant est non nul. En calcul flottant, la singularité est détectée à partir des valeurs singulières et d'une tolérance liée à la précision machine.
- Le **nombre de conditionnement** $`\kappa(A) = \Vert A\Vert _2 \thinspace  \Vert A^{-1}\Vert _2`$ mesure à quel point la solution de $`Ax = b`$ est sensible aux perturbations de $`b`$. Il vaut l'infini pour une matrice singulière (`matrix_condition_number`).
- `solve_linear_system` résout $`Ax = b`$ **sans calculer l'inverse**, ce qui est plus précis et moins coûteux.

---

## 3. Matrices creuses : formats, temps et mémoire

### 3.1 Trois formats

| Format | Ce qui est stocké | Point fort |
|---|---|---|
| COO | valeur, ligne et colonne de chaque non-zéro | construction facile |
| CSR | valeurs, indices de colonne, un pointeur de début par ligne | parcours par lignes, produit matrice-vecteur |
| CSC | comme CSR, mais par colonnes | parcours par colonnes |

### 3.2 Implémentation du produit CSR — `csr_implementation.py`

Pour chaque ligne $`i`$, le produit ne parcourt que ses valeurs non nulles :

```math
y_i = \sum_{k = \text{indptr}[i]}^{\text{indptr}[i+1]-1} \text{data}[k]\medspace  x_{\text{indices}[k]}
```

Deux versions sont implémentées :
- `csr_matvec` : boucles Python ;
- `csr_matvec_vectorized` : NumPy, avec `np.repeat` pour associer chaque valeur à sa ligne et `np.bincount` pour sommer par ligne.

Les deux versions vérifient la cohérence des tableaux CSR (pointeurs croissants, indices dans les bornes) et coïncident avec SciPy à $`10^{-12}`$ près.

**Ce que montrent les premiers benchmarks** (matrices à 5 % de densité) : SciPy est nettement plus rapide que les deux implémentations maison. La version vectorisée ne gagne pas toujours, parce que la conversion des listes Python en tableaux NumPy coûte cher.

### 3.3 Densité de bascule en mémoire : un calcul exact

Pour une matrice $`n \times n`$ de densité $`d`$, avec des valeurs en `float64` (8 octets) et des indices en `int32` (4 octets) :

| Format | Mémoire |
|---|---|
| Dense | $`8n^2`$ |
| COO | $`16\thinspace  d\thinspace  n^2`$ (une valeur et deux indices par non-zéro) |
| CSR / CSC | $`12\thinspace  d\thinspace  n^2 + 4(n+1)`$ (une valeur et un indice par non-zéro, plus les pointeurs) |

En égalant ces expressions à la mémoire dense, on obtient les bascules :

```math
d^*_{\text{COO}} = \frac{1}{2},
\qquad
d^*_{\text{CSR}} = \frac{2}{3} - \frac{n+1}{3n^2} \approx \frac{2}{3}.
```

Les mesures portent sur les tableaux internes de chaque format, avec `.nbytes` : `data`, `row` et `col` pour COO ; `data`, `indices` et `indptr` pour CSR et CSC. Elles ne comptent pas la mémoire totale du processus Python. Ces mesures (tailles 500, 1 000 et 2 000, densités de 1 à 100 %) suivent exactement ces formules : CSR occupe $`1{,}5\thinspace d`$ fois la mémoire dense, COO $`2\thinspace d`$ fois, pour les trois tailles. Avec la grille de densités testée, la bascule se situe donc **entre 40 et 60 % pour COO** et **entre 60 et 80 % pour CSR et CSC**, quelle que soit la taille.

<p align="center">
  <img src="docs/figures/benchmark_memory.png" width="85%" alt="Mémoire des formats Dense, COO, CSR et CSC selon la densité">
</p>

### 3.4 Densité de bascule en temps : une mesure

Le produit matrice-vecteur dense (NumPy) est comparé au produit CSR (SciPy). Protocole : tailles 500, 1 000 et 2 000 ; densités de 8 à 22 % ; 5 échauffements puis 50 mesures par méthode, en alternant l'ordre des méthodes ; on retient la médiane.

| Taille | CSR plus rapide jusqu'à | Dense plus rapide à partir de |
|---|---:|---:|
| 500 × 500 | 12 % | 14 % |
| 1 000 × 1 000 | 10 % | 12 % |
| 2 000 × 2 000 | 12 % | 14 % |

Contrairement à la mémoire, aucune formule simple ne donne ce seuil. Le produit dense lit la mémoire de façon continue et profite pleinement du processeur, alors que le produit CSR fait des accès indirects (`x[indices[k]]`). Chaque opération CSR coûte donc plusieurs fois plus cher qu'une opération dense. Ces seuils dépendent du matériel et des versions des bibliothèques.

**À retenir :** le temps bascule vers 12 % de densité et la mémoire vers 67 %. Entre les deux, choisir CSR revient à économiser de la mémoire au prix d'un calcul plus lent.

---

## 4. Application à un graphe réel : Email-Eu-core

Le jeu de données [Email-Eu-core](https://snap.stanford.edu/data/email-Eu-core.html) (SNAP, Stanford) décrit les e-mails échangés entre les membres d'une institution de recherche européenne.

| Caractéristique | Valeur |
|---|---:|
| Sommets | 1 005 |
| Arêtes orientées distinctes | 25 571 (dont 642 boucles) |
| Densité de la matrice d'adjacence | 2,53 % |

### 4.1 Mémoire

| | Dense | CSR |
|---|---:|---:|
| Mémoire | 8 080 200 octets | 417 184 octets |
| Rapport | — | **19,4 fois moins** |

Les deux représentations sont exactement égales (`numpy.array_equal`).

NetworkX construit ici une matrice CSR avec des indices en **`int64`**, contrairement aux benchmarks du §3 (`int32`). Avec des indices sur 32 bits, largement suffisants pour 1 005 sommets, la matrice ne pèserait que 310 876 octets, soit **26 fois moins** que la matrice dense.

### 4.2 Analyse spectrale

Pour étudier la structure du graphe, on le rend non orienté avec $`A_{\text{sym}} = \max(A, A^T)`$ et on retire les boucles. Il compte alors **20 composantes connexes** : une composante principale de 986 sommets et 19 sommets isolés. Comme prévu par la théorie, la valeur propre 0 du Laplacien a une multiplicité égale au nombre de composantes, ce qui a été vérifié numériquement. L'analyse porte ensuite sur la composante principale.

Deux Laplaciens sont comparés (`spectral_analysis.py`, valeurs propres calculées avec `scipy.sparse.linalg.eigsh`) :

```math
L = D - A_{\text{sym}}
\qquad\qquad
L_{\text{norm}} = I - D^{-1/2} A_{\text{sym}} D^{-1/2}
```

où $`D`$ est la matrice diagonale des degrés. Chaque sommet est représenté dans le plan par les coordonnées des deux vecteurs propres associés aux deux plus petites valeurs propres non nulles.

| | Laplacien combinatoire | Laplacien normalisé |
|---|---:|---:|
| Plus petite valeur propre | $`2{,}2\times10^{-14}`$ (nulle numériquement) | nulle |
| 2ᵉ et 3ᵉ valeurs propres | 0,5641 et 0,6939 | 0,2121 et 0,2639 |

<p align="center">
  <img src="docs/figures/spectral_embedding_combinatorial.png" width="48%" alt="Projection spectrale avec le Laplacien combinatoire">
  <img src="docs/figures/spectral_embedding_normalized.png" width="48%" alt="Projection spectrale avec le Laplacien normalisé">
  <br><em>À gauche, le Laplacien combinatoire : presque tous les sommets sont écrasés au centre. À droite, le Laplacien normalisé : les coordonnées sont bien réparties.</em>
</p>

**Mesurer la localisation.** Pour un vecteur propre unitaire $`v`$, l'*Inverse Participation Ratio* et le support effectif valent

```math
\text{IPR}(v) = \sum_i v_i^4,
\qquad
N_{\text{eff}}(v) = \frac{1}{\text{IPR}(v)} .
```

$`N_{\text{eff}}`$ compte approximativement le nombre de sommets sur lesquels le vecteur est réparti : il vaut 1 si le vecteur est concentré sur un seul sommet, et $`n`$ s'il est uniforme.

| | Combinatoire | Normalisé | Rapport |
|---|---:|---:|---:|
| Support effectif, vecteur 1 | 4,9 sommets | 77,2 sommets | × 15,7 |
| Support effectif, vecteur 2 | **1,2 sommet** | 67,9 sommets | × 57 |

Avec le Laplacien combinatoire, le deuxième vecteur propre est presque entièrement porté par **un seul sommet** : la projection ne montre alors qu'un sommet périphérique, et pas la structure du graphe. C'est un phénomène connu sur les graphes dont les degrés sont très inégaux, et la normalisation par $`D^{-1/2}`$ le corrige. Une meilleure répartition ne prouve toutefois pas une meilleure détection des communautés. Pour l'évaluer, il faudrait comparer les groupes obtenus aux départements réels, que SNAP fournit avec ce jeu de données (§6).

---

## 5. Validation

- **121 tests automatisés** (`pytest`). Ils comparent les résultats à NumPy et à SciPy, couvrent les cas limites (matrices vides, singulières, rectangulaires, lignes CSR vides), et vérifient des propriétés mathématiques : théorème du rang, invariance par changement d'échelle et par similitude, conversions de base aller-retour.
- **`mypy --strict`** : aucune erreur sur les 16 fichiers.
- **`ruff`** : aucune erreur.
- **Python 3.12 et plus** : un `from __future__ import annotations` permet aux annotations NetworkX de fonctionner avant Python 3.14.
- Les tests ne nécessitent pas les données brutes : ils passent sur un clone neuf du dépôt.

---

## 6. Limites et pistes

**Limites**

- Les matrices des benchmarks sont aléatoires, avec des non-zéros répartis uniformément. Les vraies matrices creuses (graphes, maillages) ont des structures particulières (blocs, quelques lignes très remplies) qui modifient les performances.
- Les seuils de temps dépendent de la machine, et la grille de densités (pas de 2 %) ne permet que de les encadrer.
- Seul le produit matrice-vecteur est mesuré. Le produit matrice-matrice ou la résolution de systèmes donneraient d'autres seuils.

**Pistes**

1. Évaluer les communautés obtenues par clustering spectral (k-means sur les vecteurs propres) en les comparant aux 42 départements fournis par SNAP, avec l'indice de Rand ajusté (ARI).
2. Mesurer la bascule de temps sur la matrice du graphe réel et sur des matrices structurées, et pas seulement aléatoires.
3. Étendre les benchmarks au produit matrice-matrice et aux solveurs creux.

---

## 7. Installation et reproduction

Python ≥ 3.12.

```bash
git clone https://github.com/RDENOUX7/sparse-vs-dense.git
cd sparse-vs-dense
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

**Données.** Le graphe n'est pas versionné : il faut le télécharger une fois.

```bash
mkdir -p data/raw
wget https://snap.stanford.edu/data/email-Eu-core.txt.gz -P data/raw/
gzip -dk data/raw/email-Eu-core.txt.gz
```

**Expériences et figures.**

```bash
python scripts/experiments/benchmark_csr.py             # benchmarks → data/processed/*.csv
python scripts/visualization/plot_benchmarks.py         # figures temps et mémoire
python scripts/visualization/plot_spectral_embedding.py # projections spectrales
```

**Contrôles qualité.**

```bash
python -m pytest -v
python -m mypy --strict src tests scripts
python -m ruff check .
```

### Organisation

```text
sparse-vs-dense/
├── src/sparse_vs_dense/
│   ├── matrix_operations.py    # produit, trace, déterminant, conditionnement
│   ├── linear_maps.py          # rang, noyau, image
│   ├── change_of_basis.py      # matrices de passage, similitude
│   ├── csr_implementation.py   # produit matrice-vecteur CSR (Python, NumPy)
│   ├── graph.py                # chargement du graphe, matrice d'adjacence
│   └── spectral_analysis.py    # Laplaciens, plongement spectral
├── scripts/
│   ├── experiments/benchmark_csr.py
│   └── visualization/          # figures
├── tests/                      # 121 tests
├── data/processed/             # résultats des benchmarks (CSV)
└── docs/figures/
```

## Licence

[MIT](LICENSE) — © 2026 Raphaël Denoux.
