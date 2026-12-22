# Sparse vs Dense

Comparaison des matrices denses et creuses en algèbre linéaire, avec des applications aux graphes et à la Data Science.

## Objectif du projet

Ce projet étudie les différences entre les représentations matricielles denses et creuses, notamment en matière de stockage mémoire et de performances de calcul.

**Question centrale : à partir de quelle densité une matrice dense devient-elle plus intéressante qu'une matrice creuse ?**

Le projet combine des fondements d'algèbre linéaire, des implémentations Python et des expériences numériques.

## Objectifs pédagogiques

- Comprendre les opérations matricielles et leur complexité.
- Interpréter une matrice comme une application linéaire.
- Étudier le noyau, l'image et les changements de base.
- Comprendre l'inversion et le conditionnement des matrices.
- Comparer les formats de stockage COO, CSR et CSC.
- Implémenter un produit matrice-vecteur au format CSR.
- Manipuler des graphes et leurs matrices d'adjacence.
- Étudier le spectre du Laplacien d'un graphe.

## Organisation

```text
sparse-vs-dense/
├── README.md
├── pyproject.toml
├── src/
│   └── sparse_vs_dense/
│       ├── __init__.py
│       ├── matrix_operations.py
│       ├── linear_maps.py
│       ├── change_of_basis.py
│       ├── csr_implementation.py
│       ├── graph.py
│       └── spectral_analysis.py
├── scripts/
│   ├── experiments/
│   │   └── benchmark_csr.py
│   └── visualization/
│       ├── plot_benchmarks.py
│       └── plot_spectral_embedding.py
├── tests/
│   ├── test_matrix_operations.py
│   ├── test_linear_maps.py
│   ├── test_change_of_basis.py
│   ├── test_csr_implementation.py
│   ├── test_graph.py
│   └── test_spectral_analysis.py
├── data/
│   ├── raw/
│   └── processed/
│       ├── benchmark_performance.csv
│       └── benchmark_memory.csv
└── docs/
    └── figures/
        ├── benchmark_performance.png
        ├── benchmark_memory.png
        ├── spectral_embedding_combinatorial.png
        └── spectral_embedding_normalized.png
```

- `src/` : code Python du projet.
- `scripts/experiments/` : expériences de performance et de mémoire.
- `scripts/visualization/` : génération des graphiques.
- `tests/` : tests automatisés.
- `data/raw/` : données brutes du graphe.
- `data/processed/` : résultats expérimentaux au format CSV.
- `docs/figures/` : graphiques et visualisations.

## Technologies

- Python
- NumPy
- SciPy
- NetworkX
- Matplotlib
- Pytest
- Hypothesis
- Mypy
- Ruff

## Installation

Le projet nécessite Python 3.12 ou supérieur.

Depuis la racine du dépôt, créer et activer un environnement virtuel :

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Mettre à jour pip et installer le projet avec ses dépendances de développement :

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

L'installation en mode éditable permet d'utiliser directement les modules du projet sans avoir à les réinstaller après chaque modification.

## Travaux réalisés

### 1. Opérations matricielles

Module : `src/sparse_vs_dense/matrix_operations.py`

Trois opérations ont été implémentées sans utiliser directement les fonctions matricielles de NumPy :

**Multiplication matricielle**
- Implémentation avec trois boucles imbriquées.
- Gestion des matrices carrées et rectangulaires.
- Vérification de la compatibilité des dimensions.
- Complexité temporelle : O(n³) pour deux matrices carrées de taille n.

**Trace d'une matrice**
- Calcul de la somme des éléments diagonaux.
- Vérification que la matrice est non vide et carrée.
- Complexité temporelle : O(n).

**Déterminant**
- Calcul par élimination de Gauss avec pivot partiel.
- Gestion des échanges de lignes et du signe du déterminant.
- Détection des matrices singulières.
- Complexité temporelle : O(n³).

#### Tests et validation des opérations matricielles

Les tests couvrent notamment :
- Les matrices carrées et rectangulaires.
- Les dimensions incompatibles.
- Les matrices vides et non carrées.
- Les matrices singulières.
- Les échanges de lignes nécessaires au pivotement.
- Les matrices de dimension 1.

Les résultats des trois opérations sont également comparés aux résultats de référence de NumPy.


### 2 Applications linéaires : rang, noyau et image

#### Fonctions implémentées

Le module `linear_maps.py` contient trois fonctions :

- `matrix_rank(matrix)` : calcule le rang d'une matrice par élimination de Gauss avec pivot partiel.
- `matrix_null_space(matrix)` : calcule une base du noyau par élimination de Gauss-Jordan. Les variables libres permettent de construire les vecteurs de la base.
- `matrix_column_space(matrix)` : calcule une base de l'image en identifiant les colonnes pivot, puis en récupérant les colonnes correspondantes dans la matrice originale.

Les fonctions vérifient que les matrices sont non vides et rectangulaires. Elles préservent les matrices fournies en entrée.

#### Validation mathématique

Les tests vérifient notamment :

- Les matrices de rang plein, de rang nul et de rang intermédiaire.
- Les matrices rectangulaires et les colonnes linéairement dépendantes.
- La validité des vecteurs du noyau : chaque vecteur retourné vérifie mathématiquement `A × v ≈ 0`.
- L'invariance du noyau lors d'un changement d'échelle global non nul.
- Le théorème du rang :

  `rang(A) + dim(ker(A)) = nombre de colonnes de A`

#### Limites numériques

Les algorithmes utilisent une tolérance relative à l'échelle maximale des coefficients, avec une valeur de référence de `1e-12`.

Cette approche améliore le comportement face aux changements d'échelle globaux, mais ne garantit pas une précision universelle pour les matrices mal conditionnées. Le conditionnement sera étudié dans la suite du cours.

### 3 Changement de base et coordonnées

Le module `change_of_basis.py` permet de construire une matrice de passage et de convertir les coordonnées d'un vecteur entre une base quelconque et la base canonique.

Fonctions implémentées :
- `change_of_basis_matrix` : construit la matrice de passage à partir des vecteurs d'une base.
- `coordinates_to_standard` : convertit les coordonnées d'un vecteur vers la base canonique.
- `standard_to_coordinates` : convertit les coordonnées depuis la base canonique vers une base donnée.
- `_solve_linear_system` : résout un système linéaire par élimination de Gauss avec pivot partiel.

Validations réalisées :
- Bases canoniques et bases personnalisées.
- Conversion en deux et trois dimensions.
- Vérification des dimensions.
- Rejet des bases singulières lors de la conversion inverse.
- Tests de conversion aller-retour.
- Vérification de la préservation des données d'origine.

Les tests automatisés passent. Mypy en mode strict et Ruff ne signalent aucune erreur.

Limite actuelle : la validité d'une base n'est pas vérifiée directement lors de la construction de la matrice de passage. Une base singulière est détectée lors de la résolution du système linéaire.

### 4 Matrices semblables

Implémentation de `similarity_transform` dans `change_of_basis.py`.

Cette fonction permet de représenter une transformation linéaire dans une nouvelle base en appliquant :

A' = P⁻¹AP

L'inverse de la matrice de passage n'est pas calculé explicitement. Le calcul utilise la résolution de systèmes linéaires par élimination de Gauss avec pivot partiel.

Validations réalisées :
- Transformation dans une base personnalisée.
- Conservation de la matrice dans la base canonique.
- Rejet des dimensions incompatibles.
- Rejet des bases singulières.
- Conservation de la trace, du déterminant et du rang.
- Comparaison numérique avec les résultats attendus.

Les tests automatisés passent. Mypy en mode strict et Ruff ne signalent aucune erreur.

### 5 - Rotation et projection dans différentes bases

Les transformations linéaires peuvent être représentées dans différentes bases.
Leur représentation matricielle change selon la base choisie, mais la transformation
géométrique reste identique.

Deux exemples ont été étudiés et testés :

- **Rotation de 90° dans le sens antihoraire** :
  - Base canonique : `[[0, -1], [1, 0]]`
  - Base B' : `[[0, 1], [-1, 0]]`

- **Projection orthogonale sur l'axe des abscisses** :
  - Base canonique : `[[1, 0], [0, 0]]`
  - Base B' : `[[0.5, 0.5], [0.5, 0.5]]`

Les transformations dans la nouvelle base sont calculées avec
`similarity_transform`, qui applique la relation :

\[
A' = P^{-1}AP
\]

L'implémentation évite de calculer explicitement l'inverse de P et utilise
la résolution de systèmes linéaires.

Les tests vérifient les représentations attendues dans les deux bases.


## 6 Inverse et conditionnement

### Objectifs

- Comprendre les conditions d'existence d'une matrice inverse.
- Comprendre pourquoi il est préférable de résoudre un système linéaire plutôt que de calculer explicitement une inverse.
- Mesurer la sensibilité d'un système linéaire grâce au nombre de conditionnement.

### Implémentations

Dans `src/sparse_vs_dense/matrix_operations.py` :

- `matrix_condition_number(matrix)` : calcule le nombre de conditionnement selon la norme 2 avec `numpy.linalg.cond`.
- Détection numérique des matrices singulières à partir des valeurs singulières et d'une tolérance liée à la précision machine.
- `solve_linear_system(matrix, vector)` : résout un système linéaire avec `numpy.linalg.solve`, sans calculer explicitement la matrice inverse.

### Concepts étudiés

- Une matrice carrée est inversible si et seulement si son déterminant est non nul.
- Le nombre de conditionnement mesure la sensibilité de la solution aux perturbations.
- Un grand conditionnement indique un système mal conditionné.
- Une matrice singulière possède un nombre de conditionnement théoriquement infini.
- La détection numérique de la singularité dépend de la précision flottante et de la tolérance choisie.

### Validation

- Tests du conditionnement : matrice identité, matrice mal conditionnée, matrice singulière et dimensions invalides.
- Tests de résolution : système classique, matrice singulière et dimensions incompatibles.
- Mypy strict : aucune erreur.
- Ruff : aucune erreur.



## 7 Matrices creuses

### Concepts étudiés

Les matrices creuses contiennent une majorité de valeurs nulles. Leur stockage spécialisé permet de réduire la mémoire utilisée et d'éviter certaines opérations inutiles.

Trois formats ont été étudiés :

- COO (Coordinate) : stocke les coordonnées ligne, colonne et les valeurs non nulles.
- CSR (Compressed Sparse Row) : stocke les valeurs non nulles, les indices de colonnes et les pointeurs de lignes.
- CSC (Compressed Sparse Column) : stocke les valeurs non nulles, les indices de lignes et les pointeurs de colonnes.

Chaque format possède des avantages selon les opérations effectuées :
- COO facilite la construction des matrices.
- CSR est adapté au parcours des lignes et au produit matrice-vecteur.
- CSC est adapté au parcours des colonnes.

### Implémentation CSR

Dans `src/sparse_vs_dense/csr_implementation.py` :

- `csr_matvec(data, indices, indptr, vector)` : réalise manuellement le produit d'une matrice CSR par un vecteur dense.
- `csr_matvec_vectorized(data, indices, indptr, vector)` : réalise le même calcul avec NumPy, en utilisant notamment `np.repeat` et `np.bincount`.
- Validation des dimensions et de la cohérence des tableaux CSR.
- Parcours des seules valeurs non nulles.

### Validation

Dans `tests/test_csr_implementation.py` :

- Tests du produit matrice-vecteur.
- Tests des lignes vides et des matrices entièrement nulles.
- Tests de validation des structures CSR.
- Comparaison avec `scipy.sparse.csr_matrix.dot()`.
- Vérification de la cohérence entre les implémentations Python et NumPy.
- Tolérance numérique de `1e-12`.

### Benchmark des performances

Le script `scripts/experiments/benchmark_csr.py` compare plusieurs méthodes :

- Multiplication dense avec NumPy.
- Multiplication CSR avec notre implémentation Python.
- Multiplication CSR avec notre implémentation vectorisée NumPy.
- Multiplication CSR avec SciPy.

Les premières expériences utilisent des matrices carrées de différentes tailles et une densité cible de 5 %.

Les résultats montrent notamment que :
- La multiplication dense peut être plus rapide que CSR pour de petites matrices.
- SciPy est nettement plus performant que nos implémentations CSR en Python.
- La vectorisation NumPy ne garantit pas un gain de performance lorsque les conversions et allocations de tableaux sont incluses.

### Seuil de bascule entre Dense et CSR

Une expérience complémentaire compare la multiplication dense NumPy et la multiplication CSR SciPy selon la densité.

Protocole :
- Tailles : 500 × 500, 1 000 × 1 000 et 2 000 × 2 000.
- Densités explorées : de 8 % à 22 %.
- 5 échauffements par méthode.
- 50 mesures par méthode, en alternant leur ordre.
- Médiane des temps d'exécution.

Résultats expérimentaux :

| Taille | Intervalle de bascule observé |
|---|---:|
| 500 × 500 | entre 12,15 % et 14,13 % |
| 1 000 × 1 000 | entre 9,97 % et 11,98 % |
| 2 000 × 2 000 | entre 11,98 % et 13,99 % |

Ces seuils sont propres à l'environnement et au protocole utilisés. Ils peuvent varier selon le matériel, les bibliothèques et les caractéristiques des matrices.

Ils montrent que le seuil de performance dépend notamment de la taille de la matrice.

![Comparaison des temps de multiplication matrice-vecteur selon la densité](docs/figures/benchmark_performance.png)

Les résultats détaillés sont conservés dans `data/processed/benchmark_performance.csv`. Le script de visualisation est disponible dans `scripts/visualization/plot_benchmarks.py`.

### Comparaison de la mémoire selon le format et la densité

Une seconde expérience compare la mémoire occupée par les formats Dense, COO, CSR et CSC.

**Protocole :**
- Tailles : 500 × 500, 1 000 × 1 000 et 2 000 × 2 000.
- Densités explorées : 1 %, 5 %, 10 %, 20 %, 40 %, 60 %, 80 % et 100 %.
- Mesure de la taille des tableaux NumPy avec `.nbytes`.
- Mémoire Dense : `dense_matrix.nbytes`.
- Mémoire COO : somme de `data.nbytes`, `row.nbytes` et `col.nbytes`.
- Mémoire CSR et CSC : somme de `data.nbytes`, `indices.nbytes` et `indptr.nbytes`.

Les mesures portent sur les tableaux numériques internes aux matrices, et non sur la totalité de la mémoire utilisée par le processus Python.

**Types numériques observés :**
- Valeurs : `float64`, soit 8 octets par valeur.
- Indices et pointeurs : `int32`, soit 4 octets par entier.

**Résultats et observations :**

- Dense conserve une consommation mémoire constante pour une taille donnée, indépendamment de la densité.
- COO consomme davantage de mémoire que CSR et CSC, car il stocke deux indices pour chaque valeur non nulle.
- CSR et CSC présentent la même consommation mémoire dans nos expériences.
- Pour les matrices étudiées, le stockage Dense devient plus économique que COO autour de 50 % de densité.
- Le seuil est proche de 67 % pour CSR et CSC.

Ces seuils sont des estimations dépendant des types numériques et des dimensions des matrices. Ils sont cohérents avec les coûts théoriques de stockage :

- Dense : environ 8 octets par élément.
- COO : environ 16 octets par valeur non nulle.
- CSR et CSC : environ 12 octets par valeur non nulle, auxquels s'ajoute le tableau de pointeurs.

**Seuils observés expérimentalement :**

Sur les densités testées, les changements de compétitivité mémoire sont encadrés par les intervalles suivants :

| Taille | COO | CSR et CSC |
|---|---:|---:|
| 500 × 500 | 20 à 40 % | 20 à 40 % |
| 1 000 × 1 000 | 40 à 60 % | 60 à 80 % |
| 2 000 × 2 000 | 40 à 60 % | 60 à 80 % |

Ces intervalles dépendent de la grille de densités explorée et des dimensions des matrices. Ils sont cohérents avec les estimations théoriques, sans constituer des seuils exacts.

**Visualisation des résultats :**

![Comparaison de la mémoire utilisée par les formats Dense, COO, CSR et CSC selon la densité](docs/figures/benchmark_memory.png)

Les mesures détaillées sont conservées dans `data/processed/benchmark_memory.csv`. Le graphique distingue les trois tailles de matrices afin de faciliter la comparaison entre les formats.

**Conclusion :**

Le format CSR ou CSC permet de réduire considérablement la mémoire pour les matrices peu denses. COO est pratique pour construire une matrice, mais son coût de stockage est supérieur. Lorsque la densité devient élevée, le format Dense peut devenir plus économique.

Ces résultats complètent les benchmarks de temps d'exécution : le meilleur format en vitesse n'est pas nécessairement celui qui minimise la mémoire.

### Application à un graphe réel : Email-Eu-core

Le jeu de données Email-Eu-core, issu du Stanford Network Analysis Project (SNAP), représente un réseau orienté de communications par e-mail.

**Caractéristiques du graphe :**
- 1 005 sommets.
- 25 571 arêtes distinctes.
- 642 boucles (arêtes reliant un sommet à lui-même).
- Graphe orienté et non symétrique.
- Densité de la matrice d'adjacence : 2,5317 %.

Le fichier brut contient une paire d'identifiants par ligne. La matrice d'adjacence est construite au format CSR avec NetworkX et SciPy, en conservant le sens des arêtes et les boucles.

**Comparaison des représentations :**

| Mesure | Dense | CSR |
|---|---:|---:|
| Dimensions | 1 005 × 1 005 | 1 005 × 1 005 |
| Valeurs non nulles | 25 571 | 25 571 |
| Mémoire | 8 080 200 octets | 417 184 octets |

La matrice dense utilise le type `float64`. Pour la matrice CSR :
- `data` : `float64` ;
- `indices` : `int64` ;
- `indptr` : `int64`.

La comparaison des deux représentations avec `numpy.array_equal()` confirme leur égalité exacte.

**Conclusion :**

Sur ce graphe réel, le stockage CSR utilise environ 19,37 fois moins de mémoire que le stockage dense. Cette différence s'explique par la faible densité de la matrice d'adjacence : environ 97,47 % de ses éléments sont nuls.


### Analyse spectrale du graphe

Pour étudier la structure du graphe, la matrice d'adjacence orientée est symétrisée selon la règle :

\[
A_{\mathrm{sym}} = \max(A,A^T)
\]

Les boucles sont ensuite supprimées pour construire les Laplaciens.

L'analyse du graphe non orienté révèle :
- 20 composantes connexes ;
- 19 sommets isolés ;
- une composante principale de 986 sommets.

La multiplicité de la valeur propre nulle du Laplacien est égale au nombre de composantes connexes. Ce résultat a été vérifié numériquement par calcul des valeurs propres de la matrice dense.

L'analyse spectrale est réalisée sur la composante principale de 986 sommets.

#### Laplacien combinatoire

Le premier opérateur étudié est le Laplacien combinatoire :

\[
L = D-A_{\mathrm{sym}}
\]

où $D$ est la matrice diagonale des degrés.

Les trois plus petites valeurs propres calculées sur la composante principale sont :

| Rang | Valeur propre |
|---:|---:|
| 1 | (2{,}17 \times 10^{-14}) |
| 2 | (0{,}5641) |
| 3 | (0{,}6939) |

La première valeur est numériquement nulle. Les deux suivantes sont les plus petites valeurs propres strictement positives.

La projection spectrale en deux dimensions utilise les vecteurs propres associés à ces deux valeurs propres positives.

![Projection spectrale avec le Laplacien combinatoire](docs/figures/spectral_embedding_combinatorial.png)

Cette projection présente une forte concentration des coordonnées sur quelques sommets périphériques. Cette localisation est notamment visible sur le deuxième vecteur propre.

#### Laplacien normalisé

Le deuxième opérateur étudié est le Laplacien normalisé :

\[
L_{\mathrm{norm}} =
I-D^{-1/2}A_{\mathrm{sym}}D^{-1/2}
\]

Il prend en compte les degrés des sommets et permet de limiter l'influence des différences de degré dans l'analyse spectrale.

Les deux plus petites valeurs propres strictement positives obtenues sont :

| Rang | Valeur propre |
|---:|---:|
| 2 | (0{,}2121) |
| 3 | (0{,}2639) |

La projection utilise les vecteurs propres associés à ces deux valeurs propres.

![Projection spectrale avec le Laplacien normalisé](docs/figures/spectral_embedding_normalized.png)

La projection normalisée présente une répartition beaucoup plus étendue des coordonnées. Les vecteurs propres sont moins concentrés sur quelques sommets.

#### Comparaison de la localisation

Pour quantifier la concentration des vecteurs propres, on utilise l'Inverse Participation Ratio (IPR) :

\[
IPR(v)=\sum_{i=1}^{n}v_i^4
\]

pour un vecteur propre normalisé en norme 2.

Le support effectif est défini par :

\[
N_{\mathrm{eff}}(v)=\frac{1}{IPR(v)}
\]

Plus le support effectif est élevé, plus le vecteur propre est réparti sur un grand nombre de sommets.

| Indicateur | Combinatoire | Normalisé |
|---|---:|---:|
| IPR du vecteur 1 | 0,202782 | 0,012949 |
| IPR du vecteur 2 | 0,838849 | 0,014728 |
| Support effectif du vecteur 1 | 4,93 | 77,23 |
| Support effectif du vecteur 2 | 1,19 | 67,90 |

Le Laplacien normalisé réduit fortement la localisation observée avec le Laplacien combinatoire. Le support effectif du premier vecteur propre est multiplié par environ 15,7, et celui du deuxième par environ 57.

Cette comparaison montre que le choix du Laplacien influence fortement la représentation spectrale du graphe.

La meilleure répartition des coordonnées ne garantit toutefois pas, à elle seule, une meilleure détection des communautés. Une analyse complémentaire serait nécessaire pour évaluer cette propriété.


## Expériences réalisées

1. Étude des opérations matricielles.
2. Représentation des applications linéaires.
3. Changements de base et matrices semblables.
4. Inverse, résolution de systèmes linéaires et conditionnement.
5. Étude des formats COO, CSR et CSC.
6. Implémentation manuelle et vectorisée du produit matrice-vecteur CSR.
7. Comparaison des performances et de la mémoire selon la densité.
8. Étude d'un graphe réel : Email-Eu-core.
9. Analyse spectrale des Laplaciens combinatoire et normalisé.

## Validation

Les implémentations numériques sont vérifiées par des tests automatisés et des comparaisons avec des bibliothèques de référence.

L'implémentation CSR maison est comparée à SciPy avec une tolérance numérique de `1e-12`.

Les contrôles qualité comprennent :
- `pytest` pour les tests automatisés.
- `mypy --strict` pour la vérification des types.
- `ruff` pour l'analyse statique et la qualité du code.

Les expériences sont reproductibles à partir des scripts du projet. Les résultats des benchmarks sont conservés au format CSV dans `data/processed/`.

## État du projet

**Phase 7 terminée**

Les fondements mathématiques, les implémentations matricielles, les benchmarks, l'étude du graphe réel et l'analyse spectrale sont réalisés.

Le projet permet notamment de comparer :
- Les performances des matrices denses et creuses.
- Leur consommation mémoire selon leur densité.
- Les représentations spectrales obtenues avec deux Laplaciens différents.

Les seuils observés dépendent de la taille des matrices, des formats et de l'environnement d'exécution.


## Reproduire les expériences

### Télécharger les données

L'analyse spectrale utilise le jeu de données Email-Eu-core, fourni par le projet SNAP de l'université de Stanford.

Depuis la racine du dépôt, exécuter :

```bash
mkdir -p data/raw
wget https://snap.stanford.edu/data/email-Eu-core.txt.gz -P data/raw/
gzip -dk data/raw/email-Eu-core.txt.gz
```

Le fichier décompressé `data/raw/email-Eu-core.txt` est utilisé par le script de visualisation spectrale. Les données brutes ne sont pas suivies par Git et doivent donc être téléchargées séparément.

### Exécuter les benchmarks

Pour mesurer les performances des matrices denses et creuses et comparer leur consommation mémoire :

```bash
python scripts/experiments/benchmark_csr.py
```

Ce script réalise deux expériences :
- Comparaison des temps de calcul entre les matrices denses NumPy et les matrices creuses au format CSR de SciPy.
- Comparaison de la mémoire occupée par les formats Dense, COO, CSR et CSC.

Les résultats sont enregistrés dans `data/processed/benchmark_performance.csv` et `data/processed/benchmark_memory.csv`.

### Générer les visualisations

Après avoir exécuté les benchmarks, générer les graphiques avec :

```bash
python scripts/visualization/plot_benchmarks.py
```

Ce script utilise les fichiers CSV produits par les benchmarks pour créer :
- `docs/figures/benchmark_performance.png`
- `docs/figures/benchmark_memory.png`

Pour reproduire les projections spectrales du graphe Email-Eu-core :

```bash
python scripts/visualization/plot_spectral_embedding.py
```

Ce second script utilise le jeu de données téléchargé précédemment et génère :
- `docs/figures/spectral_embedding_combinatorial.png`
- `docs/figures/spectral_embedding_normalized.png`

Les scripts de visualisation ne relancent pas les benchmarks. Ils utilisent les données déjà présentes.

### Exécuter les tests et les contrôles de qualité

Lancer les tests automatisés :

```bash
python -m pytest -v
```

Vérifier le typage statique avec Mypy :

```bash
python -m mypy --strict src tests scripts
```

Vérifier la qualité du code avec Ruff :

```bash
python -m ruff check .
```

Vérifier la compilation des fichiers Python :

```bash
python -m compileall -q src scripts
```

Le projet compte actuellement 121 tests automatisés. Les contrôles Mypy, Ruff et la compilation sont également validés.

## Licence

Ce projet est distribué sous licence [MIT](LICENSE).

Copyright (c) 2026 Denoux Raphaël.
