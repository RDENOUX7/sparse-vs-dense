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
├── .gitignore
├── pyproject.toml
├── src/
│   └── sparse_vs_dense/
├── scripts/
│   ├── data/
│   ├── experiments/
│   └── visualization/
├── tests/
├── data/
└── docs/
    └── figures/
```

- `src/` : code Python réutilisable.
- `scripts/` : expériences, téléchargement et visualisation.
- `tests/` : tests automatisés.
- `data/` : données du projet.
- `docs/figures/` : illustrations et graphiques.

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

Cloner le dépôt puis installer le package et ses dépendances :

```bash
python -m pip install -e ".[dev]"
```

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

### Tests et validation des opérations matricielles

Les tests couvrent notamment :
- Les matrices carrées et rectangulaires.
- Les dimensions incompatibles.
- Les matrices vides et non carrées.
- Les matrices singulières.
- Les échanges de lignes nécessaires au pivotement.
- Les matrices de dimension 1.

Les résultats des trois opérations sont également comparés aux résultats de référence de NumPy.

**État de validation : 19 tests réussis.**

## Expériences prévues

1. Étude des opérations matricielles.
2. Représentation des applications linéaires.
3. Changements de base et matrices semblables.
4. Inverse et conditionnement.
5. Comparaison des formats COO, CSR et CSC.
6. Implémentation manuelle du format CSR.
7. Analyse de graphes réels.
8. Benchmarks mémoire et temps de calcul selon la densité.
9. Analyse spectrale du Laplacien.

## Validation

Les implémentations numériques sont progressivement vérifiées par des tests automatisés et des comparaisons avec des bibliothèques de référence.

L'implémentation CSR maison sera vérifiée par comparaison avec SciPy, avec une tolérance numérique de `1e-12`.

Les benchmarks permettront d'étudier le seuil de densité à partir duquel le stockage dense devient compétitif.

Les contrôles qualité comprennent :
- `pytest` pour les tests automatisés.
- `mypy --strict` pour la vérification des types.
- `ruff` pour l'analyse statique et la qualité du code.

## État du projet

**Phase actuelle : 1.1.3.1, opérations matricielles, trace et déterminant.**

Première étape terminée :
- Multiplication matricielle implémentée.
- Trace implémentée.
- Déterminant implémenté par élimination de Gauss avec pivot partiel.
- 19 tests réussis, dont trois comparaisons avec NumPy.
- Vérification Mypy et Ruff réussie.

**Prochaine étape :** applications linéaires, noyau, image et changements de base.

## Licence

À définir.