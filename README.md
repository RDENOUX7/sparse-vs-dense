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

L'implémentation CSR maison sera vérifiée par comparaison avec SciPy, avec une tolérance numérique de `1e-12`.

Les benchmarks permettront d'étudier le seuil de densité à partir duquel le stockage dense devient compétitif.

## État du projet

**Phase actuelle :** initialisation de l'environnement et de l'architecture.

Les expériences numériques et les résultats seront documentés progressivement.

## Licence

À définir.
