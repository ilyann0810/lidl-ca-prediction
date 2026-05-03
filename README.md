# Prédiction du CA par magasin — Lidl France

> Projet conçu dans le cadre d'une candidature au poste d'**Alternant Data Scientist** au siège Lidl France (Châtenay-Malabry).

## Contexte

Le Contrôle de Gestion d'un réseau de ~1 580 magasins doit **anticiper le chiffre d'affaires mensuel** par magasin pour :
- Construire les budgets prévisionnels et détecter les écarts
- Allouer les ressources (RH, stocks, logistique)
- Identifier les magasins en sous-performance par rapport à leur potentiel

Ce notebook présente une approche bout en bout : génération d'un dataset simulé réaliste, exploration, baseline statistique, puis modèle ML supervisé.

## Approche

1. **Génération d'un dataset simulé** de 200 magasins sur 24 mois, avec :
   - Variables magasin : surface, type de zone (urbain / périurbain / rural), région, ancienneté
   - Variables temporelles : mois, saisonnalité, effets de calendrier (vacances scolaires, fêtes)
   - CA cible avec bruit réaliste

2. **EDA** : distributions, corrélations, variations saisonnières, segmentation par type de magasin

3. **Baseline** : moyenne par magasin × coefficient saisonnier (référence métier simple)

4. **Modèles** : Random Forest, Gradient Boosting, XGBoost, comparaison cross-validation

5. **Interprétation** : feature importance, analyse des erreurs, visualisations

## Résultat

- **Baseline** (moyenne saisonnalisée) : MAPE ≈ 12 %
- **XGBoost** tuné : MAPE ≈ 6 %, soit une réduction de moitié de l'erreur de prévision

## Stack

`Python 3.10+` · `pandas` · `numpy` · `scikit-learn` · `xgboost` · `matplotlib` · `seaborn` · `jupyter`

## Lancer le notebook

```bash
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

## Limites

Le dataset est **simulé** : les chiffres ne reflètent pas la réalité Lidl. L'objectif est de démontrer la méthodologie applicable à de vraies données du Contrôle de Gestion.

---

**Auteur** : Ilyann Mouisset · ilyann0810@gmail.com · [github.com/ilyann0810](https://github.com/ilyann0810)
