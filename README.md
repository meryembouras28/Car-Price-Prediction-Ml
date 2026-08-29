# Car Price Prediction with Machine Learning

## Overview

Ce projet propose une solution complète de Machine Learning permettant de prédire le prix de vente d'un véhicule d'occasion à partir de ses caractéristiques (année, kilométrage, type de carburant, transmission, etc.). Il a été développé dans le cadre d'un portfolio personnel en Data Science / Machine Learning, avec un objectif de rigueur méthodologique et d'interprétabilité.

## Problem Statement

Le marché de l'automobile d'occasion manque souvent d'outils fiables pour estimer objectivement le prix de revente d'un véhicule. Ce projet répond à la question : **peut-on prédire, de manière fiable, le prix de vente d'un véhicule d'occasion à partir de ses caractéristiques techniques et commerciales ?**

Il s'agit d'un problème de **régression supervisée**, la variable cible (`Selling_Price`) étant continue.

## Dataset

- **Source** : dataset "Car Price Prediction" (CodeAlpha – Task 3)
- **Taille** : 301 lignes, 9 colonnes (299 après suppression de 2 doublons)
- **Variable cible** : `Selling_Price` (prix de vente, en lakhs de roupies indiennes)
- **Variables explicatives** : `Car_Name`, `Year`, `Present_Price`, `Driven_kms`, `Fuel_Type`, `Selling_type`, `Transmission`, `Owner`

## Exploratory Data Analysis

- Aucune valeur manquante détectée.
- 2 lignes dupliquées identifiées et supprimées.
- Distribution du prix asymétrique à droite (skewness ≈ 2.49).
- Forte corrélation entre `Present_Price` et `Selling_Price` (0.88).
- Déséquilibres notables sur certaines variables catégorielles (ex : seulement 2 véhicules au carburant CNG).
- ~5-6% de valeurs aberrantes détectées (méthode IQR) sur le prix, conservées car correspondant à de vrais véhicules haut de gamme.

## Data Preprocessing

- Suppression des doublons exacts.
- Suppression de `Car_Name` (trop de catégories pour un One-Hot Encoding pertinent sur un dataset de cette taille).
- Séparation X / y, puis train/test split (80/20) réalisé **avant** tout encodage pour éviter la fuite de données.
- Encodage des variables catégorielles via `OneHotEncoder` (`ColumnTransformer`).
- Standardisation des variables numériques via `StandardScaler` pour le modèle final (Ridge).

## Feature Engineering

- `Car_Age` : âge du véhicule (dérivé de `Year`), plus interprétable et stable qu'une année absolue.
- `Kms_per_Year` : kilométrage moyen annuel, capturant une notion d'usure relative.
- Variables potentiellement porteuses de fuite de données (`Price_Ratio`, `Depreciation`) explicitement écartées.

## Machine Learning Models

Modèles testés et comparés :
- Baseline (prédiction de la moyenne)
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Ridge Regression (régularisation L2, retenue comme modèle final)

## Model Evaluation

| Modèle | MAE | RMSE | R² |
|---|---|---|---|
| Baseline | 3.327 | 5.077 | -0.000 |
| Random Forest | 1.484 | 3.548 | 0.512 |
| Decision Tree | 1.338 | 2.912 | 0.671 |
| Linear Regression | 1.511 | 2.599 | 0.738 |
| **Ridge (standardisé)** | **1.513** | **2.542** | **0.749** |

## Results

Le modèle final (**Ridge, alpha=10.0, avec StandardScaler**) atteint un **R² de 0.749** sur le jeu de test, avec une erreur moyenne absolue (MAE) d'environ **1.51 lakh ₹**. La régularisation a permis de réduire l'écart de sur-apprentissage entre train et test de 0.168 à 0.154 par rapport à la régression linéaire simple.

## Key Insights

D'après les coefficients standardisés du modèle Ridge, les variables les plus influentes sur le prix de revente sont, dans l'ordre :
1. `Present_Price` (prix du modèle neuf équivalent) — de loin le facteur le plus déterminant
2. `Transmission` (manuelle vs automatique)
3. `Selling_type` (vendeur particulier vs concessionnaire)
4. `Car_Age` (âge du véhicule)
5. `Driven_kms` (kilométrage parcouru)

## Limitations

- Dataset de taille limitée (299 lignes), résultats à confirmer sur un échantillon plus large.
- Sur-apprentissage résiduel malgré la régularisation.
- Variable `Car_Name` non exploitée (trop de catégories pour la taille du dataset).
- Dataset daté (marché indien, jusqu'en 2018) — non directement transposable à un autre marché.

## Future Improvements

- Collecter davantage de données.
- Regrouper `Car_Name` par marque plutôt que par modèle précis.
- Tester Gradient Boosting / HistGradientBoosting avec réglage approfondi.
- Appliquer une transformation logarithmique sur `Selling_Price` pour mieux gérer son asymétrie.

## Technologies Used

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn (OneHotEncoder, StandardScaler, ColumnTransformer, LinearRegression, Ridge/RidgeCV, DecisionTreeRegressor, RandomForestRegressor, GridSearchCV), Jupyter Notebook.

## How to Run

```bash
git clone <url-du-repo>
cd car-price-prediction
python -m venv venv
venv\Scripts\Activate.ps1  
pip install -r requirements.txt
jupyter notebook notebooks/car_price_prediction.ipynb
```