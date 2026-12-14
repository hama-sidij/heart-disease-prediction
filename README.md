# Prédiction des maladies cardiaques — Machine Learning

Projet de Machine Learning (ISGA) : prédire si un patient a une maladie cardiaque à partir de 11 mesures cliniques, puis utiliser le modèle dans une application web Streamlit.

**Meilleur modèle : Random Forest — F1 = 90,6 %, recall = 90,2 % sur le jeu de test.**

![Métriques sur le jeu de test](reports/figures/06_metriques.png)

## Le problème

Classification supervisée binaire : `HeartDisease = 1` (malade) ou `0` (sain).
Dans un contexte médical, le **recall** est la métrique prioritaire : rater un patient malade est plus grave qu'une fausse alerte.

## Le dataset

[Heart Failure Prediction](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction) (Kaggle, fedesoriano) : 918 patients, 11 variables + la cible.

| Type | Variables |
|---|---|
| Numériques | Age, RestingBP, Cholesterol, MaxHR, Oldpeak |
| Catégorielles | Sex, ChestPainType, RestingECG, ExerciseAngina, ST_Slope, FastingBS |
| Cible | HeartDisease (508 malades, 410 sains) |

## Démarche

1. **Exploration** : distributions, taux de maladie par catégorie, matrice de corrélation.
2. **Nettoyage** : 172 cholestérols et 1 tension à 0 (valeurs impossibles) — suppression de la ligne `RestingBP = 0`, imputation du cholestérol par la médiane.
3. **Outliers** : détection par Z-score et Isolation Forest, conservés car cliniquement plausibles.
4. **Préparation** : One-Hot Encoding, split 80/20, imputation et standardisation apprises sur le train seulement (pas de fuite de données).
5. **Modèles** : régression logistique, arbre de décision, Random Forest.
6. **Évaluation** : accuracy, précision, recall, F1, matrice de confusion, validation croisée K-Fold (K = 5), diagnostic biais / variance.
7. **Pour aller plus loin** : comparaison avec le Gradient Boosting (Boosting contre Bagging).

## Résultats

| Modèle | Accuracy test | Précision | Recall | F1 | K-Fold (moyenne) |
|---|---|---|---|---|---|
| Régression logistique | 87,5 % | 92,4 % | 86,6 % | 89,4 % | 84,9 % |
| Arbre de décision | 82,6 % | 87,7 % | 83,0 % | 85,3 % | 80,9 % |
| **Random Forest** | **88,6 %** | 91,0 % | **90,2 %** | **90,6 %** | 85,8 % |
| Gradient Boosting | 90,2 % | — | 92,0 % | 92,0 % | 85,7 % |

- La Random Forest atteint 100 % sur le train : un peu de surapprentissage, mais elle reste la meilleure au test parmi les trois modèles principaux.
- Le Gradient Boosting obtient des résultats équivalents au K-Fold, avec moins de surapprentissage : c'est une piste d'amélioration.
- Sur 112 malades du test, la Random Forest en détecte 101 (11 faux négatifs).

![Matrice de confusion](reports/figures/07_confusion.png)

## Structure du dépôt

```
heart-disease-prediction/
├── app/app.py                         # application web Streamlit
├── data/heart.csv                     # dataset
├── notebooks/heart_disease_analysis.ipynb
└── reports/
    ├── figures/                       # graphiques générés par le notebook
    └── presentation.pptx              # présentation du projet
```

## Lancer le projet

```bash
pip install -r requirements.txt

# Notebook
jupyter notebook notebooks/heart_disease_analysis.ipynb

# Application web (depuis la racine du dépôt)
streamlit run app/app.py
```

L'application s'ouvre sur `http://localhost:8501` : on saisit les 11 mesures d'un patient et le modèle renvoie la probabilité de maladie.

## Technologies

Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Streamlit · Jupyter

## Limites

Dataset de petite taille (918 patients). Ce modèle est un outil d'aide à la décision et ne remplace pas un médecin.

## Auteur

Sidi Ould Jekani Hama — étudiant à l'ISGA
