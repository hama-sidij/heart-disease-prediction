# Application de démo : prédiction de maladie cardiaque (Random Forest)
# Lancer depuis la racine du dépôt :  streamlit run app/app.py
import os
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

CAT = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
NUM = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]


@st.cache_resource
def entrainer():
    """Même préparation et même modèle que dans le notebook."""
    candidats = ["data/heart.csv", "../data/heart.csv", "heart.csv"]
    fichier = next(f for f in candidats if os.path.exists(f))
    df = pd.read_csv(fichier)

    # Nettoyage : zéros impossibles
    df = df[df["RestingBP"] > 0].copy()
    df["Cholesterol"] = df["Cholesterol"].replace(0, np.nan)

    # Encodage, séparation 80/20
    df = pd.get_dummies(df, columns=CAT, drop_first=True, dtype=int)
    X = df.drop(columns="HeartDisease").astype(float)
    y = df["HeartDisease"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

    # Imputation (médiane) et standardisation, apprises sur le train
    imp = SimpleImputer(strategy="median")
    X_train[["Cholesterol"]] = imp.fit_transform(X_train[["Cholesterol"]])
    X_test[["Cholesterol"]] = imp.transform(X_test[["Cholesterol"]])
    scaler = StandardScaler()
    X_train[NUM] = scaler.fit_transform(X_train[NUM])
    X_test[NUM] = scaler.transform(X_test[NUM])

    # Entraînement
    modele = RandomForestClassifier(n_estimators=300, random_state=42)
    modele.fit(X_train, y_train)
    pred = modele.predict(X_test)
    scores = {"accuracy": accuracy_score(y_test, pred), "recall": recall_score(y_test, pred)}
    return modele, scaler, list(X.columns), scores


def predire(patient, modele, scaler, colonnes):
    nouveau = pd.DataFrame([patient])
    nouveau = pd.get_dummies(nouveau, columns=CAT, dtype=int)
    nouveau = nouveau.reindex(columns=colonnes, fill_value=0).astype(float)
    nouveau[NUM] = scaler.transform(nouveau[NUM])
    proba = modele.predict_proba(nouveau)[0, 1]
    return proba


st.set_page_config(page_title="Prédiction maladie cardiaque", page_icon="❤️")
st.title("❤️ Prédiction de maladie cardiaque")
st.caption("Projet Machine Learning (ISGA) · modèle : Random Forest · dataset Heart Failure Prediction")

modele, scaler, colonnes, scores = entrainer()

st.subheader("Informations du patient")
c1, c2 = st.columns(2)
with c1:
    age = st.number_input("Âge (années)", 18, 100, 58)
    sex = st.selectbox("Sexe", ["M", "F"], format_func=lambda v: {"M": "Homme", "F": "Femme"}[v])
    cp = st.selectbox("Type de douleur thoracique", ["ASY", "TA", "NAP", "ATA"],
                      format_func=lambda v: {"ASY": "ASY – sans symptôme", "TA": "TA – angine typique",
                                             "NAP": "NAP – douleur non angineuse", "ATA": "ATA – angine atypique"}[v])
    bp = st.number_input("Tension au repos (mm Hg)", 60, 250, 140)
    chol = st.number_input("Cholestérol (mg/dL)", 50, 700, 240)
    fbs = st.selectbox("Glycémie à jeun > 120 mg/dL", [0, 1], format_func=lambda v: "Oui" if v == 1 else "Non")
with c2:
    ecg = st.selectbox("ECG au repos", ["Normal", "ST", "LVH"])
    maxhr = st.number_input("Fréquence cardiaque max", 60, 220, 120)
    angine = st.selectbox("Angine à l'effort", ["N", "Y"], index=1, format_func=lambda v: "Oui" if v == "Y" else "Non")
    oldpeak = st.number_input("Oldpeak (dépression ST)", -3.0, 7.0, 1.5, step=0.1)
    slope = st.selectbox("Pente du segment ST", ["Up", "Flat", "Down"], index=1,
                         format_func=lambda v: {"Up": "Up – montante", "Flat": "Flat – plate", "Down": "Down – descendante"}[v])

if st.button("Prédire", type="primary"):
    patient = {"Age": age, "Sex": sex, "ChestPainType": cp, "RestingBP": bp, "Cholesterol": chol,
               "FastingBS": fbs, "RestingECG": ecg, "MaxHR": maxhr, "ExerciseAngina": angine,
               "Oldpeak": oldpeak, "ST_Slope": slope}
    proba = predire(patient, modele, scaler, colonnes)
    if proba >= 0.5:
        st.error(f"Prédiction : **MALADE (1)** · probabilité de maladie : {proba:.0%}")
    else:
        st.success(f"Prédiction : **SAIN (0)** · probabilité de maladie : {proba:.0%}")
    st.progress(float(proba))

with st.expander("Performance du modèle (jeu de test)"):
    st.write(f"Accuracy : {scores['accuracy']:.1%}  ·  Recall : {scores['recall']:.1%}")

st.info("Outil pédagogique : aide à la décision, il ne remplace jamais un médecin.")
