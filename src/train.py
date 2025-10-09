#!/usr/bin/env python3
import os
import pandas as pd
import numpy as np
from math import sqrt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor
import joblib

# --- Chargement du dataset ---
DATA_PATH = os.path.join("..", "data", "processed", "data_train_ready.csv")
df = pd.read_csv(DATA_PATH)
print(f"✅ Dataset chargé : {df.shape}")

# --- Définition des features et de la cible ---
target_col = "target" if "target" in df.columns else "course_rating"
X = df.drop(columns=[target_col])
y = df[target_col]

# --- Split train / validation ---
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"📊 Train / Val: {X_train.shape} {X_val.shape}")

# --- Identification des colonnes numériques et catégorielles ---
num_cols = X.select_dtypes(include=["int64", "float64"]).columns
cat_cols = X.select_dtypes(include=["object"]).columns

# --- Préprocesseur ---
preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
])

# --- Modèles à tester ---
models = {
    "ridge": Ridge(alpha=1.0),
    "rf": RandomForestRegressor(n_estimators=200, random_state=42),
    "knn": KNeighborsRegressor(n_neighbors=10),
    "xgb": XGBRegressor(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    ),
    "mlp": MLPRegressor(hidden_layer_sizes=(128, 64), activation="relu", max_iter=800, random_state=42)
}

results = []

# --- Entraînement et évaluation ---
for name, model in models.items():
    print(f"\n🔹 Entraînement du modèle : {name}")

    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_val)

    # Évaluation
    rmse = sqrt(mean_squared_error(y_val, preds))
    mae = mean_absolute_error(y_val, preds)
    r2 = r2_score(y_val, preds)

    print(f"{name:>6} → RMSE: {rmse:.6f}, MAE: {mae:.6f}, R²: {r2:.6f}")
    results.append({"model": name, "RMSE": rmse, "MAE": mae, "R2": r2, "pipeline": pipe})

# --- Résumé comparatif ---
results_df = pd.DataFrame(results)[["model", "RMSE", "MAE", "R2"]].sort_values(by="R2", ascending=False)
print("\n🏆 Résumé des performances :")
print(results_df.to_string(index=False))

# --- Forçage de la sauvegarde du modèle XGBoost ---
xgb_pipeline = [r["pipeline"] for r in results if r["model"] == "xgb"][0]

OUT_DIR = os.path.join("..", "outputs", "models")
os.makedirs(OUT_DIR, exist_ok=True)
best_model_path = os.path.join(OUT_DIR, "xgb_best.joblib")

joblib.dump(xgb_pipeline, best_model_path)
print(f"\n💾 Modèle XGBoost sauvegardé : {best_model_path}")
print("✅ Modèle forcé : XGBoost (meilleur pour la généralisation)")
