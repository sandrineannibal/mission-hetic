import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
from math import sqrt

# ============================
# 1. Chargement du dataset
# ============================
data_path = "/Users/sandrineannibal/hetic-mission/data/processed/data_train_ready.csv"
df = pd.read_csv(data_path)
print(f"✅ Dataset chargé : {df.shape}")

# ============================
# 2. Définition des features et de la cible
# ============================
target_col = "target"
X = df.drop(columns=[target_col])
y = df[target_col]

# Supprimer les colonnes non numériques (les modèles sklearn ne les acceptent pas)
X = X.select_dtypes(include=[np.number])
print(f"📊 Nombre de features numériques : {X.shape[1]}")

# ============================
# 3. Split train / validation
# ============================
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"📊 Train / Val: {X_train.shape} / {X_val.shape}")

# ============================
# 4. Définition du modèle et de la grille d’hyperparamètres
# ============================
model = RandomForestRegressor(random_state=42, n_jobs=-1)

param_grid = {
    "n_estimators": [200, 500],
    "max_depth": [10, 20, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2"]
}

grid = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=3,
    scoring="r2",
    verbose=1,
    n_jobs=-1
)

# ============================
# 5. Entraînement du modèle
# ============================
print("🔹 Recherche des meilleurs hyperparamètres...")
grid.fit(X_train, y_train)

# ============================
# 6. Évaluation
# ============================
best_model = grid.best_estimator_
y_pred = best_model.predict(X_val)

r2 = r2_score(y_val, y_pred)
rmse = sqrt(mean_squared_error(y_val, y_pred))
mae = mean_absolute_error(y_val, y_pred)

print("\n🏆 Résultats du modèle Random Forest :")
print(f"R² (val) : {r2:.6f}")
print(f"RMSE (val) : {rmse:.6f}")
print(f"MAE (val) : {mae:.6f}")
print(f"✅ Meilleurs hyperparamètres : {grid.best_params_}")

# ============================
# 7. Sauvegarde du modèle
# ============================
model_path = "/Users/sandrineannibal/hetic-mission/outputs/models/best_model_rf.joblib"
joblib.dump(best_model, model_path)
print(f"💾 Modèle sauvegardé sous : {model_path}")
