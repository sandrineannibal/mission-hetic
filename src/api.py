#!/usr/bin/env python3
import os, joblib, pandas as pd, numpy as np, re
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# === Chargement du modèle ===
MODEL_DIR = os.path.join("..", "outputs", "models")
models = [f for f in os.listdir(MODEL_DIR) if f.endswith("_best.joblib")]
if not models:
    raise FileNotFoundError("Aucun modèle trouvé. Lance d'abord train.py")

MODEL_PATH = os.path.join(MODEL_DIR, models[0])
print(f"✅ Chargement du modèle : {MODEL_PATH}")
model = joblib.load(MODEL_PATH)

# === API ===
app = FastAPI(
    title="HETIC Satisfaction Predictor",
    description="Prévoit la note de satisfaction d’un cours à venir à partir du profil enseignant et du cours.",
    version="2.1"
)

# === Données d’entrée minimales ===
class InputData(BaseModel):
    city: str
    description: str
    diplomas_count: int
    experiences_count: int
    past_courses_count: int
    course_title: str
    course_code: str

# === Nettoyage texte ===
def clean_text(t):
    t = str(t).lower()
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

# === Fonction de génération des features manquantes ===
def enrich_features(df: pd.DataFrame) -> pd.DataFrame:
    df["desc_len"] = df["description"].str.len()
    df["desc_words"] = df["description"].str.split().apply(len)
    df["desc_avg_word_len"] = df["description"].apply(
        lambda x: np.mean([len(w) for w in x.split()]) if isinstance(x, str) else 0
    )
    df["title_len"] = df["course_title"].str.len()
    df["title_words"] = df["course_title"].str.split().apply(len)

    # Colonnes statistiques par enseignant (par défauts neutres)
    df["teacher_avg_rating"] = 4.0
    df["teacher_std_rating"] = 0.5
    df["teacher_median_rating"] = 4.0
    df["teacher_min_rating"] = 3.5
    df["teacher_max_rating"] = 5.0

    # Encodages de fréquence / cible (valeurs moyennes)
    df["city_freq"] = 0.1
    df["course_code_freq"] = 0.1
    df["city_target_mean"] = 4.0
    df["course_target_mean"] = 4.0

    return df

@app.get("/")
def home():
    return {"message": "API HETIC Satisfaction prête 🚀"}

@app.post("/predict")
def predict(data: InputData):
    try:
        d = data.dict()

        # Nettoyage du texte
        for key in ["city", "description", "course_title", "course_code"]:
            d[key] = clean_text(d[key])

        df = pd.DataFrame([d])
        df = enrich_features(df)

        # Ajout des colonnes manquantes attendues par le modèle
        expected_cols = getattr(model, "feature_names_in_", df.columns)
        for col in expected_cols:
            if col not in df.columns:
                df[col] = 0

        pred = model.predict(df)[0]
        return {
            "predicted_rating": round(float(pred), 2),
            "message": "✅ Prédiction réussie !"
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur interne : {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
