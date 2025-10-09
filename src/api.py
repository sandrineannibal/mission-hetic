import os, joblib, pandas as pd, numpy as np, re
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List

# === Détection du chemin absolu du modèle ===
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "outputs", "models")
MODEL_PATH = os.path.join(MODEL_DIR, "rf_best.joblib")

print("✅ Chemin absolu du modèle :", MODEL_PATH)
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"❌ Modèle introuvable à l’emplacement : {MODEL_PATH}")

# === Chargement du modèle ===
model = joblib.load(MODEL_PATH)
print("✅ Modèle Random Forest chargé avec succès")

# === Initialisation API ===
app = FastAPI(
    title="HETIC Satisfaction Predictor",
    description="API conforme au format officiel du challenge Station F - prédiction de la note moyenne.",
    version="4.0"
)

# === CORS Middleware ===
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# === Modèles de données ===
class Diploma(BaseModel):
    level: str
    title: str

class Experience(BaseModel):
    company: str
    title: str
    description: str
    duration: str

class PastCourse(BaseModel):
    title: str
    description: str
    numberOfStars: float

class Professor(BaseModel):
    firstname: str
    lastname: str
    city: str
    description: str
    diplomas: List[Diploma]
    experiences: List[Experience]
    pastCourses: List[PastCourse]

class Course(BaseModel):
    title: str
    description: str

class Payload(BaseModel):
    course: Course
    professor: Professor

# === Nettoyage texte basique ===
def clean_text(t):
    t = str(t).lower()
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()

# === Construction des features ===
def build_features(payload: Payload) -> pd.DataFrame:
    prof = payload.professor
    course = payload.course

    # --- Calcul des features numériques ---
    stars = [c.numberOfStars for c in prof.pastCourses if c.numberOfStars is not None]
    if stars:
        avg_rating = np.mean(stars)
        std_rating = np.std(stars)
        med_rating = np.median(stars)
        min_rating = np.min(stars)
        max_rating = np.max(stars)
    else:
        avg_rating, std_rating, med_rating, min_rating, max_rating = 4.0, 0.5, 4.0, 3.5, 5.0

    desc = clean_text(prof.description)
    title = clean_text(course.title)

    data = {
        "diplomas_count": len(prof.diplomas),
        "experiences_count": len(prof.experiences),
        "past_courses_count": len(prof.pastCourses),
        "desc_len": len(desc),
        "desc_words": len(desc.split()),
        "desc_avg_word_len": np.mean([len(w) for w in desc.split()]) if desc else 0,
        "title_len": len(title),
        "title_words": len(title.split()),
        "teacher_avg_rating": avg_rating,
        "teacher_std_rating": std_rating,
        "teacher_median_rating": med_rating,
        "teacher_min_rating": min_rating,
        "teacher_max_rating": max_rating,
        "city_freq": 0.1,
        "course_code_freq": 0.1,
        "city_target_mean": 4.0,
        "course_target_mean": 4.0
    }

    df = pd.DataFrame([data])

    # --- Harmoniser les colonnes avec celles du modèle ---
    expected_cols = getattr(model, "feature_names_in_", df.columns)
    for col in expected_cols:
        if col not in df.columns:
            df[col] = 0

    return df[expected_cols]

# === Route de test ===
@app.get("/")
def home():
    return {"message": "API HETIC Random Forest prête - endpoint: /api/predict"}

# === Route de prédiction ===
@app.post("/api/predict")
def predict(payload: Payload):
    try:
        df = build_features(payload)
        pred = model.predict(df)[0]
        return {"gradeAverage": round(float(pred), 2)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur interne : {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
