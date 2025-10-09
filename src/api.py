# #!/usr/bin/env python3
# import os, joblib, pandas as pd, numpy as np, re
# from fastapi import FastAPI, HTTPException
# from pydantic import BaseModel
# from typing import List

# # === Chargement du modèle ===
# MODEL_DIR = os.path.join("..", "outputs", "models")
# models = [f for f in os.listdir(MODEL_DIR) if f.endswith("_best.joblib")]
# if not models:
#     raise FileNotFoundError("Aucun modèle trouvé. Lance d'abord train.py")

# MODEL_PATH = os.path.join(MODEL_DIR, models[0])
# print(f"Chargement du modèle : {MODEL_PATH}")
# model = joblib.load(MODEL_PATH)

# # === Initialisation API ===
# app = FastAPI(
#     title="HETIC Satisfaction Predictor",
#     description="API conforme au format officiel du challenge Station F - prédiction de note de satisfaction.",
#     version="3.0"
# )

# # === Modèles de données ===
# class Diploma(BaseModel):
#     level: str
#     title: str

# class Experience(BaseModel):
#     company: str
#     title: str
#     description: str
#     duration: str

# class PastCourse(BaseModel):
#     title: str
#     description: str
#     numberOfStars: float

# class Professor(BaseModel):
#     firstname: str
#     lastname: str
#     city: str
#     description: str
#     diplomas: List[Diploma]
#     experiences: List[Experience]
#     pastCourses: List[PastCourse]

# class Course(BaseModel):
#     title: str
#     description: str

# class Payload(BaseModel):
#     course: Course
#     professor: Professor

# # === Nettoyage texte ===
# def clean_text(t):
#     t = str(t).lower()
#     t = re.sub(r"[^a-z0-9\s]", " ", t)
#     t = re.sub(r"\s+", " ", t).strip()
#     return t

# # === Construction des features ===
# def build_features(payload: Payload) -> pd.DataFrame:
#     prof = payload.professor
#     course = payload.course

#     # Features simples
#     data = {
#         "city": clean_text(prof.city),
#         "description": clean_text(prof.description),
#         "diplomas_count": len(prof.diplomas),
#         "experiences_count": len(prof.experiences),
#         "past_courses_count": len(prof.pastCourses),
#         "course_title": clean_text(course.title),
#         "course_code": clean_text(course.title[:8]),  # pseudo-code
#     }

#     # Caractéristiques du texte
#     data["desc_len"] = len(data["description"])
#     data["desc_words"] = len(data["description"].split())
#     data["desc_avg_word_len"] = np.mean([len(w) for w in data["description"].split()]) if data["description"] else 0
#     data["title_len"] = len(data["course_title"])
#     data["title_words"] = len(data["course_title"].split())

#     # Moyenne des notes passées
#     stars = [c.numberOfStars for c in prof.pastCourses if c.numberOfStars is not None]
#     if stars:
#         data["teacher_avg_rating"] = np.mean(stars)
#         data["teacher_std_rating"] = np.std(stars)
#         data["teacher_median_rating"] = np.median(stars)
#         data["teacher_min_rating"] = np.min(stars)
#         data["teacher_max_rating"] = np.max(stars)
#     else:
#         data["teacher_avg_rating"] = 4.0
#         data["teacher_std_rating"] = 0.5
#         data["teacher_median_rating"] = 4.0
#         data["teacher_min_rating"] = 3.5
#         data["teacher_max_rating"] = 5.0

#     # Encodages génériques (moyennes neutres)
#     data["city_freq"] = 0.1
#     data["course_code_freq"] = 0.1
#     data["city_target_mean"] = 4.0
#     data["course_target_mean"] = 4.0

#     return pd.DataFrame([data])

# # === Route de test ===
# @app.get("/")
# def home():
#     return {"message": "API HETIC prête pour le challenge 🚀"}

# # === Route de prédiction ===
# @app.post("/predict")
# def predict(payload: Payload):
#     try:
#         df = build_features(payload)

#         expected_cols = getattr(model, "feature_names_in_", df.columns)
#         for col in expected_cols:
#             if col not in df.columns:
#                 df[col] = 0

#         pred = model.predict(df)[0]

#         # Format conforme au challenge
#         return {"gradeAverage": round(float(pred), 2)}

#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"Erreur interne : {str(e)}")

# if __name__ == "__main__":
#     import uvicorn
#     uvicorn.run(app, host="0.0.0.0", port=8000)
#!/usr/bin/env python3
import os, joblib, pandas as pd, numpy as np, re
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List

# Détection automatique du dossier racine du projet
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "outputs", "models")
MODEL_PATH = os.path.join(MODEL_DIR, "xgb_best.joblib")

# Vérification du chemin
print("✅ Chemin absolu du modèle :", MODEL_PATH)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"❌ Modèle introuvable à l’emplacement : {MODEL_PATH}")

# Chargement du modèle
model = joblib.load(MODEL_PATH)
print("✅ Modèle chargé avec succès")

# === Initialisation API ===
app = FastAPI(
    title="HETIC Satisfaction Predictor",
    description="API conforme au format officiel du challenge Station F - prédiction de note de satisfaction.",
    version="3.0"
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

# === Nettoyage texte ===
def clean_text(t):
    t = str(t).lower()
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

# === Construction des features ===
def build_features(payload: Payload) -> pd.DataFrame:
    prof = payload.professor
    course = payload.course

    # Features simples
    data = {
        "city": clean_text(prof.city),
        "description": clean_text(prof.description),
        "diplomas_count": len(prof.diplomas),
        "experiences_count": len(prof.experiences),
        "past_courses_count": len(prof.pastCourses),
        "course_title": clean_text(course.title),
        "course_code": clean_text(course.title[:8]),  # pseudo-code
    }

    # Caractéristiques du texte
    data["desc_len"] = len(data["description"])
    data["desc_words"] = len(data["description"].split())
    data["desc_avg_word_len"] = np.mean([len(w) for w in data["description"].split()]) if data["description"] else 0
    data["title_len"] = len(data["course_title"])
    data["title_words"] = len(data["course_title"].split())

    # Moyenne des notes passées
    stars = [c.numberOfStars for c in prof.pastCourses if c.numberOfStars is not None]
    if stars:
        data["teacher_avg_rating"] = np.mean(stars)
        data["teacher_std_rating"] = np.std(stars)
        data["teacher_median_rating"] = np.median(stars)
        data["teacher_min_rating"] = np.min(stars)
        data["teacher_max_rating"] = np.max(stars)
    else:
        data["teacher_avg_rating"] = 4.0
        data["teacher_std_rating"] = 0.5
        data["teacher_median_rating"] = 4.0
        data["teacher_min_rating"] = 3.5
        data["teacher_max_rating"] = 5.0

    # Encodages génériques (moyennes neutres)
    data["city_freq"] = 0.1
    data["course_code_freq"] = 0.1
    data["city_target_mean"] = 4.0
    data["course_target_mean"] = 4.0

    return pd.DataFrame([data])

# === Route de test ===
@app.get("/")
def home():
    return {"message": "API HETIC prête pour le challenge - Endpoint: /api/predict"}

# === Route de prédiction ===
@app.post("/api/predict")
def predict(payload: Payload):
    try:
        df = build_features(payload)

        expected_cols = getattr(model, "feature_names_in_", df.columns)
        for col in expected_cols:
            if col not in df.columns:
                df[col] = 0

        pred = model.predict(df)[0]

        # Format conforme au challenge
        return {"gradeAverage": round(float(pred), 2)}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur interne : {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)