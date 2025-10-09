#!/usr/bin/env python3
import json, os, re, numpy as np, pandas as pd
from unidecode import unidecode

RAW_PATH = os.path.join("..", "data", "raw", "data_train.json")
OUT_PATH = os.path.join("..", "data", "processed", "data_train_ready.csv")
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

# --- Nettoyage de texte ---
def clean_text(t):
    t = str(t).lower()
    t = unidecode(t)
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

# --- Chargement du JSON brut ---
with open(RAW_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

rows = []
for tid, teacher in enumerate(data):
    desc = teacher.get("description", "")
    city = teacher.get("city", "inconnu")
    diplomas = teacher.get("diplomas", [])
    exps = teacher.get("experiences", [])
    courses = teacher.get("pastCourses", [])

    for c in courses:
        rows.append({
            "teacher_id": tid,
            "city": city,
            "description": desc,
            "diplomas_count": len(diplomas),
            "experiences_count": len(exps),
            "past_courses_count": len(courses),
            "course_title": c.get("title", ""),
            "course_code": c.get("course_code", ""),
            "course_rating": c.get("numberOfStars", np.nan)
        })

df = pd.DataFrame(rows).dropna(subset=["course_rating"]).reset_index(drop=True)

# --- Nettoyage des colonnes texte ---
for col in ["description", "course_title", "city"]:
    df[col] = df[col].fillna("inconnu").apply(clean_text)

# --- Features textuelles ---
df["desc_len"] = df["description"].str.len()
df["desc_words"] = df["description"].str.split().apply(len)
df["desc_avg_word_len"] = df["description"].apply(
    lambda x: np.mean([len(w) for w in x.split()]) if isinstance(x, str) else 0
)
df["title_len"] = df["course_title"].str.len()
df["title_words"] = df["course_title"].str.split().apply(len)
df["title_desc_similarity"] = df.apply(
    lambda r: len(set(r["description"].split()) & set(r["course_title"].split())) /
              (len(set(r["course_title"].split())) + 1e-5), axis=1
)
# ---- Nouveaux indicateurs textuels
df["desc_unique_words"] = df["description"].apply(lambda x: len(set(x.split())))
df["title_unique_words"] = df["course_title"].apply(lambda x: len(set(x.split())))

# ---- Ratios
df["desc_word_density"] = df["desc_len"] / (df["desc_words"] + 1)
df["title_word_density"] = df["title_len"] / (df["title_words"] + 1)

# ---- Interaction entre variables
df["exp_per_diploma"] = df["experiences_count"] / (df["diplomas_count"] + 1)
df["courses_per_exp"] = df["past_courses_count"] / (df["experiences_count"] + 1)

# --- Statistiques sur les enseignants ---
df["teacher_avg_rating"] = df.groupby("teacher_id")["course_rating"].transform("mean")
df["teacher_std_rating"] = df.groupby("teacher_id")["course_rating"].transform("std").fillna(0)
df["teacher_median_rating"] = df.groupby("teacher_id")["course_rating"].transform("median")
df["teacher_min_rating"] = df.groupby("teacher_id")["course_rating"].transform("min")
df["teacher_max_rating"] = df.groupby("teacher_id")["course_rating"].transform("max")

# --- Fréquences et moyennes cibles ---
df["city_freq"] = df["city"].map(df["city"].value_counts(normalize=True))
df["course_code_freq"] = df["course_code"].map(df["course_code"].value_counts(normalize=True))
city_mean = df.groupby("city")["course_rating"].mean().to_dict()
course_mean = df.groupby("course_code")["course_rating"].mean().to_dict()
df["city_target_mean"] = df["city"].map(city_mean)
df["course_target_mean"] = df["course_code"].map(course_mean)

# --- Nouveaux indicateurs avancés ---
df["teacher_course_count"] = df.groupby("teacher_id")["course_code"].transform("count")
df["rating_zscore"] = (df["course_rating"] - df["teacher_avg_rating"]) / (df["teacher_std_rating"] + 1e-5)
df["rating_diff_min"] = df["course_rating"] - df["teacher_min_rating"]
df["rating_diff_max"] = df["teacher_max_rating"] - df["course_rating"]
# --- Nouveaux features combinés ---
df["exp_ratio"] = df["experiences_count"] / (df["diplomas_count"] + 1)
df["desc_title_ratio"] = df["desc_words"] / (df["title_words"] + 1)
df["rating_range"] = df["teacher_max_rating"] - df["teacher_min_rating"]
df["teacher_consistency"] = 1 / (df["teacher_std_rating"] + 1e-5)

# --- Interaction entre ville et cours ---
df["city_course_inter"] = df["city_target_mean"] * df["course_target_mean"]

# --- Score global enseignant ---
df["teacher_score_composite"] = (
    df["teacher_avg_rating"] * 0.5
    + df["teacher_median_rating"] * 0.3
    + df["teacher_consistency"] * 0.2
)

# --- Variable cible ---
df.rename(columns={"course_rating": "target"}, inplace=True)

# --- Finalisation ---
df.fillna(0, inplace=True)
df.to_csv(OUT_PATH, index=False, encoding="utf-8")

print(f"✅ Dataset prêt : {OUT_PATH} ({df.shape[0]} lignes, {df.shape[1]} colonnes)")
