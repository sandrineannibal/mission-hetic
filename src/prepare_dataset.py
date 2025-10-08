#!/usr/bin/env python3
import json, os, re, numpy as np, pandas as pd
from unidecode import unidecode

RAW_PATH = os.path.join("..","data","raw","data_train.json")
OUT_PATH = os.path.join("..","data","processed","data_train_ready.csv")
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

def clean_text(t):
    t = str(t).lower()
    t = unidecode(t)
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

with open(RAW_PATH,"r",encoding="utf-8") as f:
    data = json.load(f)

rows=[]
for tid,teacher in enumerate(data):
    desc = teacher.get("description","")
    city = teacher.get("city","inconnu")
    diplomas = teacher.get("diplomas",[])
    exps = teacher.get("experiences",[])
    courses = teacher.get("pastCourses",[])
    for c in courses:
        rows.append({
            "teacher_id":tid,
            "city":city,
            "description":desc,
            "diplomas_count":len(diplomas),
            "experiences_count":len(exps),
            "past_courses_count":len(courses),
            "course_title":c.get("title",""),
            "course_code":c.get("course_code",""),
            "course_rating":c.get("numberOfStars",np.nan)
        })

df=pd.DataFrame(rows).dropna(subset=["course_rating"]).reset_index(drop=True)

# --- Nettoyage texte ---
for col in ["description","course_title","city"]:
    df[col]=df[col].fillna("inconnu").apply(clean_text)

# --- Features texte ---
df["desc_len"]=df["description"].str.len()
df["desc_words"]=df["description"].str.split().apply(len)
df["desc_avg_word_len"]=df["description"].apply(lambda x: np.mean([len(w) for w in x.split()]) if isinstance(x,str) else 0)
df["title_len"]=df["course_title"].str.len()
df["title_words"]=df["course_title"].str.split().apply(len)

# --- Stats par enseignant ---
df["teacher_avg_rating"]=df.groupby("teacher_id")["course_rating"].transform("mean")
df["teacher_std_rating"]=df.groupby("teacher_id")["course_rating"].transform("std").fillna(0)
df["teacher_median_rating"]=df.groupby("teacher_id")["course_rating"].transform("median")
df["teacher_min_rating"]=df.groupby("teacher_id")["course_rating"].transform("min")
df["teacher_max_rating"]=df.groupby("teacher_id")["course_rating"].transform("max")

# --- Encodages de fréquence / cible ---
df["city_freq"]=df["city"].map(df["city"].value_counts(normalize=True))
df["course_code_freq"]=df["course_code"].map(df["course_code"].value_counts(normalize=True))
city_mean=df.groupby("city")["course_rating"].mean().to_dict()
course_mean=df.groupby("course_code")["course_rating"].mean().to_dict()
df["city_target_mean"]=df["city"].map(city_mean)
df["course_target_mean"]=df["course_code"].map(course_mean)

# --- Sauvegarde ---
df.to_csv(OUT_PATH,index=False,encoding="utf-8")
print(f"✅ Dataset prêt : {OUT_PATH} ({df.shape[0]} lignes, {df.shape[1]} colonnes)")
