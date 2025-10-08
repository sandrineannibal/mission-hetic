#!/usr/bin/env python3
import os, warnings
warnings.filterwarnings("ignore")

import pandas as pd, numpy as np, joblib
from math import sqrt
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor

def make_ohe():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)

DATA_PATH=os.path.join("..","data","processed","data_train_ready.csv")
df=pd.read_csv(DATA_PATH)
print("✅ Dataset chargé :",df.shape)

X=df.drop(columns=["course_rating"])
y=df["course_rating"].astype(float)

num_cols=[c for c in [
    "diplomas_count","experiences_count","past_courses_count",
    "desc_len","desc_words","desc_avg_word_len","title_len","title_words",
    "teacher_avg_rating","teacher_std_rating","teacher_median_rating",
    "teacher_min_rating","teacher_max_rating","city_freq","course_code_freq",
    "city_target_mean","course_target_mean"
] if c in X.columns]

cat_cols=[c for c in ["city","course_code"] if c in X.columns]

preprocessor=ColumnTransformer([
    ("desc_tfidf",TfidfVectorizer(max_features=10000,ngram_range=(1,3),sublinear_tf=True,min_df=2),"description"),
    ("title_tfidf",TfidfVectorizer(max_features=4000,ngram_range=(1,2),min_df=2),"course_title"),
    ("num",Pipeline([("imp",SimpleImputer(strategy="median")),("scaler",StandardScaler())]),num_cols),
    ("cat",make_ohe(),cat_cols)
],remainder="drop",n_jobs=-1)

models={
    "ridge":Ridge(),
    "rf":RandomForestRegressor(random_state=42,n_jobs=-1),
    "knn":KNeighborsRegressor(),
    "mlp":MLPRegressor(random_state=42,max_iter=500),
    "xgb":XGBRegressor(random_state=42,n_jobs=4,verbosity=0)
}

param_grids={
    "ridge":{"model__alpha":[0.01,0.1,1.0,10.0]},
    "rf":{"model__n_estimators":[200,400,600],
           "model__max_depth":[10,20,40,None],
           "model__min_samples_leaf":[1,2,4]},
    "knn":{"model__n_neighbors":[3,5,10,15]},
    "mlp":{"model__hidden_layer_sizes":[(100,),(200,),(300,)],
           "model__alpha":[1e-4,1e-3,1e-2]},
    "xgb":{"model__n_estimators":[200,400,800],
           "model__learning_rate":[0.01,0.05,0.1],
           "model__max_depth":[4,6,8]}
}

X_train,X_val,y_train,y_val=train_test_split(X,y,test_size=0.2,random_state=42)
print("📊 Train / Val:",X_train.shape,X_val.shape)

os.makedirs("../outputs/models",exist_ok=True)
results=[]
best_rmse=float("inf")
best_model=None
best_name=None

for name,estimator in models.items():
    print(f"\n🔹 Entraînement du modèle : {name}")
    pipe=Pipeline([("preproc",preprocessor),("model",estimator)])
    search=RandomizedSearchCV(
        pipe,param_distributions=param_grids[name],
        n_iter=3,scoring="neg_mean_squared_error",
        cv=3,n_jobs=-1,random_state=42)
    search.fit(X_train,y_train)
    preds=search.predict(X_val)
    rmse=sqrt(mean_squared_error(y_val,preds))
    mae=mean_absolute_error(y_val,preds)
    r2=r2_score(y_val,preds)
    results.append({"Modèle":name,"RMSE":round(rmse,4),"MAE":round(mae,4),"R²":round(r2,4)})
    print(f"{name} → RMSE: {rmse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")
    if rmse<best_rmse:
        best_rmse=rmse
        best_model=search.best_estimator_
        best_name=name

if best_model:
    out=os.path.join("..","outputs","models",f"{best_name}_best.joblib")
    joblib.dump(best_model,out)
    print(f"\n✅ Meilleur modèle : {best_name} (RMSE={best_rmse:.4f}) sauvegardé dans {out}")

print("\n📈 Résumé comparatif :")
print(pd.DataFrame(results).sort_values(by="RMSE").to_string(index=False))
