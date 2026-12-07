import json
import os

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
MODEL_NAME = "url-detector"

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment("url-detector")

# --- данные ---
df = pd.read_csv("data/processed/features.csv")
X, y = df.drop(columns="label"), df["label"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
# эталонная выборка для будущего мониторинга дрейфа
X_train.to_csv("data/processed/reference.csv", index=False)
X_test.assign(label=y_test).to_csv("data/processed/test.csv", index=False)

# --- модели-кандидаты ---
candidates = {
    "logreg": (
        make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)),
        {"C": 1.0, "max_iter": 1000},
    ),
    "random_forest": (
        RandomForestClassifier(n_estimators=200, max_depth=20, n_jobs=-1, random_state=42),
        {"n_estimators": 200, "max_depth": 20},
    ),
    "gradient_boosting": (
        GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, random_state=42),
        {"n_estimators": 150, "learning_rate": 0.1},
    ),
}

best = {"f1": -1, "name": None, "run_id": None, "model": None, "metrics": None}

for name, (model, params) in candidates.items():
    with mlflow.start_run(run_name=name) as run:
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]

        metrics = {
            "f1": f1_score(y_test, pred),
            "precision": precision_score(y_test, pred),
            "recall": recall_score(y_test, pred),
            "roc_auc": roc_auc_score(y_test, proba),
        }

        mlflow.log_param("model_type", name)
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, "model")

        print(name, {k: round(v, 4) for k, v in metrics.items()})

        if metrics["f1"] > best["f1"]:
            best = {"f1": metrics["f1"], "name": name, "run_id": run.info.run_id,
                    "model": model, "metrics": metrics}

# --- регистрация лучшей модели в реестре ---
mv = mlflow.register_model(f"runs:/{best['run_id']}/model", MODEL_NAME)
client = MlflowClient()
client.set_registered_model_alias(MODEL_NAME, "production", mv.version)
print(f"Лучшая: {best['name']}, версия в реестре: {mv.version}, alias=production")

# --- артефакты для DVC ---
os.makedirs("models", exist_ok=True)
joblib.dump(best["model"], "models/model.pkl")
with open("metrics.json", "w") as f:
    json.dump({"best_model": best["name"], **best["metrics"]}, f, indent=2)
