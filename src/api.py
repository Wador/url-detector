import os
import time
from contextlib import asynccontextmanager

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException
from mlflow.tracking import MlflowClient
from pydantic import BaseModel

from src.features import FEATURE_NAMES, extract

MODEL_NAME = os.getenv("MODEL_NAME", "url-detector")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "production")
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))

state = {"model": None, "version": None}


def load_model():
    mv = MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    state["model"] = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{MODEL_ALIAS}")
    state["version"] = mv.version


@asynccontextmanager
async def lifespan(app: FastAPI):
    # MLflow может запуститься позже сервиса, поэтому несколько попыток
    for _ in range(20):
        try:
            load_model()
            print(f"Модель загружена, версия {state['version']}")
            break
        except Exception as e:
            print("Модель пока недоступна:", e)
            time.sleep(3)
    yield


app = FastAPI(title="URL detector", lifespan=lifespan)


class UrlIn(BaseModel):
    url: str


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": state["model"] is not None,
            "model_version": state["version"]}


@app.post("/reload")
def reload_model():
    """Подтянуть из реестра актуальную модель production без пересборки."""
    try:
        load_model()
    except Exception as e:
        raise HTTPException(503, f"Не удалось загрузить модель: {e}")
    return {"model_version": state["version"]}


@app.post("/predict")
def predict(item: UrlIn):
    if state["model"] is None:
        raise HTTPException(503, "Модель не загружена")
    feats = extract(item.url)
    X = pd.DataFrame([feats])[FEATURE_NAMES]
    score = float(state["model"].predict_proba(X)[0, 1])
    return {
        "url": item.url,
        "label": int(score >= 0.5),          # 1 = подозрительный
        "score": round(score, 4),
        "model_version": state["version"],
        "features": feats,
    }
