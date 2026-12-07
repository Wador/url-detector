# Детектор подозрительных URL/доменов по лексическим признакам

Система определяет, является ли URL подозрительным (фишинг), только по строке адреса,
без обращения к странице. Реализован полный цикл MLOps: данные → обучение → реестр →
сервис → потоковая обработка → мониторинг дрейфа.

## Архитектура
producer → Kafka (topic `urls`) → n8n → FastAPI /predict (модель из MLflow Registry)
→ Postgres (журнал `predictions`) → Evidently (`monitor`) → `drift_metrics` → Grafana

## Стек
Git, DVC, MLflow (tracking + Model Registry), scikit-learn, FastAPI, Docker Compose,
Kafka (KRaft), n8n, PostgreSQL, Evidently AI 0.4.40, Grafana.

## Данные
Kaggle «Malicious URLs dataset» (классы benign и phishing, по ≤40 000 примеров).
16 лексических признаков (длина, число точек/дефисов/цифр, энтропия домена, TLD и др.).

## Данные и артефакты (DVC)
В связи с большим размером данных, папка `dvc-storage` не хранится в Git.
Весь проект вместе с папкой `dvc-storage` упакован в архив и доступен по ссылке:
[Скачать проект с данными (Google Drive)](https://drive.google.com/drive/folders/1EMP-6nHeSj7bUFz6CrYGOXHzcZenG1Bj?usp=sharing)

После скачивания распакуйте архив. Папка `dvc-storage` должна лежать рядом с репозиторием, 
чтобы команда `dvc pull` могла восстановить данные.

## Запуск
1. `python -m venv venv`, активация, `pip install -r requirements.txt`
2. `dvc pull` (данные и модели из DVC-хранилища)
3. `docker compose up -d --build mlflow`
4. `dvc repro -f -s train` — обучение и регистрация модели `url-detector@production`
5. `docker compose up -d --build`
6. n8n (http://localhost:5678): импортировать `n8n/workflow.json`, настроить credentials
   (Kafka `kafka:9092`, Postgres `postgres/journal/app/app`), активировать workflow
7. Создать топик: `docker compose exec kafka /opt/kafka/bin/kafka-topics.sh --create --topic urls --bootstrap-server kafka:9092`

## Сценарий демонстрации дрейфа
```
python src/producer.py --mode normal --n 200 --delay 0.3   # обычный трафик
python src/producer.py --mode drift  --n 200 --delay 0.3   # изменённые данные
```
Grafana: http://localhost:3000 (admin/admin) → «URL Detector — мониторинг».
HTML-отчёты Evidently: `reports/`.

## Сервисы и порты
MLflow 5000 · API 8000 (/docs) · n8n 5678 · Grafana 3000 · Kafka 9094 (с хоста)

## Метрики модели
Path          best_model     f1       precision    recall    roc_auc
metrics.json  random_forest  0.92959  0.9187       0.94075   0.97944
