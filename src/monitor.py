import os
import time

import pandas as pd
import psycopg2
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report

PG_HOST = os.getenv("PG_HOST", "postgres")
WINDOW = int(os.getenv("WINDOW", 100))        # сколько последних запросов сравниваем
MIN_ROWS = int(os.getenv("MIN_ROWS", 50))     # минимум записей для анализа
INTERVAL = int(os.getenv("INTERVAL", 20))     # пауза между проверками, сек
REF_SIZE = int(os.getenv("REF_SIZE", 800))

reference = pd.read_csv("/data/reference.csv")
reference = reference.sample(min(REF_SIZE, len(reference)), random_state=42).reset_index(drop=True)
COLUMNS = list(reference.columns)


def connect():
    while True:
        try:
            conn = psycopg2.connect(host=PG_HOST, dbname="journal", user="app", password="app")
            conn.autocommit = True
            return conn
        except Exception as e:
            print("Postgres недоступен, жду:", e, flush=True)
            time.sleep(3)


def run_once(conn, last_id):
    with conn.cursor() as cur:
        cur.execute("SELECT id, features FROM predictions ORDER BY id DESC LIMIT %s", (WINDOW,))
        rows = cur.fetchall()

    if len(rows) < MIN_ROWS:
        print(f"Записей мало ({len(rows)}/{MIN_ROWS}), жду", flush=True)
        return last_id
    max_id = rows[0][0]
    if max_id == last_id:
        return last_id  # новых данных нет, не пересчитываем

    current = pd.DataFrame([r[1] for r in rows])[COLUMNS]
    current = current.astype(reference.dtypes.to_dict())

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference, current_data=current)
    result = report.as_dict()
    dd = next(m["result"] for m in result["metrics"] if "share_of_drifted_columns" in m["result"])

    n_drifted = int(dd["number_of_drifted_columns"])
    share = float(dd["share_of_drifted_columns"])
    drift = bool(dd["dataset_drift"])

    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO drift_metrics (n_rows, n_drifted, drifted_share, dataset_drift) "
            "VALUES (%s, %s, %s, %s)",
            (len(current), n_drifted, share, drift),
        )

    os.makedirs("/reports", exist_ok=True)
    report.save_html("/reports/latest.html")
    report.save_html("/reports/last_drift.html" if drift else "/reports/last_normal.html")
    print(f"drift={drift} share={share:.2f} ({n_drifted} признаков)", flush=True)
    return max_id


def main():
    conn = connect()
    last_id = None
    while True:
        try:
            last_id = run_once(conn, last_id)
        except Exception as e:
            print("Ошибка итерации:", e, flush=True)
            conn = connect()
        time.sleep(INTERVAL)


if __name__ == "__main__":
    main()
