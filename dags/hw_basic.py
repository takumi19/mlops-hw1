from datetime import timedelta

import pendulum
import requests
from airflow.sdk import BaseHook, DAG, Param, get_current_context, task

import batch_common as batch


@task
def extract():
    context = get_current_context()
    day = batch.business_date(context["params"]["business_date"], context.get("data_interval_start"))
    host = BaseHook.get_connection("source_api").host.rstrip("/")
    response = requests.get(f"{host}/basic/{day}.json", timeout=10)
    response.raise_for_status()
    data = response.json()
    if data["business_date"] != day:
        raise ValueError(f"Expected data for {day}, received {data['business_date']}")

    model = requests.get(f"{host}/models/v1.json", timeout=10)
    model.raise_for_status()
    return batch.save({
        "business_date": day,
        "rows": data["rows"],
        "model": model.json(),
        "model_sha256": batch.digest(model.content),
    })


@task(retries=0)
def infer(ref):
    data = batch.read(ref)
    rows = batch.validate_rows(data["rows"], data["business_date"])
    predictions = batch.infer_batches(rows, data["model"], get_current_context()["params"]["batch_size"])
    batch.validate_predictions(predictions, [row["customer_id"] for row in rows])
    return batch.save({
        "business_date": data["business_date"],
        "model_version": "v1",
        "predictions": predictions,
        "model_sha256": data["model_sha256"],
    })


@task
def publish(ref):
    from airflow.providers.postgres.hooks.postgres import PostgresHook

    result = batch.read(ref)
    day = result["business_date"]
    version = result["model_version"]
    predictions = result["predictions"]
    conn = PostgresHook(postgres_conn_id="warehouse").get_conn()
    try:
        batch.replace_day(conn, day, version, predictions)
    finally:
        conn.close()
    return {"business_date": day, "model_version": version, "rows": len(predictions)}


with DAG(
    dag_id="hw_basic_batch_inference",
    start_date=pendulum.datetime(2026, 9, 1, tz="Europe/Moscow"),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["homework", "basic"],
    params={
        "business_date": Param("2026-09-01", type="string", format="date"),
        "batch_size": Param(32, type="integer", minimum=1, maximum=1000),
    },
    default_args={
        "retries": 2,
        "retry_delay": timedelta(seconds=5),
        "execution_timeout": timedelta(minutes=2),
    },
) as dag:
    publish(infer(extract()))
