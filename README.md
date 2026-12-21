# Telecom churn prediction

This educational project predicts whether a telecom customer will leave. It connects a batch training pipeline to an HTTP prediction service and uses aggregate request metrics to detect changes in incoming data.

## Start with the tests

From the repository root in Bash, use Python 3.12 and a JDK with `java` on your PATH. [GitHub Actions](.github/workflows/ci.yml) uses Java 17. Skip environment creation and installation if you already have a populated `.venv`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q tests/test_api.py tests/test_pipeline.py
python -m pytest -v
```

The [tests](tests/) start Spark locally, use temporary data and substitute a fake API model. They need no external dataset, containers or running services. If Spark cannot resolve the local hostname, try `export SPARK_LOCAL_IP=127.0.0.1` before pytest.

**[Run the pipeline and serve a prediction](docs/setup.md)** covers the dataset, MLflow, model promotion, API requests and optional infrastructure.

## How data reaches the API

| Stage | What happens |
| --- | --- |
| [Data preparation](src/data/) | Local PySpark reads CSV, converts total charges to numbers, fills missing charges for zero-tenure customers and encodes Yes/No churn as 1/0. Validation rejects problems such as duplicate IDs and negative charges before writing Parquet. |
| [Training](src/ml/train.py) | pandas loads the processed data into memory. Scikit-learn scales numeric features, one-hot encodes categories and fits logistic regression. The stratified split is 60% training, 20% validation and 20% test. Reported metrics use validation data. |
| [Model selection](src/ml/validate.py) | MLflow tracks the run. Registration requires finite validation F1 ≥ 0.55 and ROC AUC ≥ 0.80. These are acceptance thresholds. [Promotion](src/ml/promote.py) separately assigns the champion alias. |
| [Serving](src/api/main.py) | FastAPI loads `models:/churn-classifier@champion` at startup. A prediction returns a class and the probability of churn. Restart the API after changing the alias. |
| [Monitoring](src/monitoring/) | Prometheus scrapes API and drift metrics. The monitor compares recent input distributions with the processed dataset. [Grafana dashboards](monitoring/grafana/dashboards/) cover API performance and ML monitoring. |

The optional [Airflow DAG](airflow/dags/churn_pipeline.py) orchestrates ingestion through registration. It has a separate registration implementation with [known limitations](docs/setup.md#airflow).

## CI and deployment

GitHub Actions runs pytest on pushes and pull requests. After tests pass on a push to `main`, the workflow renders the [local Kustomize overlay](k8s/overlays/local/kustomization.yaml), checks for nonempty output and publishes the API image to `ghcr.io/porwiii/mlops-churn-pipeline` with `latest` and `sha-<commit>` tags.

Deployment to local kind is manual. CI leaves the overlay's pinned image unchanged and has no deployment step. [Local deployment instructions](docs/setup.md#local-kubernetes-and-monitoring) explain how to inspect that pin before applying it.

## Scope and possible improvements

This is a local learning environment. Input drift alone cannot establish that prediction accuracy has changed. Evaluating the reserved test split, making Airflow registration idempotent and automating deployment are possible future improvements.
