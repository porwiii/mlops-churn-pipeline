# End-to-end MLOps for telecom churn prediction

This technical portfolio project implements the lifecycle of a telecom customer churn model, from raw data preparation and training to model registration, HTTP serving and live input drift monitoring. It combines PySpark, scikit-learn, MLflow, Airflow and FastAPI with Docker, local Kubernetes (kind), Prometheus and Grafana. GitHub Actions runs automated tests and publishes the API container image.

## Architecture

```mermaid
flowchart TD
    CSV["Telco churn CSV"] --> Ingest
    subgraph Batch["Batch workflow"]
        Ingest["PySpark ingestion and validation"] --> Parquet["Processed Parquet"]
        Parquet --> Train["scikit-learn training"]
        Train --> Gate["Model quality gate"]
        Gate -->|Accepted model| Register["Model registration"]
    end

    Airflow["Airflow DAG"] -.->|Orchestrates ingestion through registration| Batch
    Train -->|Run parameters and metrics| Tracking["MLflow experiment tracking"]
    Register --> Registry["MLflow model registry"]
    Promotion["Manual model promotion"] -.->|Assign champion alias| Registry

    subgraph Kubernetes["Local Kubernetes (kind)"]
        API["FastAPI prediction service"]
        Prometheus["Prometheus"]
        Drift["PSI drift monitor"]
        Grafana["Grafana"]

        Prometheus -.->|Scrape request| API
        API -->|API and input metrics| Prometheus
        Drift -.->|PromQL request| Prometheus
        Prometheus -->|Aggregated input metrics| Drift
        Prometheus -.->|Scrape request| Drift
        Drift -->|PSI, sample count, validity| Prometheus
        Grafana -.->|Query request| Prometheus
        Prometheus -->|Metric time series| Grafana
    end

    Registry -->|Champion model loaded at startup| API
    Parquet -->|Reference distributions| Drift
    Simulator["Traffic simulator"] -.->|HTTP POST /predict| API

    CI["GitHub Actions and pytest"] -->|Image after tests pass on main| GHCR["GitHub Container Registry"]
    GHCR -->|Manual deployment via Kustomize| API
```

Solid arrows show data, model, image and metric flows. Dashed arrows show HTTP requests and orchestration actions. The batch workflow can run directly or through Airflow. MLflow runs outside kind in Docker Compose.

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

## MLflow experiment tracking and model registry

Training runs in the `churn-prediction` experiment record evaluation metrics for model comparison.

![MLflow churn-prediction experiment showing training runs and evaluation metrics](docs/images/mlflow-experiments.png)

The model registry tracks versions of `churn-classifier` and the `champion` alias used by the API.

![MLflow model registry showing churn-classifier and its champion alias](docs/images/mlflow-model-registry.png)

## Drift monitoring demonstration

Follow the [local Kubernetes and monitoring setup](docs/setup.md#local-kubernetes-and-monitoring) with a promoted model, the processed Parquet dataset, active port forwards and healthy Prometheus targets. The drift monitor image must use the same reference dataset as the simulator.

From the repository root in the active Python environment, generate normal traffic for roughly six minutes and check that requests return HTTP 200.

```bash
python scripts/simulate_traffic.py --mode normal --n-requests 360 --interval 1
```

Then generate traffic from the upper quartile of monthly charges.

```bash
python scripts/simulate_traffic.py --mode charges_drift --n-requests 360 --interval 1
```

Optionally, repeat with customers whose tenure is 12 months or less.

```bash
python scripts/simulate_traffic.py --mode tenure_drift --n-requests 360 --interval 1
```

Run the scenarios sequentially and inspect the dashboards near the end of each run, while traffic is still flowing. The [traffic simulator](scripts/simulate_traffic.py) defaults to `http://127.0.0.1:8000/predict`. Use `--api-url` with the full prediction URL for a different endpoint.

Prometheus scrapes every 15 seconds and the drift monitor calculates PSI every 30 seconds using the preceding five minutes of aggregated observations. Consecutive scenarios can overlap in that window. Allow a full five minutes of the new scenario plus time for scraping and recalculation before comparing results. Each feature needs at least 100 observations in its window for a valid estimate. Slow or failed requests may require adjusting the traffic rate and run length.

Import the [ML monitoring dashboard](monitoring/grafana/dashboards/ml-monitoring.json) and [API performance dashboard](monitoring/grafana/dashboards/api-performance.json) in Grafana. Compare the following panels for each scenario.

| Panel | Prometheus metric |
| --- | --- |
| Population Stability Index | `ml_data_drift_psi` |
| Monitoring Sample Count | `ml_drift_sample_count` |
| Drift Estimate Validity | `ml_drift_valid` |

Look for changes in `MonthlyCharges` during charges drift and `tenure` during tenure drift. PSI values depend on the dataset, sampled requests and observation window. Interpret them only when the validity metric is 1 and the sample count is sufficient. Other features may also shift because the sampled customer characteristics are correlated.

## CI and deployment

GitHub Actions runs pytest on pushes and pull requests. After tests pass on a push to `main`, the workflow renders the [local Kustomize overlay](k8s/overlays/local/kustomization.yaml), checks for nonempty output and publishes the API image to `ghcr.io/porwiii/mlops-churn-pipeline` with `latest` and `sha-<commit>` tags.

Deployment to local kind is manual. CI leaves the overlay's pinned image unchanged and has no deployment step. [Local deployment instructions](docs/setup.md#local-kubernetes-and-monitoring) explain how to inspect that pin before applying it.

## AI-assisted development

Codex CLI and Codex Cloud assisted with planning, implementation and testing, following the repository guidelines in [AGENTS.md](AGENTS.md). Work is tracked through GitHub Issues, developed on feature branches and submitted through Pull Requests.

Automated pytest checks and GitHub Actions provide verification, while AI Code Review supplements human code review. The project maintainer reviews and approves changes before merging and performs deployments manually.

## Scope and possible improvements

The implemented workflow is a local learning environment with input drift monitoring. Assessing prediction accuracy under drift requires labeled outcomes.

Possible future improvements include evaluating the reserved test split, making Airflow registration idempotent and automating deployment.
