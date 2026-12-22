# Local setup

Start with the [Python environment and tests](../README.md#start-with-the-tests). Run commands from the repository root in Bash. The walkthrough uses Docker with Compose v2 for MLflow and runs Spark, training and the API on the host.

## 1. Prepare the data

Supply your own Telco Customer Churn CSV. The dataset is excluded from Git. Use a header with the 19 [customer input fields](../src/api/schemas.py), a unique `customerID` and a `Churn` column containing Yes or No. Include enough examples of both classes for stratified splitting.

Place the file at `data/raw/Telco-Customer-Churn.csv` (create the directories if needed), or set `CHURN_INPUT_PATH` to its location. [Ingestion](../src/data/ingest.py) **overwrites** `data/processed/churn`. Check the printed schema and row count.

```bash
python -m src.data.ingest
```

## 2. Train and promote

Start only MLflow. The [Compose configuration](../compose.yaml) stores SQLite metadata and artifacts under `mlflow-local/` and publishes port 5000 on all host interfaces. Use a trusted development network. Training and promotion both use the fixed address below.

```bash
docker compose up -d --build --wait mlflow
curl -fsS http://127.0.0.1:5000/health
python -m src.ml.train
```

Inspect the `churn-prediction` experiment in MLflow on port 5000. If the quality gate fails, review the validation metrics before proceeding. On success, enter the **registered model version** printed by training. This changes which version future API instances load.

```bash
read -r -p 'Accepted churn-classifier version: ' version
python -c 'import sys; from src.ml.promote import promote_model; promote_model(sys.argv[1])' "$version"
```

Calling the function avoids the hard-coded version `2` in the module's entry point. Promotion requires the model version tag `validation_status=accepted`.

## 3. Serve and verify

Keep MLflow running. Start the server in the active virtual environment with its default tracking URI (unset any conflicting `MLFLOW_TRACKING_URI`).

```bash
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

From another terminal at the repository root, check for `model_loaded: true`, then send the [sample payload](../tests/fixtures/customer.json). Its placeholder categories exercise the request format. Expect JSON with `prediction` and `probability`.

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS -H 'Content-Type: application/json' --data-binary @tests/fixtures/customer.json http://127.0.0.1:8000/predict
curl -fsS http://127.0.0.1:8000/metrics/
```

If startup fails, check MLflow connectivity and the champion alias first. For a containerized API instead, stop Uvicorn with Ctrl+C and run the following. Compose expects a prebuilt local API tag.

```bash
docker build -t churn-api:1.2 .
docker compose up -d --wait api
```

Repeat the same HTTP checks. When finished with all clients, stop Uvicorn if applicable and run `docker compose down`. The MLflow bind mount persists.

## Airflow

For an alternative batch run, keep MLflow running and use the default CSV location. The [standalone stack](../airflow/compose.yaml) mounts the repository at `/opt/project` and needs write access to the processed output. Verify that containers can reach `host.docker.internal:5000`. Linux Docker installations may need a host gateway mapping.

```bash
docker compose -f airflow/compose.yaml up -d --build
docker compose -f airflow/compose.yaml logs airflow
```

Open the Airflow UI on localhost port 8080 and manually trigger `churn_data_pipeline`. Check the ingestion, training, validation and registration tasks. Avoid simultaneous local ingestion because both overwrite the same output.

The DAG registers before checking for an existing run, so it can create duplicate versions. It sets no acceptance tag on the version. Use the direct training path above for promotion. Stop Airflow with `docker compose -f airflow/compose.yaml down`.

## Local Kubernetes and monitoring

Use Docker, kind and kubectl with a disposable cluster named `mlops`, context `kind-mlops` and the default namespace. Pods must reach the host MLflow server at `host.docker.internal:5000` with a champion available. Check the context and rendered image first.

If the cluster does not exist, create it with `kind create cluster --name mlops`. Keep MLflow running throughout the demonstration (`docker compose up -d --wait mlflow` if it was stopped). Stop any host or Compose API using port 8000 before port forwarding.

```bash
kubectl config current-context
kubectl kustomize k8s/overlays/local
```

The [deployment script](../scripts/deploy.sh) requires access to the pinned GHCR image and Docker support for saving a specific platform. It pulls the Linux amd64 image, loads it into kind, applies the overlay and waits for rollout. Run only against the intended local cluster. Free port 8000 first.

```bash
bash scripts/deploy.sh
kubectl port-forward service/churn-api-service 8000:80
```

Repeat the API checks in another terminal. To add [monitoring](../k8s/monitoring/), ensure the cluster supports persistent volume claims. The [monitor image](../docker/drift-monitor.Dockerfile) copies the processed Parquet reference into the image. Keep it private and rebuild when the reference changes.

```bash
docker build -f docker/drift-monitor.Dockerfile -t churn-drift-monitor:1.0 .
kind load docker-image churn-drift-monitor:1.0 --name mlops
kubectl apply -f k8s/monitoring/
kubectl get pods,pvc
```

Once ready, run each forward in a separate terminal.

```bash
kubectl port-forward service/prometheus-service 9090:9090
kubectl port-forward service/grafana-service 3000:3000
```

Check Prometheus targets on port 9090 for `churn-api` and `drift-monitor`. In Grafana on port 3000, configure Prometheus at `http://prometheus-service:9090` and import [API performance](../monitoring/grafana/dashboards/api-performance.json) and [ML monitoring](../monitoring/grafana/dashboards/ml-monitoring.json). Check the data source mappings after import.

The [monitor](../src/monitoring/drift_monitor.py) checks every 30 seconds. It computes Population Stability Index (PSI) for monthly charges, tenure and contract using five minutes of aggregated Prometheus observations. Unexpected contract categories count toward `other`. Below 100 observations per feature, PSI is unavailable (NaN), not evidence of zero drift.

### Run the drift demonstration

Keep the API, Prometheus and Grafana port forwards running and verify `model_loaded: true` at `http://127.0.0.1:8000/health`. Check that the Prometheus targets are up at `http://127.0.0.1:9090/targets`. Once traffic begins, allow at least two scrapes of the resulting series so counter increases can be calculated.

The [drift monitoring demonstration](../README.md#drift-monitoring-demonstration) uses the local processed dataset and defaults to `http://127.0.0.1:8000/predict`, matching the API forward, the host API and Compose. If you choose a different local port for forwarding, supply the matching full endpoint. For example, run `kubectl port-forward service/churn-api-service 8001:80` in a separate terminal. Then run the simulator against that endpoint.

```bash
python scripts/simulate_traffic.py --api-url http://127.0.0.1:8001/predict --mode normal
```

Review the sample count and validity alongside PSI in the ML monitoring dashboard. Wait for a complete five-minute window of the new traffic population before comparing consecutive scenarios. If needed, adjust the request rate and duration to maintain at least 100 observations per feature in that window.
