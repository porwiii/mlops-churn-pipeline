# AGENTS.md — MLOps Churn Pipeline

## Project overview

This repository is an educational end-to-end MLOps project for predicting telecom customer churn.

The project includes:
- PySpark data processing and validation.
- Scikit-learn model training and MLflow tracking.
- FastAPI model serving.
- Apache Airflow orchestration.
- Docker and Kubernetes (kind).
- Prometheus, Grafana, and statistical data drift monitoring.

## Development guidelines

- Follow existing project structure and coding conventions.
- Prefer small, focused changes over broad refactoring.
- Preserve existing application behavior unless a change is explicitly requested.
- Do not introduce new dependencies without explaining why they are necessary.
- Do not modify production configuration, Kubernetes resources, or deployment scripts unless required by the task.
- Do not commit, push, merge, or deploy without explicit approval.

## Testing

- Use pytest for automated tests.
- Mock external services when writing unit tests.
- Avoid requiring Docker, Kubernetes, MLflow, or Prometheus for ordinary unit tests.
- Run targeted tests before the full regression suite.
- Report test results and any environment-related failures separately from code failures.

## Working process

1. Inspect relevant code before proposing changes.
2. Explain the implementation plan for nontrivial tasks.
3. Wait for approval before making substantial changes.
4. Implement the smallest solution satisfying the requirements.
5. Run relevant tests and inspect the resulting diff.
6. Summarize changed files, verification results, and remaining risks.
7. Leave Git operations requiring publication or merging for explicit approval.

## Project-specific considerations

- Use the existing MLflow model registration workflow.
- Preserve the FastAPI request and response contracts.
- Treat Prometheus metrics as aggregated observations, not individual customer records.
- Avoid high-cardinality Prometheus labels.
- Keep Kubernetes changes declarative through Kustomize.
- Do not assume that the local kind cluster is accessible from GitHub Actions.