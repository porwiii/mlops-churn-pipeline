FROM python:3.12-slim

WORKDIR /app

COPY requirements-monitor.lock.txt .

RUN pip install --no-cache-dir \
    -r requirements-monitor.lock.txt

COPY src/monitoring/ src/monitoring/

COPY data/processed/churn/ data/processed/churn/

EXPOSE 9101

CMD ["python", "-m", "src.monitoring.drift_monitor"]