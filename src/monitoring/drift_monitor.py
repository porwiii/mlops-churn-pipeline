import os
import time
import logging

import pandas as pd
from prometheus_client import Gauge, start_http_server

from src.monitoring.drift import (
    calculate_psi,
    create_histogram,
    create_category_counts,
    MONTHLY_CHARGES_BUCKETS,
    TENURE_BUCKETS,
    CONTRACT_CATEGORIES,
)

from src.monitoring.prometheus import (
    get_histogram,
    get_category_counts,
)

FEATURES = {
    "MonthlyCharges": {
        "type": "numeric",
        "metric": "ml_input_monthly_charges",
        "buckets": MONTHLY_CHARGES_BUCKETS,
    },
    "tenure": {
        "type": "numeric",
        "metric": "ml_input_tenure_months",
        "buckets": TENURE_BUCKETS,
    },
    "Contract": {
        "type": "categorical",
        "metric": "ml_input_contract_total",
        "label": "contract_type",
        "categories": CONTRACT_CATEGORIES,
    },
}

PROMETHEUS_URL = os.getenv(
    "PROMETHEUS_URL",
    "http://localhost:9090",
)

DATA_PATH = "data/processed/churn"

CHECK_INTERVAL = 30
WINDOW = "5m"
MIN_OBSERVATIONS = 100

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


DRIFT_PSI = Gauge(
    "ml_data_drift_psi",
    "Population Stability Index",
    ["feature"],
)

DRIFT_SAMPLE_COUNT = Gauge(
    "ml_drift_sample_count",
    "Number of observations in monitoring window",
    ["feature"],
)

DRIFT_VALID = Gauge(
    "ml_drift_valid",
    "Whether the current drift estimate is valid",
    ["feature"],
)



def monitor_drift():

    df = pd.read_parquet(DATA_PATH)
    reference = build_reference_distributions(df)

    for feature in FEATURES:
        DRIFT_PSI.labels(feature=feature).set(float("nan"))
        DRIFT_SAMPLE_COUNT.labels(feature=feature).set(float("nan"))
        DRIFT_VALID.labels(feature=feature).set(0)

    start_http_server(9101, addr="0.0.0.0")

    while True:
        for feature, config in FEATURES.items():

            psi_metric = DRIFT_PSI.labels(feature=feature)
            count_metric = DRIFT_SAMPLE_COUNT.labels(feature=feature)
            valid_metric = DRIFT_VALID.labels(feature=feature)

            try:
                current = get_current_distribution(config)
                sample_count = current.sum()

                count_metric.set(sample_count)

                if sample_count < MIN_OBSERVATIONS:
                    psi_metric.set(float("nan"))
                    valid_metric.set(0)
                    continue

                psi = calculate_psi(
                    reference[feature],
                    current,
                )

                psi_metric.set(psi)
                valid_metric.set(1)

                logger.info(
                    "%s: PSI=%.4f, observations=%.1f",
                    feature,
                    psi,
                    sample_count,
                )

            except Exception:
                psi_metric.set(float("nan"))
                count_metric.set(float("nan"))
                valid_metric.set(0)

                logger.exception(
                    "Drift calculation failed for %s",
                    feature,
                )

        time.sleep(CHECK_INTERVAL)


def build_reference_distributions(df):
    distributions = {}

    for feature, config in FEATURES.items():

        if config["type"] == "numeric":
            counts = create_histogram(
                df[feature],
                config["buckets"],
            )
        else:
            counts = create_category_counts(
                df[feature],
                config["categories"],
            )

        distributions[feature] = counts

    return distributions


def get_current_distribution(config):
    if config["type"] == "numeric":
        return get_histogram(
            PROMETHEUS_URL,
            config["metric"],
            config["buckets"],
            window=WINDOW,
        )

    return get_category_counts(
        PROMETHEUS_URL,
        config["metric"],
        config["label"],
        config["categories"],
        window=WINDOW,
    )


if __name__ == "__main__":
    monitor_drift()
