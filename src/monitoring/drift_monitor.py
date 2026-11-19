import os
import time
import logging

import pandas as pd
from prometheus_client import Gauge, start_http_server

from src.monitoring.drift import (
    calculate_psi,
    create_histogram,
    MONTHLY_CHARGES_BUCKETS,
)

from src.monitoring.prometheus import get_histogram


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

    reference_counts = create_histogram(
        df["MonthlyCharges"],
        MONTHLY_CHARGES_BUCKETS,
    )

    start_http_server(9101, addr="127.0.0.1")

    feature = "MonthlyCharges"

    psi_metric = DRIFT_PSI.labels(feature=feature)
    count_metric = DRIFT_SAMPLE_COUNT.labels(feature=feature)
    valid_metric = DRIFT_VALID.labels(feature=feature)

    psi_metric.set(float("nan"))
    count_metric.set(float("nan"))
    valid_metric.set(0)

    while True:
        try:
            current_counts = get_histogram(
                PROMETHEUS_URL,
                "ml_input_monthly_charges",
                MONTHLY_CHARGES_BUCKETS,
                window=WINDOW,
            )

            sample_count = current_counts.sum()

            count_metric.set(sample_count)

            if sample_count < MIN_OBSERVATIONS:
                psi_metric.set(float("nan"))
                valid_metric.set(0)

                logger.info(
                    "Insufficient observations: %.1f",
                    sample_count,
                )

            else:
                psi = calculate_psi(
                    reference_counts,
                    current_counts,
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

            logger.exception("Drift calculation failed")

        time.sleep(CHECK_INTERVAL)


if __name__ == "__main__":
    monitor_drift()
