import json
from unittest.mock import Mock, call

import pandas as pd
import pytest
import requests
from prometheus_client import CollectorRegistry, Gauge

from src.monitoring import drift_monitor
from src.monitoring.drift import MONTHLY_CHARGES_BUCKETS, TENURE_BUCKETS


FEATURES = ("MonthlyCharges", "tenure", "Contract")
BASE_URL = "http://prometheus:9090"
QUERIES = (
    'sum by (le) (increase(ml_input_monthly_charges_bucket{job="churn-api"}[5m]))',
    'sum by (le) (increase(ml_input_tenure_months_bucket{job="churn-api"}[5m]))',
    'sum by (contract_type) (increase(ml_input_contract_total{job="churn-api"}[5m]))',
)


@pytest.fixture
def registry(monkeypatch):
    registry = CollectorRegistry()
    monkeypatch.setattr(
        drift_monitor,
        "DRIFT_PSI",
        Gauge(
            "ml_data_drift_psi", "Population Stability Index", ["feature"],
            registry=registry,
        ),
    )
    monkeypatch.setattr(
        drift_monitor,
        "DRIFT_SAMPLE_COUNT",
        Gauge(
            "ml_drift_sample_count", "Number of observations", ["feature"],
            registry=registry,
        ),
    )
    monkeypatch.setattr(
        drift_monitor,
        "DRIFT_VALID",
        Gauge(
            "ml_drift_valid", "Whether the drift estimate is valid", ["feature"],
            registry=registry,
        ),
    )
    return registry


@pytest.fixture
def reference():
    df = pd.DataFrame({
        "MonthlyCharges": [20] * 50 + [130] * 50,
        "tenure": [6] * 50 + [80] * 50,
        "Contract": ["Month-to-month"] * 50 + ["other"] * 50,
    })
    return drift_monitor.build_reference_distributions(df)


@pytest.fixture
def mock_get(monkeypatch):
    monkeypatch.setattr(drift_monitor, "PROMETHEUS_URL", BASE_URL)
    mock = Mock()
    monkeypatch.setattr("src.monitoring.prometheus.requests.get", mock)
    return mock


def prometheus_response(results, status="success", status_code=200):
    response = requests.Response()
    response.status_code = status_code
    response.url = f"{BASE_URL}/api/v1/query"
    response.headers["Content-Type"] = "application/json"
    if status == "success":
        payload = {"status": status, "data": {"resultType": "vector", "result": results}}
    else:
        payload = {"status": status, "errorType": "execution", "error": "Query failed"}
    response._content = json.dumps(payload).encode("utf-8")
    return response


def histogram_response(buckets, first_count, overflow_count):
    # All observations are in the first finite bucket or the +Inf bucket.
    results = [
        {"metric": {"le": str(boundary)}, "value": [1700000000, str(first_count)]}
        for boundary in buckets
    ]
    results.append({
        "metric": {"le": "+Inf"},
        "value": [1700000000, str(first_count + overflow_count)],
    })
    return prometheus_response(results)


def category_response(first_count, other_count, unexpected_count=None):
    results = [
        {"metric": {"contract_type": "Month-to-month"},
         "value": [1700000000, str(first_count)]},
        {"metric": {"contract_type": "other"},
         "value": [1700000000, str(other_count)]},
    ]
    if unexpected_count is not None:
        results.append({
            "metric": {"contract_type": "Unexpected contract"},
            "value": [1700000000, str(unexpected_count)],
        })
    return prometheus_response(results)


def cycle_responses(first_count, last_count):
    return [
        histogram_response(MONTHLY_CHARGES_BUCKETS, first_count, last_count),
        histogram_response(TENURE_BUCKETS, first_count, last_count),
        category_response(first_count, last_count),
    ]


def assert_metrics(registry, feature, psi, count, valid):
    labels = {"feature": feature}
    assert registry.get_sample_value("ml_data_drift_psi", labels) == pytest.approx(
        psi, abs=1e-4, nan_ok=True
    )
    assert registry.get_sample_value("ml_drift_sample_count", labels) == pytest.approx(
        count, nan_ok=True
    )
    assert registry.get_sample_value("ml_drift_valid", labels) == valid


def expected_requests():
    return [
        call(f"{BASE_URL}/api/v1/query", params={"query": query}, timeout=10)
        for query in QUERIES
    ]


@pytest.mark.parametrize(
    "first_count, last_count, expected_psi",
    [
        pytest.param(50, 50, 0.0, id="minimum-observations"),
        pytest.param(100, 100, 0.0, id="same-distribution-larger-sample"),
        pytest.param(90, 10, 0.87889, id="significant-drift"),
    ],
)
def test_monitoring_cycle_valid_distributions(
    registry, reference, mock_get, first_count, last_count, expected_psi
):
    mock_get.side_effect = cycle_responses(first_count, last_count)

    drift_monitor.run_monitoring_cycle(reference)

    for feature in FEATURES:
        assert_metrics(registry, feature, expected_psi, first_count + last_count, 1)
    assert mock_get.call_args_list == expected_requests()


@pytest.mark.parametrize(
    "first_count, last_count",
    [pytest.param(49, 50, id="below-minimum"), pytest.param(0, 0, id="zero")],
)
def test_monitoring_cycle_insufficient_observations(
    registry, reference, mock_get, first_count, last_count
):
    mock_get.side_effect = cycle_responses(first_count, last_count)

    drift_monitor.run_monitoring_cycle(reference)

    for feature in FEATURES:
        assert_metrics(registry, feature, float("nan"), first_count + last_count, 0)
    assert mock_get.call_args_list == expected_requests()


@pytest.mark.parametrize(
    "failed_response",
    [
        pytest.param(requests.Timeout("Request timed out"), id="timeout"),
        pytest.param(prometheus_response([], status="error", status_code=503), id="http-error"),
        pytest.param(prometheus_response([], status="error"), id="prometheus-error"),
        pytest.param(histogram_response(MONTHLY_CHARGES_BUCKETS[:-1], 50, 50),
                     id="missing-histogram-bucket"),
    ],
)
def test_monitoring_cycle_isolates_failed_feature(
    registry, reference, mock_get, failed_response
):
    mock_get.side_effect = [
        failed_response,
        histogram_response(TENURE_BUCKETS, 60, 60),
        category_response(75, 75),
    ]

    drift_monitor.run_monitoring_cycle(reference)

    assert_metrics(registry, "MonthlyCharges", float("nan"), float("nan"), 0)
    assert_metrics(registry, "tenure", 0.0, 120, 1)
    assert_metrics(registry, "Contract", 0.0, 150, 1)
    assert mock_get.call_args_list == expected_requests()


def test_monitoring_cycle_handles_empty_category_response(registry, reference, mock_get):
    mock_get.side_effect = [
        histogram_response(MONTHLY_CHARGES_BUCKETS, 50, 50),
        histogram_response(TENURE_BUCKETS, 60, 60),
        prometheus_response([]),
    ]

    drift_monitor.run_monitoring_cycle(reference)

    assert_metrics(registry, "MonthlyCharges", 0.0, 100, 1)
    assert_metrics(registry, "tenure", 0.0, 120, 1)
    assert_metrics(registry, "Contract", float("nan"), float("nan"), 0)
    assert mock_get.call_args_list == expected_requests()


@pytest.mark.parametrize(
    "first_count, other_count, unexpected_count, expected_psi, valid",
    [
        pytest.param(50, 10, 40, 0.0, 1, id="matching-at-minimum-observations"),
        pytest.param(10, 5, 85, 0.87889, 1, id="significant-drift"),
        pytest.param(49, 10, 40, float("nan"), 0, id="below-minimum-observations"),
    ],
)
def test_monitoring_cycle_aggregates_unexpected_categories(
    registry, reference, mock_get, first_count, other_count, unexpected_count,
    expected_psi, valid,
):
    mock_get.side_effect = [
        histogram_response(MONTHLY_CHARGES_BUCKETS, 50, 50),
        histogram_response(TENURE_BUCKETS, 60, 60),
        category_response(first_count, other_count, unexpected_count),
    ]

    drift_monitor.run_monitoring_cycle(reference)

    assert_metrics(registry, "MonthlyCharges", 0.0, 100, 1)
    assert_metrics(registry, "tenure", 0.0, 120, 1)
    assert_metrics(
        registry, "Contract", expected_psi,
        first_count + other_count + unexpected_count, valid,
    )
    assert mock_get.call_args_list == expected_requests()


def test_monitoring_cycle_rejects_invalid_unexpected_count(registry, reference, mock_get):
    mock_get.side_effect = [
        histogram_response(MONTHLY_CHARGES_BUCKETS, 50, 50),
        histogram_response(TENURE_BUCKETS, 60, 60),
        category_response(50, 100, -1),
    ]

    drift_monitor.run_monitoring_cycle(reference)

    assert_metrics(registry, "MonthlyCharges", 0.0, 100, 1)
    assert_metrics(registry, "tenure", 0.0, 120, 1)
    assert_metrics(registry, "Contract", float("nan"), float("nan"), 0)
    assert mock_get.call_args_list == expected_requests()


def test_monitoring_cycle_failure_and_recovery(registry, reference, mock_get):
    mock_get.side_effect = cycle_responses(90, 10)
    drift_monitor.run_monitoring_cycle(reference)

    for feature in FEATURES:
        assert_metrics(registry, feature, 0.87889, 100, 1)

    mock_get.side_effect = [
        requests.Timeout("Request timed out"),
        histogram_response(TENURE_BUCKETS, 49, 50),
        category_response(75, 75),
    ]
    drift_monitor.run_monitoring_cycle(reference)

    assert_metrics(registry, "MonthlyCharges", float("nan"), float("nan"), 0)
    assert_metrics(registry, "tenure", float("nan"), 99, 0)
    assert_metrics(registry, "Contract", 0.0, 150, 1)

    mock_get.side_effect = cycle_responses(100, 100)
    drift_monitor.run_monitoring_cycle(reference)

    for feature in FEATURES:
        assert_metrics(registry, feature, 0.0, 200, 1)
    assert mock_get.call_args_list == expected_requests() * 3
