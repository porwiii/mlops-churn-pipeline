from unittest.mock import patch

import numpy as np
import pytest
import requests

from src.monitoring.prometheus import (
    get_category_counts,
    get_histogram,
    query_prometheus,
)


BASE_URL = "http://prometheus:9090"
HISTOGRAM_METRIC = "ml_input_monthly_charges"
BUCKETS = (20, 40)
CATEGORY_METRIC = "ml_input_contract_total"
CATEGORY_LABEL = "contract_type"
CATEGORIES = ("Month-to-month", "One year", "Two year", "other")


def metric_results(label, samples):
    return [
        {"metric": {label: name}, "value": [1700000000, count]}
        for name, count in samples
    ]


@pytest.fixture
def mock_get():
    with patch("src.monitoring.prometheus.requests.get") as mock:
        yield mock


@pytest.fixture
def mock_query():
    with patch("src.monitoring.prometheus.query_prometheus") as mock:
        yield mock


@pytest.mark.parametrize(
    "results",
    [
        pytest.param([{"metric": {}, "value": [1700000000, "42"]}], id="nonempty"),
        pytest.param([], id="empty"),
    ],
)
def test_query_prometheus_success(mock_get, results):
    query = "up"
    response = mock_get.return_value
    response.json.return_value = {
        "status": "success",
        "data": {"resultType": "vector", "result": results},
    }

    assert query_prometheus(BASE_URL, query) == results

    mock_get.assert_called_once_with(
        f"{BASE_URL}/api/v1/query",
        params={"query": query},
        timeout=10,
    )
    response.raise_for_status.assert_called_once_with()
    response.json.assert_called_once_with()


def test_query_prometheus_http_error(mock_get):
    response = mock_get.return_value
    error = requests.HTTPError("503 Service Unavailable")
    response.raise_for_status.side_effect = error

    with pytest.raises(requests.HTTPError) as exc_info:
        query_prometheus(BASE_URL, "up")

    assert exc_info.value is error
    response.json.assert_not_called()


def test_query_prometheus_timeout(mock_get):
    mock_get.side_effect = requests.Timeout("Request timed out")

    with pytest.raises(requests.Timeout, match="Request timed out"):
        query_prometheus(BASE_URL, "up")


def test_query_prometheus_error_status(mock_get):
    mock_get.return_value.json.return_value = {
        "status": "error",
        "errorType": "bad_data",
        "error": "Invalid query",
    }

    with pytest.raises(RuntimeError, match="Prometheus query failed"):
        query_prometheus(BASE_URL, "up")


@pytest.mark.parametrize(
    "samples, expected",
    [
        pytest.param([("20", "10"), ("40", "25"), ("+Inf", "50")],
                     [10, 15, 25], id="ordered"),
        pytest.param([("+Inf", "50"), ("20", "10"), ("40", "25")],
                     [10, 15, 25], id="unordered"),
        pytest.param([("20", "0"), ("40", "0"), ("+Inf", "0")],
                     [0, 0, 0], id="zero-counts"),
        pytest.param([("20", "1.5"), ("40", "3.75"), ("+Inf", "4.25")],
                     [1.5, 2.25, 0.5], id="fractional-counts"),
    ],
)
def test_get_histogram_counts(mock_query, samples, expected):
    mock_query.return_value = metric_results("le", samples)

    counts = get_histogram(BASE_URL, HISTOGRAM_METRIC, BUCKETS)

    assert isinstance(counts, np.ndarray)
    np.testing.assert_array_equal(counts, expected)


@pytest.mark.parametrize(
    "kwargs, window",
    [pytest.param({}, "5m", id="default"),
     pytest.param({"window": "15m"}, "15m", id="custom")],
)
def test_get_histogram_query(mock_query, kwargs, window):
    mock_query.return_value = metric_results(
        "le", [("20", "10"), ("40", "25"), ("+Inf", "50")]
    )

    get_histogram(BASE_URL, HISTOGRAM_METRIC, BUCKETS, **kwargs)

    mock_query.assert_called_once_with(
        BASE_URL,
        f'sum by (le) (increase(ml_input_monthly_charges_bucket{{job="churn-api"}}[{window}]))',
    )


@pytest.mark.parametrize(
    "samples",
    [
        pytest.param([("20", "10"), ("+Inf", "50")], id="missing-finite"),
        pytest.param([("20", "10"), ("40", "25")], id="missing-infinity"),
        pytest.param([("20", "10"), ("30", "15"), ("40", "25"), ("+Inf", "50")],
                     id="unexpected-bucket"),
        pytest.param([], id="empty"),
    ],
)
def test_get_histogram_invalid_buckets(mock_query, samples):
    mock_query.return_value = metric_results("le", samples)

    with pytest.raises(ValueError, match="Missing or unexpected histogram buckets"):
        get_histogram(BASE_URL, HISTOGRAM_METRIC, BUCKETS)


@pytest.mark.parametrize(
    "cumulative_count",
    [
        pytest.param("9", id="decreasing"),
        pytest.param("9.999998", id="beyond-tolerance"),
        pytest.param("NaN", id="nan"),
        pytest.param("+Inf", id="positive-infinity"),
        pytest.param("-Inf", id="negative-infinity"),
    ],
)
def test_get_histogram_invalid_counts(mock_query, cumulative_count):
    mock_query.return_value = metric_results(
        "le", [("20", "10"), ("40", cumulative_count), ("+Inf", "25")]
    )

    with pytest.raises(ValueError, match="Invalid histogram counts"):
        get_histogram(BASE_URL, HISTOGRAM_METRIC, BUCKETS)


def test_get_histogram_clips_difference_within_tolerance(mock_query):
    mock_query.return_value = metric_results(
        "le", [("20", "10"), ("40", "9.9999995"), ("+Inf", "25")]
    )

    counts = get_histogram(BASE_URL, HISTOGRAM_METRIC, BUCKETS)

    assert counts[1] == 0
    np.testing.assert_allclose(counts, [10, 0, 15.0000005], rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "samples, expected",
    [
        pytest.param([("Month-to-month", "10"), ("One year", "20"),
                      ("Two year", "30"), ("other", "5")],
                     [10, 20, 30, 5], id="ordered"),
        pytest.param([("other", "5"), ("Two year", "30"),
                      ("Month-to-month", "10"), ("One year", "20")],
                     [10, 20, 30, 5], id="unordered"),
        pytest.param([("Two year", "30"), ("Month-to-month", "10")],
                     [10, 0, 30, 0], id="missing-categories"),
        pytest.param([("Month-to-month", "10"), ("other", "5"),
                      ("Unexpected", "100")],
                     [10, 0, 0, 105], id="unexpected-category"),
        pytest.param([("Unexpected", "100")],
                     [0, 0, 0, 100], id="only-unexpected-category"),
        pytest.param([("Unexpected", "10"), ("other", "5"),
                      ("Another unexpected", "20")],
                     [0, 0, 0, 35], id="multiple-unexpected-categories"),
        pytest.param([("Unexpected", "1.5"), ("other", "2.25"),
                      ("Another unexpected", "0.5")],
                     [0, 0, 0, 4.25], id="fractional-unexpected-counts"),
        pytest.param([("Month-to-month", "1.5"), ("One year", "2.25")],
                     [1.5, 2.25, 0, 0], id="fractional-counts"),
    ],
)
def test_get_category_counts(mock_query, samples, expected):
    mock_query.return_value = metric_results(CATEGORY_LABEL, samples)

    counts = get_category_counts(BASE_URL, CATEGORY_METRIC, CATEGORY_LABEL, CATEGORIES)

    assert isinstance(counts, np.ndarray)
    np.testing.assert_array_equal(counts, expected)
    assert counts.sum() == pytest.approx(sum(float(count) for _, count in samples))


@pytest.mark.parametrize(
    "categories, samples, expected",
    [
        pytest.param(("Two year", "One year", "Month-to-month"),
                     [("One year", "20"), ("Month-to-month", "10")],
                     [0, 20, 10], id="known-categories-without-other"),
        pytest.param(("other", "Month-to-month", "One year"),
                     [("Unexpected", "30"), ("Month-to-month", "10")],
                     [30, 10, 0], id="other-first"),
    ],
)
def test_get_category_counts_custom_order(mock_query, categories, samples, expected):
    mock_query.return_value = metric_results(CATEGORY_LABEL, samples)

    counts = get_category_counts(BASE_URL, CATEGORY_METRIC, CATEGORY_LABEL, categories)

    np.testing.assert_array_equal(counts, expected)


def test_get_category_counts_unexpected_without_other(mock_query):
    mock_query.return_value = metric_results(
        CATEGORY_LABEL, [("One year", "20"), ("Unexpected", "10")]
    )

    with pytest.raises(ValueError, match="Unexpected category without an 'other' category"):
        get_category_counts(BASE_URL, CATEGORY_METRIC, CATEGORY_LABEL, CATEGORIES[:-1])


@pytest.mark.parametrize(
    "kwargs, window",
    [pytest.param({}, "5m", id="default"),
     pytest.param({"window": "15m"}, "15m", id="custom")],
)
def test_get_category_counts_query(mock_query, kwargs, window):
    mock_query.return_value = metric_results(CATEGORY_LABEL, [("One year", "20")])

    get_category_counts(BASE_URL, CATEGORY_METRIC, CATEGORY_LABEL, CATEGORIES, **kwargs)

    mock_query.assert_called_once_with(
        BASE_URL,
        f'sum by (contract_type) (increase(ml_input_contract_total{{job="churn-api"}}[{window}]))',
    )


def test_get_category_counts_empty_response(mock_query):
    mock_query.return_value = []

    with pytest.raises(ValueError, match="No category metrics available"):
        get_category_counts(BASE_URL, CATEGORY_METRIC, CATEGORY_LABEL, CATEGORIES)


@pytest.mark.parametrize(
    "count", ["-1", "NaN", "+Inf", "-Inf"],
    ids=["negative", "nan", "positive-infinity", "negative-infinity"],
)
def test_get_category_counts_invalid_counts(mock_query, count):
    mock_query.return_value = metric_results(CATEGORY_LABEL, [("One year", count)])

    with pytest.raises(ValueError, match="Invalid category counts"):
        get_category_counts(BASE_URL, CATEGORY_METRIC, CATEGORY_LABEL, CATEGORIES)


@pytest.mark.parametrize(
    "count", ["-1", "NaN", "+Inf", "-Inf"],
    ids=["negative", "nan", "positive-infinity", "negative-infinity"],
)
def test_get_category_counts_invalid_unexpected_counts(mock_query, count):
    mock_query.return_value = metric_results(
        CATEGORY_LABEL, [("other", "100"), ("Unexpected", count)]
    )

    with pytest.raises(ValueError, match="Invalid category counts"):
        get_category_counts(BASE_URL, CATEGORY_METRIC, CATEGORY_LABEL, CATEGORIES)


def test_get_category_counts_aggregation_overflow(mock_query):
    mock_query.return_value = metric_results(
        CATEGORY_LABEL, [("other", "1e308"), ("Unexpected", "1e308")]
    )

    with pytest.raises(ValueError, match="Invalid category counts"):
        get_category_counts(BASE_URL, CATEGORY_METRIC, CATEGORY_LABEL, CATEGORIES)
