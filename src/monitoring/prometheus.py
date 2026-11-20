import requests
import numpy as np


def query_prometheus(base_url, query):
    response = requests.get(
        f"{base_url}/api/v1/query",
        params={"query": query},
        timeout=10,
    )

    response.raise_for_status()
    payload = response.json()

    if payload["status"] != "success":
        raise RuntimeError("Prometheus query failed")

    return payload["data"]["result"]


def get_histogram(base_url, metric, buckets, window="5m"):
    query = (
        f'sum by (le) ('
        f'increase({metric}_bucket'
        f'{{job="churn-api"}}[{window}]))'
    )

    results = query_prometheus(base_url, query)

    counts_by_boundary = {
        float(item["metric"]["le"]): float(item["value"][1])
        for item in results
    }

    boundaries = [*buckets, float("inf")]

    if set(counts_by_boundary) != set(boundaries):
        raise ValueError("Missing or unexpected histogram buckets")

    cumulative = np.array([
        counts_by_boundary[boundary]
        for boundary in boundaries
    ])

    counts = np.diff(cumulative, prepend=0)

    if not np.all(np.isfinite(counts)) or np.any(counts < -1e-6):
        raise ValueError("Invalid histogram counts")

    return np.maximum(counts, 0)

def get_category_counts(
    base_url,
    metric,
    label,
    categories,
    window="5m",
):
    query = (
        f'sum by ({label}) ('
        f'increase({metric}'
        f'{{job="churn-api"}}[{window}]))'
    )

    results = query_prometheus(base_url, query)

    if not results:
        raise ValueError("No category metrics available")

    counts_by_category = {
        item["metric"][label]: float(item["value"][1])
        for item in results
    }

    counts = np.array([
        counts_by_category.get(category, 0.0)
        for category in categories
    ])

    if not np.all(np.isfinite(counts)) or np.any(counts < 0):
        raise ValueError("Invalid category counts")

    return counts