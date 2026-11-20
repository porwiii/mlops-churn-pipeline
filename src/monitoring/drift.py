import numpy as np


def calculate_psi(
    reference_counts,
    current_counts,
    epsilon=1e-6,
):
    reference = np.asarray(
        reference_counts,
        dtype=float,
    )

    current = np.asarray(
        current_counts,
        dtype=float,
    )

    if reference.shape != current.shape:
        raise ValueError("Histogram shapes must match")

    if reference.ndim != 1:
        raise ValueError("Expected one-dimensional histograms")

    if (
        not np.all(np.isfinite(reference))
        or not np.all(np.isfinite(current))
        or np.any(reference < 0)
        or np.any(current < 0)
    ):
        raise ValueError("Invalid histogram counts")

    if reference.sum() <= 0 or current.sum() <= 0:
        raise ValueError("Empty distribution")

    p = reference / reference.sum()
    q = current / current.sum()

    p = np.clip(p, epsilon, None)
    q = np.clip(q, epsilon, None)

    p = p / p.sum()
    q = q / q.sum()

    return float(
        np.sum((q - p) * np.log(q / p))
    )


MONTHLY_CHARGES_BUCKETS = (
    20, 30, 40, 50, 60, 70,
    80, 90, 100, 110, 120,
)

TENURE_BUCKETS = (6, 12, 18, 24, 36, 48, 60, 72)

CONTRACT_CATEGORIES = (
    "Month-to-month",
    "One year",
    "Two year",
    "other",
)

def create_category_counts(values, categories):
    indices = {
        category: i
        for i, category in enumerate(categories)
    }

    counts = np.zeros(len(categories))

    for value in values:
        index = indices.get(value, indices["other"])
        counts[index] += 1

    return counts


def create_histogram(values, buckets):
    values = np.asarray(values, dtype=float)

    if not np.all(np.isfinite(values)):
        raise ValueError("Invalid input values")

    indices = np.searchsorted(
        buckets,
        values,
        side="left",
    )

    return np.bincount(
        indices,
        minlength=len(buckets) + 1,
    )