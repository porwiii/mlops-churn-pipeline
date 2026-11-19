import numpy as np
import pytest

from src.monitoring.drift import calculate_psi


def test_identical_distributions():
    reference = [20, 30, 30, 20]
    current = [20, 30, 30, 20]

    assert calculate_psi(
        reference, current
    ) == pytest.approx(0.0)


def test_different_sample_sizes():
    reference = [20, 30, 30, 20]
    current = [40, 60, 60, 40]

    assert calculate_psi(
        reference, current
    ) == pytest.approx(0.0)


def test_significant_drift():
    reference = [20, 30, 30, 20]
    current = [2, 8, 30, 60]

    assert calculate_psi(reference, current) > 0.25


def test_empty_bucket():
    result = calculate_psi(
        [20, 30, 50],
        [0, 30, 70],
    )

    assert np.isfinite(result)
    assert result > 0


def test_empty_distribution():
    with pytest.raises(ValueError):
        calculate_psi([20, 30], [0, 0])