import pandas as pd

from src.monitoring.drift import (
    calculate_psi,
    create_histogram,
    MONTHLY_CHARGES_BUCKETS,
)


df = pd.read_parquet("data/processed/churn")

reference = df.sample(n=2000, random_state=42)
remaining = df.drop(index=reference.index)

normal = remaining.sample(n=300, random_state=43)

threshold = reference["MonthlyCharges"].quantile(0.75)

drifted = remaining[
    remaining["MonthlyCharges"] >= threshold
].sample(n=300, random_state=44)


reference_hist = create_histogram(
    reference["MonthlyCharges"],
    MONTHLY_CHARGES_BUCKETS,
)

for name, data in [
    ("normal", normal),
    ("drifted", drifted),
]:
    current_hist = create_histogram(
        data["MonthlyCharges"],
        MONTHLY_CHARGES_BUCKETS,
    )

    psi = calculate_psi(
        reference_hist,
        current_hist,
    )

    print(f"{name}: PSI = {psi:.4f}")