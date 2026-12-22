import time

import pandas as pd
import requests

import argparse


API_URL = "http://127.0.0.1:8000/predict"
DATA_PATH = "data/processed/churn"


def simulate_traffic(
    n_requests=100,
    interval=1.0,
    mode="normal",
    api_url=API_URL):

    df = pd.read_parquet(DATA_PATH)

    df = select_population(df, mode)

    X = df.drop(columns=["customerID", "Churn"])

    print(f"Mode: {mode}")
    print(f"Population size: {len(X)}")

    # Reszta istniejącego kodu bez zmian
    for i in range(n_requests):
        customer = X.sample(n=1).iloc[0]
        payload = customer.to_dict()

        try:
            response = requests.post(
                api_url,
                json=payload,
                timeout=10,
            )

            print(
                f"Request {i + 1}: "
                f"{response.status_code} - {response.text}"
            )

        except requests.RequestException as e:
            print(f"Request failed: {e}")

        time.sleep(interval)

def select_population(df, mode):
    if mode == "normal":
        return df

    elif mode == "charges_drift":
        threshold = df["MonthlyCharges"].quantile(0.75)
        return df[df["MonthlyCharges"] >= threshold]

    elif mode == "tenure_drift":
        return df[df["tenure"] <= 12]

    else:
        raise ValueError(f"Unknown mode: {mode}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=[
            "normal",
            "charges_drift",
            "tenure_drift",
        ],
        default="normal",
    )

    parser.add_argument(
        "--n-requests",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--api-url",
        default=API_URL,
        help="Full prediction endpoint URL",
    )

    args = parser.parse_args()

    simulate_traffic(
        n_requests=args.n_requests,
        interval=args.interval,
        mode=args.mode,
        api_url=args.api_url,
    )
