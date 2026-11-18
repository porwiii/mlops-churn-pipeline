from prometheus_client import Counter, Histogram


PREDICTIONS = Counter(
    "prediction_total",
    "Number of predictions by predicted class",
    ["predicted_class"],
)

PREDICTION_PROBABILITY = Histogram(
    "prediction_probability",
    "Distribution of predicted churn probabilities",
    buckets=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5,
             0.6, 0.7, 0.8, 0.9, 1.0),
)

HTTP_REQUESTS = Counter(
    "http_requests_total",
    "Total number of HTTP requests",
    ["method", "endpoint", "status_code"],
)

HTTP_REQUEST_DURATION = Histogram(
    "http_request_duration_seconds",
    "HTTP request duration in seconds",
    ["method", "endpoint"],
    buckets=(
        0.005, 0.01, 0.025, 0.05,
        0.1, 0.25, 0.5, 1.0, 2.5, 5.0
    ),
)
