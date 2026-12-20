
#!/usr/bin/env bash
set -euo pipefail

CLUSTER="mlops"
DEPLOYMENT="churn-api"
OVERLAY="k8s/overlays/local"
PLATFORM="linux/amd64"

# Run from the repository root.
cd "$(dirname "$0")/.."

# Validate Kubernetes context.
CURRENT_CONTEXT=$(kubectl config current-context)

if [[ "$CURRENT_CONTEXT" != "kind-${CLUSTER}" ]]; then
    echo "Error: unexpected Kubernetes context: $CURRENT_CONTEXT"
    exit 1
fi

# Read the image from the rendered Kustomize configuration.
RENDERED=$(kubectl kustomize "$OVERLAY")

IMAGE=$(printf '%s\n' "$RENDERED" |
    awk '$1 == "image:" {print $2}')

if [[ $(printf '%s\n' "$IMAGE" | wc -l | tr -d ' ') != "1" ||
      "$IMAGE" != ghcr.io/porwiii/mlops-churn-pipeline:sha-* ]]; then
    echo "Error: expected one versioned GHCR image"
    exit 1
fi

echo "Deploying image: $IMAGE"

# Download the image published by CI.
docker pull --platform "$PLATFORM" "$IMAGE"

# Create a temporary directory for the image archive.
TEMP_DIR=$(mktemp -d)
trap 'rm -rf "$TEMP_DIR"' EXIT

ARCHIVE="$TEMP_DIR/image.tar"

echo "Exporting Docker image..."
docker image save \
    --platform "$PLATFORM" \
    --output "$ARCHIVE" \
    "$IMAGE"

echo "Loading image into kind..."
kind load image-archive "$ARCHIVE" --name "$CLUSTER"

echo "Applying Kustomize configuration..."
kubectl apply -k "$OVERLAY"

echo "Waiting for rollout..."
kubectl rollout status \
    "deployment/$DEPLOYMENT" \
    --timeout=180s

echo "Deployment completed."

kubectl get pods -l app=churn-api

echo "Running image:"
kubectl get deployment "$DEPLOYMENT" \
    -o jsonpath='{.spec.template.spec.containers[0].image}{"\n"}'
