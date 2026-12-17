#!/usr/bin/env bash
set -euo pipefail

REGISTRY="ghcr.io/porwiii/mlops-churn-pipeline"
CLUSTER="mlops"
DEPLOYMENT="churn-api"
CONTAINER="churn-api"
PLATFORM="linux/amd64"

if [[ $# -ne 1 ]]; then
    echo "Usage: $0 <full-commit-sha>"
    exit 1
fi

SHA="$1"

if [[ ! "$SHA" =~ ^[0-9a-f]{40}$ ]]; then
    echo "Error: expected a full 40-character commit SHA"
    exit 1
fi

IMAGE="${REGISTRY}:sha-${SHA}"

# Prevent accidental deployment to another cluster.
CURRENT_CONTEXT=$(kubectl config current-context)

if [[ "$CURRENT_CONTEXT" != "kind-${CLUSTER}" ]]; then
    echo "Error: unexpected Kubernetes context: $CURRENT_CONTEXT"
    exit 1
fi

echo "Deploying: $IMAGE"
echo "Cluster: $CLUSTER"

# Download image built by GitHub Actions.
docker pull --platform "$PLATFORM" "$IMAGE"

# Work around kind/containerd multi-platform import issues.
ARCHIVE=$(mktemp "${TMPDIR:-/tmp/}churn-api.XXXXXX.tar")

cleanup() {
    rm -f "$ARCHIVE"
}

trap cleanup EXIT

echo "Exporting image..."
docker image save \
    --platform "$PLATFORM" \
    --output "$ARCHIVE" \
    "$IMAGE"

echo "Loading image into kind..."
kind load image-archive "$ARCHIVE" --name "$CLUSTER"

# Update the running Deployment.
echo "Updating Kubernetes Deployment..."
kubectl set image \
    "deployment/${DEPLOYMENT}" \
    "${CONTAINER}=${IMAGE}"

echo "Waiting for rollout..."
if ! kubectl rollout status \
    "deployment/${DEPLOYMENT}" \
    --timeout=180s; then

    echo "Deployment failed or timed out."
    echo "Inspect pods and consider rollback:"
    echo "  kubectl get pods -l app=churn-api"
    echo "  kubectl rollout undo deployment/churn-api"
    exit 1
fi

echo "Deployment successful."
kubectl get pods -l app=churn-api

echo "Running image:"
kubectl get deployment "$DEPLOYMENT" \
    -o jsonpath='{.spec.template.spec.containers[0].image}{"\n"}'
