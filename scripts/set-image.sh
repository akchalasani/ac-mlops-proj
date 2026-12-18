#!/usr/bin/env bash
# Point the Kubernetes deployment at a new image tag.
# Usage: bash scripts/set-image.sh <tag>      e.g. the git commit SHA
set -euo pipefail

TAG="${1:?usage: set-image.sh <tag>}"
MANIFEST="k8s/deployment.yaml"

# Replace only the tag after churn-api:, keeping the registry part as it is.
sed -i -E "s#(image: *[^ ]*/churn-api:)[^ ]*#\1${TAG}#" "$MANIFEST"

# Stop the pipeline if nothing matched, rather than deploying the old image silently.
if ! grep -q "churn-api:${TAG}\$" "$MANIFEST"; then
  echo "set-image.sh: could not find a churn-api image line in $MANIFEST" >&2
  exit 1
fi

echo "set $MANIFEST image tag to ${TAG}:"
grep -n "image:" "$MANIFEST"
