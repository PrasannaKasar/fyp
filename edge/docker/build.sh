#!/usr/bin/env bash
# Build both edge images. Run from anywhere: edge/docker/build.sh
set -euo pipefail
cd "$(dirname "$0")/.."
docker build -q -f docker/Dockerfile.ort   -t fyp-edge:ort   .
docker build -q -f docker/Dockerfile.torch -t fyp-edge:torch .
docker image ls fyp-edge
