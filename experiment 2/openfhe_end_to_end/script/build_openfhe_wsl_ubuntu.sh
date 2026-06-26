#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXPERIMENT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${EXPERIMENT_DIR}/../.." && pwd)"
OPENFHE_ROOT="${REPO_ROOT}/openfhe"
OPENFHE_BUILD="${OPENFHE_ROOT}/build"
OPENFHE_INSTALL="${OPENFHE_ROOT}/install"
CPP_DIR="${EXPERIMENT_DIR}/cpp"
CPP_BUILD="${CPP_DIR}/build"

echo "Repo root: ${REPO_ROOT}"
echo "OpenFHE root: ${OPENFHE_ROOT}"

if [[ ! -f "${OPENFHE_ROOT}/CMakeLists.txt" ]]; then
  echo "OpenFHE source tree not found: ${OPENFHE_ROOT}" >&2
  exit 1
fi

if command -v apt-get >/dev/null 2>&1; then
  echo "Detected apt-get. Installing build dependencies may require sudo."
  sudo apt-get update
  sudo apt-get install -y build-essential cmake git
fi

cmake -S "${OPENFHE_ROOT}" -B "${OPENFHE_BUILD}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED=ON \
  -DBUILD_STATIC=OFF \
  -DBUILD_UNITTESTS=OFF \
  -DBUILD_EXAMPLES=OFF \
  -DBUILD_BENCHMARKS=OFF \
  -DCMAKE_INSTALL_PREFIX="${OPENFHE_INSTALL}"

cmake --build "${OPENFHE_BUILD}" -j"$(nproc)"
cmake --install "${OPENFHE_BUILD}"

cmake -S "${CPP_DIR}" -B "${CPP_BUILD}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="${OPENFHE_INSTALL}"

cmake --build "${CPP_BUILD}" -j"$(nproc)"

echo ""
echo "OpenFHE C++ environment is ready."
echo "Run:"
echo "  ${CPP_BUILD}/openfhe_ckks_bootstrap_micro"
