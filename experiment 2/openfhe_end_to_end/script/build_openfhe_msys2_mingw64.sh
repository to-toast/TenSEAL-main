#!/usr/bin/env bash
set -euo pipefail

export MSYSTEM="${MSYSTEM:-MINGW64}"
export CHERE_INVOKING=1
export PATH="/mingw64/bin:/usr/bin:${PATH}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXPERIMENT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${EXPERIMENT_DIR}/../.." && pwd)"
if [[ -n "${OPENFHE_ROOT_OVERRIDE:-}" ]]; then
  OPENFHE_ROOT="${OPENFHE_ROOT_OVERRIDE}"
elif [[ -f "${REPO_ROOT}/openfhe-development/CMakeLists.txt" ]]; then
  OPENFHE_ROOT="${REPO_ROOT}/openfhe-development"
else
  OPENFHE_ROOT="${REPO_ROOT}/openfhe"
fi

OPENFHE_BUILD="${REPO_ROOT}/openfhe-build-mingw64-default"
OPENFHE_INSTALL="${OPENFHE_ROOT}/install-mingw64"
CPP_DIR="${EXPERIMENT_DIR}/cpp"
CPP_BUILD="${CPP_DIR}/build-mingw64-default"
OPENFHE_REPO="https://github.com/openfheorg/openfhe-development.git"
OPENFHE_TAG="${OPENFHE_TAG:-v1.5.1}"

echo "MSYSTEM: ${MSYSTEM}"
echo "Repo root: ${REPO_ROOT}"
echo "OpenFHE root: ${OPENFHE_ROOT}"
echo "OpenFHE build: ${OPENFHE_BUILD}"
echo "OpenFHE install: ${OPENFHE_INSTALL}"
echo "CNN micro build: ${CPP_BUILD}"
echo "OpenFHE tag fallback: ${OPENFHE_TAG}"

if command -v pacman >/dev/null 2>&1; then
  pacman -S --needed --noconfirm \
    git \
    mingw-w64-x86_64-cmake \
    mingw-w64-x86_64-gcc
fi

if [[ ! -d "${OPENFHE_ROOT}/.git" ]]; then
  if [[ -e "${OPENFHE_ROOT}" ]]; then
    echo "Refusing to overwrite non-git OpenFHE path: ${OPENFHE_ROOT}" >&2
    exit 1
  fi
  git clone --depth 1 --branch "${OPENFHE_TAG}" "${OPENFHE_REPO}" "${OPENFHE_ROOT}"
else
  echo "Using existing OpenFHE git checkout. No checkout/reset will be performed."
  git -C "${OPENFHE_ROOT}" describe --tags --always --dirty || true
fi

if [[ ! -d "${OPENFHE_ROOT}/third-party/cereal" ]]; then
  git -C "${OPENFHE_ROOT}" submodule update --init --recursive --depth 1
fi

cmake -S "${OPENFHE_ROOT}" -B "${OPENFHE_BUILD}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/mingw64/bin/gcc.exe \
  -DCMAKE_CXX_COMPILER=/mingw64/bin/g++.exe \
  -DBUILD_SHARED=ON \
  -DBUILD_STATIC=OFF \
  -DBUILD_UNITTESTS=OFF \
  -DBUILD_EXAMPLES=OFF \
  -DBUILD_BENCHMARKS=OFF \
  -DCMAKE_INSTALL_PREFIX="${OPENFHE_INSTALL}"

cmake --build "${OPENFHE_BUILD}" --parallel "$(nproc)"
cmake --install "${OPENFHE_BUILD}"

cmake -S "${CPP_DIR}" -B "${CPP_BUILD}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/mingw64/bin/gcc.exe \
  -DCMAKE_CXX_COMPILER=/mingw64/bin/g++.exe \
  -DCMAKE_PREFIX_PATH="${OPENFHE_INSTALL}"

cmake --build "${CPP_BUILD}" --parallel "$(nproc)"

echo ""
echo "OpenFHE MinGW64 environment is ready."
echo "Run:"
echo "  ${CPP_BUILD}/openfhe_ckks_bootstrap_micro.exe"
