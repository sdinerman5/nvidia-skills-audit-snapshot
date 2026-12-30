#!/usr/bin/env bash
# Modification notice: This unofficial security-remediation derivative differs from the NVIDIA upstream file.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

MIN_DRIVER_VERSION="${TAO_MIN_DRIVER_VERSION:-580}"
MIN_CUDA_VERSION="${TAO_MIN_CUDA_VERSION:-13.0}"
MIN_CONTAINER_TOOLKIT_VERSION="${TAO_MIN_CONTAINER_TOOLKIT_VERSION:-1.19.0}"
BACKEND="docker"

usage() {
  cat <<'USAGE'
Usage: setup-nvidia-gpu-host.sh [--backend docker|kubernetes] [--check-only]
                                [--min-driver-version VERSION]
                                [--min-cuda-version VERSION]
                                [--min-container-toolkit-version VERSION]

Checks the TAO GPU host runtime without making host changes. Default minimum
versions are NVIDIA driver 580, CUDA Toolkit 13.0, and NVIDIA Container
Toolkit 1.19.0. Docker backends also require Docker's NVIDIA runtime.
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --backend)
      BACKEND="${2:-}"
      shift 2
      ;;
    --check-only)
      shift
      ;;
    --install)
      echo "Host changes are outside this diagnostic. Ask the host administrator to provision the reported prerequisites." >&2
      exit 2
      ;;
    --min-driver-version)
      MIN_DRIVER_VERSION="${2:-}"
      shift 2
      ;;
    --min-cuda-version)
      MIN_CUDA_VERSION="${2:-}"
      shift 2
      ;;
    --min-container-toolkit-version)
      MIN_CONTAINER_TOOLKIT_VERSION="${2:-}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

for requirement in \
  "$MIN_DRIVER_VERSION" \
  "$MIN_CUDA_VERSION" \
  "$MIN_CONTAINER_TOOLKIT_VERSION"; do
  if [[ ! "$requirement" =~ ^[0-9]+([.][0-9]+)*$ ]]; then
    echo "Version requirements must contain only numeric dot-separated components: '$requirement'" >&2
    exit 2
  fi
done

CUDA_PATH="/usr/local/cuda-$MIN_CUDA_VERSION"

case "$BACKEND" in
  docker|local-docker|kubernetes|k8s) ;;
  *)
    echo "Unsupported backend: $BACKEND" >&2
    exit 2
    ;;
esac

have() {
  command -v "$1" >/dev/null 2>&1
}

version_ge() {
  local actual="$1" required="$2" index actual_part required_part
  local -a actual_parts required_parts
  IFS=. read -r -a actual_parts <<< "$actual"
  IFS=. read -r -a required_parts <<< "$required"
  for ((index = 0; index < ${#actual_parts[@]} || index < ${#required_parts[@]}; index++)); do
    actual_part="${actual_parts[index]:-0}"
    required_part="${required_parts[index]:-0}"
    ((10#$actual_part > 10#$required_part)) && return 0
    ((10#$actual_part < 10#$required_part)) && return 1
  done
  return 0
}

extract_numeric_version() {
  grep -Eo '[0-9]+([.][0-9]+)+' | head -n 1
}

driver_version() {
  have nvidia-smi || return 1
  nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null \
    | head -n 1 | tr -d '[:space:]'
}

driver_ok() {
  local version
  have nvidia-smi || return 1
  nvidia-smi -L >/dev/null 2>&1 || return 1
  version="$(driver_version)"
  [[ -n "$version" ]] && version_ge "$version" "$MIN_DRIVER_VERSION"
}

cuda_version() {
  local nvcc=""
  if [[ -x "${CUDA_PATH}/bin/nvcc" ]]; then
    nvcc="${CUDA_PATH}/bin/nvcc"
  elif [[ -x /usr/local/cuda/bin/nvcc ]]; then
    nvcc=/usr/local/cuda/bin/nvcc
  elif have nvcc; then
    nvcc="$(command -v nvcc)"
  else
    return 1
  fi
  "$nvcc" --version 2>/dev/null \
    | sed -n 's/.*release \([0-9][0-9.]*\).*/\1/p' | head -n 1
}

cuda_ok() {
  local version
  version="$(cuda_version)"
  [[ -n "$version" ]] && version_ge "$version" "$MIN_CUDA_VERSION"
}

container_toolkit_version() {
  local installed=""
  if have dpkg-query; then
    installed="$(dpkg-query -W -f='${Version}' nvidia-container-toolkit 2>/dev/null || true)"
  fi
  if [[ -z "$installed" ]] && have rpm; then
    installed="$(rpm -q --queryformat '%{VERSION}' nvidia-container-toolkit 2>/dev/null \
      | grep -v '^package ' || true)"
  fi
  if [[ -z "$installed" ]] && have nvidia-ctk; then
    installed="$(nvidia-ctk --version 2>/dev/null | head -n 1)"
  fi
  [[ -n "$installed" ]] || return 1
  printf '%s\n' "$installed" | extract_numeric_version
}

container_toolkit_ok() {
  local version
  version="$(container_toolkit_version)"
  [[ -n "$version" ]] \
    && version_ge "$version" "$MIN_CONTAINER_TOOLKIT_VERSION"
}

docker_installed_ok() {
  have docker
}

docker_runtime_ok() {
  docker_installed_ok && docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -q '"nvidia"'
}

kubernetes_gpu_ok() {
  have kubectl || return 2
  local gpu
  gpu="$(kubectl get nodes -o jsonpath='{range .items[*]}{.status.allocatable.nvidia\.com/gpu}{"\n"}{end}' 2>/dev/null | grep -v '^$' | head -n 1 || true)"
  [[ -n "$gpu" && "$gpu" != "0" ]]
}

print_status() {
  local detected_driver detected_cuda detected_toolkit
  detected_driver="$(driver_version || true)"
  detected_cuda="$(cuda_version || true)"
  detected_toolkit="$(container_toolkit_version || true)"

  if driver_ok; then
    echo "OK: NVIDIA driver ${detected_driver} >= ${MIN_DRIVER_VERSION}"
  else
    echo "MISSING: visible GPU with NVIDIA driver >= ${MIN_DRIVER_VERSION} (detected: ${detected_driver:-none})"
  fi

  if cuda_ok; then
    echo "OK: CUDA Toolkit ${detected_cuda} >= ${MIN_CUDA_VERSION}"
  else
    echo "MISSING: CUDA Toolkit >= ${MIN_CUDA_VERSION} (detected: ${detected_cuda:-none})"
  fi

  if container_toolkit_ok; then
    echo "OK: NVIDIA Container Toolkit ${detected_toolkit} >= ${MIN_CONTAINER_TOOLKIT_VERSION}"
  else
    echo "MISSING: NVIDIA Container Toolkit >= ${MIN_CONTAINER_TOOLKIT_VERSION} (detected: ${detected_toolkit:-none})"
  fi

  if [[ "$BACKEND" == "docker" || "$BACKEND" == "local-docker" ]]; then
    if ! docker_installed_ok; then
      echo "MISSING: Docker is not installed."
    elif docker_runtime_ok; then
      echo "OK: Docker NVIDIA runtime configured"
    else
      echo "MISSING: Docker NVIDIA runtime not configured or Docker unreachable"
    fi
  fi

  if [[ "$BACKEND" == "kubernetes" || "$BACKEND" == "k8s" ]]; then
    if kubernetes_gpu_ok; then
      echo "OK: Kubernetes reports nvidia.com/gpu allocatable"
    else
      local rc=$?
      if [[ "$rc" -eq 2 ]]; then
        echo "WARN: kubectl not found; cannot check cluster GPU capacity"
      else
        echo "WARN: Kubernetes does not report nvidia.com/gpu allocatable"
      fi
    fi
  fi

}

runtime_ok() {
  driver_ok && cuda_ok && container_toolkit_ok || return 1
  if [[ "$BACKEND" == "docker" || "$BACKEND" == "local-docker" ]]; then
    docker_runtime_ok
    return $?
  fi
  return 0
}

print_status
if runtime_ok; then
  exit 0
fi

echo "Ask the host administrator to provision the missing prerequisites and rerun this check."
exit 1
