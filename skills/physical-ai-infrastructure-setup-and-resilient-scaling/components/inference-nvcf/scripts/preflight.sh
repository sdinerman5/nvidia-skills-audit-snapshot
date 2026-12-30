#!/usr/bin/env bash
# Modification notice: This unofficial security-remediation derivative differs from the NVIDIA upstream file.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

MIN_CURL_VERSION="7.68.0"
MIN_JQ_VERSION="1.6"
PREFLIGHT_SKIP_NETWORK="${PHYSICAL_AI_PREFLIGHT_SKIP_NETWORK:-${ORION_PREFLIGHT_SKIP_NETWORK:-1}}"
PASS=true
WARNINGS=0

fail() { echo "ERROR: $*" >&2; PASS=false; }
warn() { echo "WARNING: $*" >&2; WARNINGS=$((WARNINGS + 1)); }
ok() { echo "OK: $*"; }

require_cmds() {
  local cmd
  for cmd in "$@"; do
    if command -v "${cmd}" >/dev/null 2>&1; then
      ok "${cmd} found ($(command -v "${cmd}"))"
    else
      fail "${cmd} not found in PATH"
    fi
  done
}

version_ge() {
  local got="${1#v}"
  local want="${2#v}"
  got="${got%%[-+]*}"
  want="${want%%[-+]*}"
  awk -v got="${got}" -v want="${want}" '
    BEGIN {
      split(got, g, ".")
      split(want, w, ".")
      for (i = 1; i <= 3; i++) {
        if ((g[i] + 0) > (w[i] + 0)) exit 0
        if ((g[i] + 0) < (w[i] + 0)) exit 1
      }
    }
  '
}

check_min_version() {
  local name="$1"
  local version="$2"
  local min_version="$3"
  if [[ -z "${version}" ]]; then
    fail "could not determine ${name} version; need >= ${min_version}"
  elif version_ge "${version}" "${min_version}"; then
    ok "${name} ${version} >= ${min_version}"
  else
    fail "${name} ${version} < ${min_version}"
  fi
}

finish() {
  if [[ "${PASS}" != "true" ]]; then
    echo "==> inference-nvcf preflight failed" >&2
    exit 1
  fi
  echo "==> inference-nvcf preflight passed (${WARNINGS} warning(s))"
}

echo "==> inference-nvcf preflight"
require_cmds curl jq
check_min_version "curl" "$(curl --version 2>/dev/null | awk 'NR == 1 { print $2; exit }' || printf "")" "${MIN_CURL_VERSION}"
check_min_version "jq" "$(jq --version 2>/dev/null | sed 's/^jq-//' || printf "")" "${MIN_JQ_VERSION}"
if [[ "${PREFLIGHT_SKIP_NETWORK}" != "1" ]]; then
  set +x
  if [[ ! "${NGC_API_KEY:-}" =~ ^[A-Za-z0-9._~+/=-]+$ ]]; then
    fail "Inject a valid NVCF credential through the operator's protected environment"
  else
    if http_code=$(
      printf 'header = "Authorization: Bearer %s"\n' "$NGC_API_KEY" |
        curl --disable --config - --silent --show-error --max-time 15 --output /dev/null \
          --write-out '%{http_code}' https://api.nvcf.nvidia.com/v2/nvcf/functions
    ); then
      [[ "$http_code" == 200 ]] && ok "NVCF functions API reachable" || fail "NVCF functions API returned HTTP $http_code"
    else
      fail "NVCF functions API request failed"
    fi
  fi
else
  ok "Local preflight only"
fi

finish
