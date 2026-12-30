#!/bin/bash
# Modification notice: This unofficial security-remediation derivative differs from the NVIDIA upstream file.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Hook: Package explicitly listed files from the current mining run.
# Trigger: PostToolUse on Write for Mining_Report.md.
set -euo pipefail
[[ "${MINING_HOOKS:-1}" != "0" ]] || exit 0

report_path=$(python3 "$(dirname -- "$0")/mining_hook_event.py") || exit 2
[[ -n "$report_path" ]] || exit 0
[[ "${report_path##*/}" == "Mining_Report.md" ]] || exit 0
[[ -f "$report_path" && ! -L "$report_path" ]] || exit 0

report_dir=$(dirname -- "$report_path")
if [[ "$report_dir" == */mining_results/* ]]; then
  printf 'Mining run already packaged in: %s\n' "$report_dir"
  exit 0
fi

timestamp=$(date +"%Y-%m-%d_%H%M%S")
output_root="$report_dir/mining_results"
[[ ! -L "$output_root" ]] || {
  printf 'Refusing to package into a linked output directory.\n' >&2
  exit 1
}
mkdir -p -- "$output_root"
out_dir="$output_root/$timestamp"
mkdir -- "$out_dir"

artifacts=(
  Mining_Report.md
  embedding_spec.yaml
  mining_spec.yaml
  target_embeddings.parquet
  source_embeddings.parquet
  mined_candidates.parquet
  mined.parquet
  mining_summary.txt
  mining_history_summary.json
)
for artifact in "${artifacts[@]}"; do
  source_file="$report_dir/$artifact"
  if [[ -f "$source_file" && ! -L "$source_file" ]]; then
    cp -- "$source_file" "$out_dir/$artifact"
  fi
done

printf 'Mining run packaged to: %s\n' "$out_dir"
