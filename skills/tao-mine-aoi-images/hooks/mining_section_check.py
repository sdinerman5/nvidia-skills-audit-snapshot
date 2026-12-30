# Modification notice: This unofficial security-remediation derivative differs from the NVIDIA upstream file.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the required sections of a local Mining_Report.md."""
import os
import re
import sys

from mining_hook_event import configured_root, report_path

MAX_REPORT_BYTES = 256 * 1024
HEADING = re.compile(r"^##[ \t]+(?:\d+[.)][ \t]+)?(.+?)[ \t]*$", re.MULTILINE)
CHECKS = (
    ("Verdict", ("targets", "mined", "encoder", "topn")),
    ("Inputs", ("target_parquet", "source_pool")),
    ("Encoder Consistency", ("model", "model_path", "match")),
    ("Mining Run", ("topn", "knn_metric", "filter_by_label")),
    ("Per-Label Breakdown", ("label",)),
    ("Output Sanity", ("mined.parquet", "schema")),
    ("Recommended Actions", ("augment", "mined.parquet")),
)


def check_sections(report: str) -> list[str]:
    report = report.replace("\r\n", "\n").replace("\r", "\n")
    warnings = []
    sections = {}
    headings = list(HEADING.finditer(report))
    for index, heading in enumerate(headings):
        title = re.sub(r"\s+\(.*\)$", "", heading.group(1)).casefold()
        end = headings[index + 1].start() if index + 1 < len(headings) else len(report)
        if title in sections:
            warnings.append("Duplicate report section.")
            continue
        sections[title] = report[heading.end():end]

    for title, keywords in CHECKS:
        body = sections.get(title.casefold())
        if body is None:
            warnings.append(f"Missing section: {title}.")
            continue
        word_count = len(body.split())
        if word_count < 30:
            warnings.append(f"{title} has only {word_count} words. Include the recorded run evidence.")
        missing = [keyword for keyword in keywords if keyword not in body.casefold()]
        if missing:
            warnings.append(f"{title} is missing: {', '.join(missing)}.")

        if title == "Inputs":
            rows = re.findall(r"^\s*\|[ \t]*(target_parquet|source_pool(?:_parquet)?)[ \t]*\|", body,
                              re.IGNORECASE | re.MULTILINE)
            if len({row.casefold().removesuffix("_parquet") for row in rows}) < 2:
                warnings.append("Inputs needs both target and source-pool table rows.")
        elif title == "Encoder Consistency" and not re.search(
            r"\bmatch\??[ \t]*[:=]?[ \t]*(?:yes|true|same)\b|\bmatch\??[ \t]*[:=]?[ \t]*✓",
            body,
            re.IGNORECASE,
        ):
            warnings.append("Encoder Consistency must confirm that both steps used the same encoder.")
    return warnings


def main() -> int:
    if os.environ.get("MINING_HOOKS") == "0":
        return 0
    try:
        path = report_path(sys.stdin.buffer, configured_root())
        if path is None:
            return 0
        with path.open("rb") as handle:
            contents = handle.read(MAX_REPORT_BYTES + 1)
        if len(contents) > MAX_REPORT_BYTES:
            raise ValueError("Mining report exceeded the size limit")
        warnings = check_sections(contents.decode("utf-8"))
    except (OSError, ValueError):
        print("Mining section check rejected the event or report.", file=sys.stderr)
        return 2
    if warnings:
        print("MINING SECTION ISSUES:")
        for warning in warnings:
            print(f"  - {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
