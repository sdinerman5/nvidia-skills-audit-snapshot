# Modification notice: This unofficial security-remediation derivative differs from the NVIDIA upstream file.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read only the report path from a bounded PostToolUse event."""
import json
import os
from pathlib import Path
import stat
import sys

MAX_EVENT_BYTES = 256 * 1024


def configured_root() -> Path:
    setting = os.environ.get("MINING_ARTIFACT_ROOT")
    return Path(setting).resolve(strict=True) if setting else Path.cwd().resolve()


def report_path(stream, root: Path) -> Path | None:
    payload = stream.read(MAX_EVENT_BYTES + 1)
    if len(payload) > MAX_EVENT_BYTES:
        raise ValueError("Hook event exceeded the size limit")
    if not payload:
        return None
    event = json.loads(payload)
    if not isinstance(event, dict) or not isinstance(event.get("tool_input"), dict):
        return None
    name = event["tool_input"].get("file_path")
    if not isinstance(name, str) or not name or any(char in name for char in "\x00\r\n"):
        return None
    path = Path(name)
    if path.name != "Mining_Report.md":
        return None
    candidate = root / path
    try:
        resolved = candidate.resolve(strict=True)
    except FileNotFoundError:
        return None
    if not resolved.is_relative_to(root) or resolved != candidate:
        raise ValueError("Report path was outside the run root or redirected")
    details = resolved.lstat()
    if not stat.S_ISREG(details.st_mode) or details.st_nlink != 1:
        raise ValueError("Expected an ordinary report file with one link")
    return resolved


def main() -> int:
    try:
        path = report_path(sys.stdin.buffer, configured_root())
    except (OSError, ValueError):
        print("Mining hook rejected the event or report path.", file=sys.stderr)
        return 2
    if path is not None:
        print(path.as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
