# Modification notice: This unofficial security-remediation derivative differs from the NVIDIA upstream file.
"""Categorize a bounded OSMO log stream without emitting any log text."""
import json
import re
import sys

MAX_BYTES = 256 * 1024
CATEGORIES = {
    "resource_exhausted": re.compile(rb"out of memory|\boom\b|exit(?: code)?[ :]+137", re.I),
    "image_pull": re.compile(rb"imagepullbackoff|errimagepull", re.I),
    "network_timeout": re.compile(rb"connection timed out|deadline exceeded", re.I),
    "application_error": re.compile(rb"\btraceback\b|\bexception\b|\bfatal\b", re.I),
}


def summarize(data: bytes) -> dict:
    lines = data[:MAX_BYTES].splitlines()
    return {
        "truncated": len(data) > MAX_BYTES,
        "categories": {
            category: sum(bool(pattern.search(line)) for line in lines)
            for category, pattern in CATEGORIES.items()
        },
    }


if __name__ == "__main__":
    print(json.dumps(summarize(sys.stdin.buffer.read(MAX_BYTES + 1))))
