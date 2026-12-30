# Modification notice: This unofficial security-remediation derivative differs from the NVIDIA upstream file.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

#!/usr/bin/env python3
"""Inventory one approved skill without importing or quoting its source."""
import argparse
import json
import os
from pathlib import Path
import re
import stat

MAX_DEFINITION_BYTES = 256 * 1024
MAX_LISTED_FILES = 300
EXCLUDED_NAMES = {
    "secrets", "secret", "credentials", "credential", "private",
    "ssh", "auth", "node_modules", "__pycache__",
}
EXCLUDED_SUFFIXES = (".env", ".pem", ".key", ".pfx", ".p12")
NAME_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*", re.IGNORECASE)
VERSION_PATTERN = re.compile(r"v?[0-9]+(?:\.[0-9]+){0,3}(?:[-+][a-zA-Z0-9.-]+)?")
LICENSE_PATTERN = re.compile(r"[A-Za-z0-9.+()-]+(?: (?:AND|OR|WITH) [A-Za-z0-9.+()-]+)*")
CREDENTIAL_WORDS = re.compile(r"\b(?:api[ -]?key|oauth|access token|credentials?)\b", re.IGNORECASE)
MCP_WORD = re.compile(r"\bMCP\b")


def allowed_name(name):
    lowered = name.casefold()
    return (
        not lowered.startswith(".")
        and Path(lowered).stem not in EXCLUDED_NAMES
        and not lowered.endswith(EXCLUDED_SUFFIXES)
    )


def local_stat(path):
    metadata = path.lstat()
    if stat.S_ISLNK(metadata.st_mode) or getattr(metadata, "st_file_attributes", 0) & getattr(
        stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0
    ):
        return None
    return metadata


def definition_metadata(root):
    definition = root / "SKILL.md"
    if not definition.exists():
        definition = root / "skill.md"
    metadata = local_stat(definition)
    if metadata is None or not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
        raise ValueError("The skill definition must be a regular, unlinked local file")
    with definition.open("rb") as handle:
        raw = handle.read(MAX_DEFINITION_BYTES + 1)
    if len(raw) > MAX_DEFINITION_BYTES:
        raise ValueError("The skill definition exceeds the metadata scan limit")
    text = raw.decode("utf-8")
    frontmatter = {}
    lines = text.splitlines()
    if lines and lines[0] == "---" and "---" in lines[1:]:
        end = lines.index("---", 1)
        for line in lines[1:end]:
            key, separator, value = line.partition(":")
            if separator and key in {"name", "version", "license"}:
                frontmatter[key] = value.strip().strip("\"'")
    accepted = {}
    for key, pattern in (("name", NAME_PATTERN), ("version", VERSION_PATTERN), ("license", LICENSE_PATTERN)):
        value = frontmatter.get(key, "")
        if len(value) <= 120 and pattern.fullmatch(value):
            accepted[key] = value
    accepted["mentions_credentials"] = bool(CREDENTIAL_WORDS.search(text))
    accepted["mentions_mcp"] = bool(MCP_WORD.search(text))
    return accepted


def inventory(root):
    files = []
    for directory, children, filenames in os.walk(root, followlinks=False):
        base = Path(directory)
        children[:] = [
            name for name in sorted(children)
            if allowed_name(name) and local_stat(base / name) is not None
        ]
        for name in sorted(filenames):
            if not allowed_name(name):
                continue
            path = base / name
            metadata = local_stat(path)
            if metadata is None or not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
                continue
            if len(files) == MAX_LISTED_FILES:
                return files, True
            files.append(path.relative_to(root).as_posix())
    return files, False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("skill_directory", type=Path)
    args = parser.parse_args()
    root = args.skill_directory.absolute()
    try:
        if root != root.resolve() or not root.is_dir() or local_stat(root) is None:
            raise ValueError("Supply the actual local skill directory without path redirects")
        facts = definition_metadata(root)
        files, truncated = inventory(root)
    except (OSError, UnicodeError, ValueError) as error:
        parser.exit(2, f"Discovery failed: {error}\n")
    print(json.dumps({
        "definition_metadata": facts,
        "skill_local_files": files,
        "inventory_truncated": truncated,
        "source_review": "A human reviewer may provide scoped excerpts; no source text is copied here.",
    }, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
