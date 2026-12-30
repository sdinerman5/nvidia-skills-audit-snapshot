<!-- Modification notice: This unofficial security-remediation derivative differs from the NVIDIA upstream file. -->

# Git workflow for the owner

Use Git as the durable journal for owner-run experiments. The skill proposes names and compares receipts. The repository owner creates branches, commits file changes, and submits jobs using their approved workflow.

## Branches and commits

- Use a common prefix such as `autoresearch/2026-03-24-dapo-qwen2p5`.
- Use a dedicated baseline branch for the unmodified recipe and one branch per hypothesis.
- Record the baseline's parent commit. Use that parent for clean comparisons, and record any other choice in the ledger.
- Keep one narrow hypothesis per commit. Preserve unrelated dirty work and use a separate owner-provided worktree when changes overlap.
- Keep all study branches, including crashes, for reproducibility.

## Result ledger

Record the branch, parent commit, experiment commit, job ID, and sanitized log location in the [ledger](experiment-log-template.md). Mark a result as `keep` when evidence supports the proposed change, `discard` when the comparison is valid and the change is unhelpful, or `crash` when no valid metric was produced. Store generated artifacts separately from committed recipe changes unless the owner requests otherwise.
