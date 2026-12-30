<!-- Modification notice: This unofficial security-remediation derivative differs from the NVIDIA upstream file. -->

# NVCF Inference

> **Source docs:** https://docs.nvidia.com/cloud-functions/

## Capability catalog

Match pipeline needs against this table and export the `*_URL` env vars in Step 4.

| Function | Env var | Capabilities | Notes |
|----------|---------|--------------|-------|
| Nurec (Llama 3.1 8B Instruct) | `LLAMA31_8B_URL` / function ID | `text-llm`, `chat` | OpenAI-compat `/v1/chat/completions` |
| Cosmo (Cosmos Predict 1) | `COSMOS_PREDICT1_URL` / function ID | `video-world-model`, `video-generation` | Used by Augmentation |
| Cosmos Transfer 2.5 | `COSMOS_TRANSFER25_URL` | `video-style-transfer` | Optional |
| Qwen2.5 14B | `QWEN25_14B_URL` | `text-llm`, `chat` | Alternative text LLM |
| Qwen3 VL 30B | `QWEN3_VL_30B_URL` | `vlm`, `video-qa`, `chat` | Alternative VLM |

## Prerequisites

| Requirement | Details |
|-------------|---------|
| Brev org | Access to a Brev org whose linked NGC Org has Nurec/Cosmo provisioned |
| NGC Org API key | One key per Brev org — obtain from NGC portal |
| `curl` | For endpoint validation |

## Supporting files

| Path | Use | When |
|------|-----|------|
| `scripts/preflight.sh` | Run first | Checks local tools by default. The operator may request the NVCF endpoint probe using their protected runtime credential. |

## Owner setup

Verify the matching Brev and NGC organizations in their portals. The owner
selects an organization-scoped key and injects it through the approved secret
store. Keep the value out of repository files, shell arguments, chat, and
logs. The credential holder can opt into the status-only NVCF probe using
the preflight script. Obtain exact function and version identifiers from the
authenticated NVCF portal. Keep endpoint settings and secret values separate.

Rotate credentials through the owner-managed store. The operator reviews each
namespace that consumes the key before applying any rollout.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| `401 Unauthorized` | Wrong key type (personal vs org) | Use the Org-level API key, not a personal token |
| `403 Forbidden` | Key not associated with correct NGC org | Verify org in NGC portal matches Brev org |
| Functions list empty | No functions deployed to org | Ask the NVCF function owner for your NGC org to provision Nurec/Cosmo |
| Image pull fails from nvcr.io | `nvcr-pull-secret` missing/stale | Ask the operator to review the namespace pull secret |
