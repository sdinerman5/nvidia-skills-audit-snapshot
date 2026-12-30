<!-- Modification notice: This unofficial security-remediation derivative differs from the NVIDIA upstream file. -->

# HuggingFace Fine-Tune Push And Rerun

Manual publication handoff, rerun-skill emission, error playbook usage, and communication expectations from the pre-refactor guide.

Load this file only when the compact `SKILL.md` points here for the current task. If this reference conflicts with `SKILL.md`, `skill_info.yaml`, schemas, or platform/model skills, the compact/current source wins.

## Contents

- Error playbook
- Communication style

### Step 6 — Emit rerun skill

Keep the final or merged checkpoint and reports in the local output folder.
Emit `<output_dir>/skills/run-<short>/SKILL.md` using
`references/pipeline-skill-template.md`, with every placeholder substituted
and with the documented metadata and copyright notice.

Report local output paths and baseline-to-fine-tuned metrics. Use the
publication handoff in `references/hub-push.md` if requested.

---

## Error playbook

When you hit a known runtime error, consult `references/error-playbook.md`
before redesigning anything — it carries the symptom → minimal-fix table
(NGC ENTRYPOINT, PyTorch 2.5 SDPA+GQA bug, `transformers>=4.51`
`@check_model_inputs` regression, numpy 2.x ABI break, Albumentations
degenerate bbox, PEFT + gradient_checkpointing, Idefics3 / SmolVLM SDPA,
LoRA target-regex breadth, missing CV augmentation, OOM at step 0, …).

When a row in that table fires twice across runs, lift it into
`compat-workarounds.md` with a `detect` rule — that registry is the
durable form, auto-applied in Step 1d before the error has a chance to fire.

---

## Communication style

- Terse. No filler, no restating the request. One-word answers when appropriate.
- Include actual artifact paths and URLs when they exist.
- On error: state what went wrong, why, what you changed. No menus.
- Never present "Option A/B/C" for a request that has a clear answer. Act.
