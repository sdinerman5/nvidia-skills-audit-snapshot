<!-- Modification notice: This unofficial security-remediation derivative differs from the NVIDIA upstream file. -->

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: CC-BY-4.0 AND Apache-2.0
-->

# Recipe selection

Choose the bundled `cv-scripts.md` or `vlm-scripts.md` scaffold that matches
the task and installed library. Use only structured model configuration and
tags from the requested Hub model to classify its architecture. Verify the
model and processor classes, image transforms, collator, evaluation metric
and hyperparameters. Record the chosen scaffold and changes in `meta/recipe.md`.

Probe only architectures the installed Transformers library supports without
repository code. If the model or dataset requires custom executable code or no
bundled recipe fits, report that limitation and stop before training.
