<!-- Modification notice: This unofficial security-remediation derivative differs from the NVIDIA upstream file. -->

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: CC-BY-4.0 AND Apache-2.0
-->

# Hugging Face Hub handoff

Training and reporting write to the local output folder. Keep the final or
merged checkpoint, model card draft, and aggregate evaluation results available
for the owner to review. Example images, full configurations, environment files,
credentials, and source datasets stay outside any publication candidate.

If the owner requests external publication, show the exact proposed file list,
destination, and visibility. The owner can review model and dataset licenses,
inspect the contents, and upload the selected files with their own Hub session.
This skill does not run a Hub upload or request a write token.
