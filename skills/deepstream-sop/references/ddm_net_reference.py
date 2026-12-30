# Modification notice: This unofficial security-remediation derivative differs from the NVIDIA upstream file.
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import argparse
import hashlib
import logging
import re
from pathlib import Path

import torch
from safetensors.torch import load as load_safetensors

logger = logging.getLogger(__name__)


def read_verified_artifact(filename: str, expected_sha256: str, suffix: str) -> bytes:
    """Return the exact approved bytes that will be passed to the model loader."""
    path = Path(filename)
    if not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256):
        raise ValueError(f"A trusted SHA-256 digest is required for {suffix} artifacts")
    if not path.is_absolute() or path.suffix != suffix or not path.is_file():
        raise ValueError(f"Provide an absolute path to a regular {suffix} artifact")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256.lower():
        raise ValueError(f"Digest mismatch for {suffix} artifact")
    return data


def load_ddm_cpu_model(checkpoint: str, checkpoint_sha256: str, frames_per_side: int) -> torch.nn.Module:
    """Load a frozen inference model from a tensor-only checkpoint in the reviewed image."""
    from nvds_sop_ddm.resnetGEBD import resnetGEBD

    checkpoint_bytes = read_verified_artifact(checkpoint, checkpoint_sha256, ".safetensors")
    weights = {}
    for key, tensor in load_safetensors(checkpoint_bytes).items():
        normalized = key.removeprefix("model.").removeprefix("module.")
        if normalized in weights:
            raise ValueError(f"Duplicate checkpoint key after normalization: {normalized}")
        weights[normalized] = tensor

    model = resnetGEBD(
        backbone="resnet50",
        pretrained=False,
        num_classes=2,
        frames_per_side=frames_per_side,
    )
    model.load_state_dict(weights, strict=True)
    model.train(mode=False)
    model.requires_grad_(False)
    return model


def load_ddm_net_model(
    checkpoint: str, frames_per_side: int = 5, gpu_id: int = 0, *, checkpoint_sha256: str
) -> torch.nn.Module:
    model = load_ddm_cpu_model(checkpoint, checkpoint_sha256, frames_per_side)
    return model.to(f"cuda:{gpu_id}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--frames_per_side", type=int, default=5)
    parser.add_argument("--gpu_id", type=int, default=0)
    args = parser.parse_args()
    load_ddm_net_model(
        args.checkpoint,
        args.frames_per_side,
        args.gpu_id,
        checkpoint_sha256=args.checkpoint_sha256,
    )
    logger.info("DDM-Net model loaded")
