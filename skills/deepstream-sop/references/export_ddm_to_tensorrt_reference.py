#!/usr/bin/env python3
# Modification notice: This unofficial security-remediation derivative differs from the NVIDIA upstream file.
######################################################################################################
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
######################################################################################################

"""Offline export from an owner-approved DDM-Net safetensors artifact."""

import argparse
import hashlib
import logging
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from nvds_action_detector.ddm_net import load_ddm_cpu_model, read_verified_artifact

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
_LOGGER = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# DDMWrapper
# ---------------------------------------------------------------------------


class DDMWrapper(torch.nn.Module):
    """
    Wraps DDM model to return only the final layer's logits.

    Original model returns (results, rgbs, ddms) where each is a list of 6
    tensors. This wrapper returns only results[-1] with shape (B, num_classes).
    Softmax is NOT applied here — it is applied after TRT inference so we keep
    logits and avoid precision issues in the export.
    """

    def __init__(self, ddm_model: torch.nn.Module):
        super().__init__()
        self.model = ddm_model
        self.train(mode=False)
        self.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # DDM returns (results, rgbs, ddms) lists (one tensor per stage); export only the
        # final-stage logits (B, num_classes). Softmax is applied AFTER TRT inference, not here.
        results, _rgbs, _ddms = self.model(x)
        return results[-1]


# ---------------------------------------------------------------------------
# ONNX export
# ---------------------------------------------------------------------------


def export_to_onnx(
    model: torch.nn.Module,
    onnx_path: str,
    batch_size: int,
    num_frames: int,
    resolution: int,
) -> None:
    """
    Export wrapped DDM model to ONNX with fixed (static) shapes.

    Args:
        model:       DDMWrapper in eval mode (on CPU).
        onnx_path:   Output .onnx file path.
        batch_size:  Fixed batch size (default 8 = SEQUENCE_BATCH).
        num_frames:  Fixed number of frames per window (default 11).
        resolution:  Spatial resolution (H = W).
    """
    dummy_input = torch.randn(batch_size, num_frames, 3, resolution, resolution)

    _LOGGER.info(f"ONNX export — input shape: {list(dummy_input.shape)}")
    _LOGGER.info(f"ONNX path: {onnx_path}")

    # Static batch size export — dynamic batch causes TRT build failures
    # for this model due to pairwise L2 distance ops inside DDM.
    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy_input,
            onnx_path,
            export_params=True,
            opset_version=18,
            do_constant_folding=True,
            input_names=["video_frames"],  # (B, T, C, H, W)
            output_names=["logits"],       # (B, 2)
            verbose=False,
        )

    _LOGGER.info("ONNX export done.")

    # Validate
    try:
        import onnx

        onnx_model = onnx.load(onnx_path)
        onnx.checker.check_model(onnx_model)
        inp = onnx_model.graph.input[0]
        batch_dim = inp.type.tensor_type.shape.dim[0]
        if batch_dim.HasField("dim_param"):
            _LOGGER.info(f"ONNX batch dim: DYNAMIC ({batch_dim.dim_param})")
        elif batch_dim.HasField("dim_value"):
            _LOGGER.info(f"ONNX batch dim: STATIC ({batch_dim.dim_value})")
        _LOGGER.info("ONNX model validation passed.")
    except ImportError:
        _LOGGER.warning("onnx package not available — skipping ONNX validation.")
    except Exception as exc:
        _LOGGER.warning(f"ONNX validation warning: {exc}")


# ---------------------------------------------------------------------------
# TensorRT engine build
# ---------------------------------------------------------------------------


def build_trt_engine(
    onnx_path: str,
    engine_path: str,
    batch_size: int,
    precision: str = "fp16",
    workspace_gb: int = 4,
    verbose: bool = False,
) -> str | None:
    """
    Build a TensorRT engine from an ONNX model with static shapes.

    Because dynamic batch causes failures for this model, no optimization
    profile is set — TRT reads the fixed shapes directly from ONNX.

    Args:
        onnx_path:    Path to .onnx file.
        engine_path:  Output .engine file path.
        batch_size:   Fixed batch size the engine should be built for. Used
                      only to construct an optimization profile in the
                      defensive fallback branch (dynamic-batch ONNX input).
        precision:    "fp32", "fp16", or "bf16". Default "fp16" (verified config).
        workspace_gb: GPU memory TRT may use for optimization (GB).
        verbose:      Enable verbose TRT logging.

    Returns:
        SHA-256 of the built engine, or None on failure.
    """
    try:
        import tensorrt as trt
    except ImportError:
        raise ImportError("TensorRT is not installed. Run inside the appropriate Docker image.")

    if precision not in ("fp32", "fp16", "bf16"):
        raise ValueError(f"precision must be one of fp32/fp16/bf16, got {precision!r}")

    trt_log_level = trt.Logger.VERBOSE if verbose else trt.Logger.INFO
    TRT_LOGGER = trt.Logger(trt_log_level)

    _LOGGER.info("=" * 60)
    _LOGGER.info("Building TensorRT engine")
    _LOGGER.info(f"  ONNX:      {onnx_path}")
    _LOGGER.info(f"  Engine:    {engine_path}")
    _LOGGER.info(f"  Precision: {precision.upper()}")
    _LOGGER.info(f"  Workspace: {workspace_gb} GB")
    _LOGGER.info("=" * 60)

    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, TRT_LOGGER)

    _LOGGER.info("Parsing ONNX model...")
    # Pass the path so the parser can resolve sidecar weight files (.onnx.data
    # generated by torch's external-data ONNX format for large models).
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read(), path=onnx_path):
            _LOGGER.error("ONNX parse failed:")
            for i in range(parser.num_errors):
                _LOGGER.error(f"  {parser.get_error(i)}")
            return None

    _LOGGER.info(f"ONNX parsed: {network.num_inputs} input(s), {network.num_outputs} output(s)")
    for i in range(network.num_inputs):
        t = network.get_input(i)
        _LOGGER.info(f"  Input  {i}: name={t.name!r} shape={list(t.shape)} dtype={t.dtype}")
    for i in range(network.num_outputs):
        t = network.get_output(i)
        _LOGGER.info(f"  Output {i}: name={t.name!r} shape={list(t.shape)} dtype={t.dtype}")

    config = builder.create_builder_config()
    # Workspace is scratch GPU memory for selecting kernels.
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb * (1 << 30))

    if precision == "fp16":
        if builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
            _LOGGER.info("FP16 precision enabled.")
        else:
            _LOGGER.warning("FP16 requested but not supported on this GPU — falling back to FP32.")
    elif precision == "bf16":
        # platform_has_fast_bf16 isn't exposed on every TRT 10.x release; gate
        # defensively via getattr so the check is a no-op on older bindings.
        has_bf16 = getattr(builder, "platform_has_fast_bf16", True)
        bf16_flag = getattr(trt.BuilderFlag, "BF16", None)
        if has_bf16 and bf16_flag is not None:
            config.set_flag(bf16_flag)
            _LOGGER.info("BF16 precision enabled.")
        else:
            _LOGGER.warning("BF16 requested but not available on this TRT/GPU — falling back to FP32.")

    # No optimization profile needed for static shapes.
    # If the ONNX has a dynamic batch dimension (-1), we must set a profile.
    input_shape = list(network.get_input(0).shape)
    if input_shape[0] == -1:
        _LOGGER.info(
            f"Dynamic batch dim detected in ONNX — adding optimization profile "
            f"with min=1, opt={batch_size}, max={batch_size}."
        )
        profile = builder.create_optimization_profile()
        input_name = network.get_input(0).name
        rest = tuple(input_shape[1:])
        profile.set_shape(input_name, (1,) + rest, (batch_size,) + rest, (batch_size,) + rest)
        config.add_optimization_profile(profile)

    _LOGGER.info("Building engine — this can take 5–15 minutes, please wait...")
    try:
        # Build + serialize to a portable byte blob (written to engine_path below;
        # model.py reloads it via deserialize_cuda_engine).
        serialized = builder.build_serialized_network(network, config)
    except Exception as exc:
        _LOGGER.error(f"Engine build raised exception: {exc}", exc_info=True)
        return None

    if serialized is None:
        _LOGGER.error("Engine build returned None — check TRT logs above for errors.")
        return None

    engine_bytes = bytes(serialized)
    with open(engine_path, "xb") as output:
        output.write(engine_bytes)

    size_mb = Path(engine_path).stat().st_size / 1024 / 1024
    _LOGGER.info("=" * 60)
    _LOGGER.info(f"Engine saved: {engine_path} ({size_mb:.1f} MB)")
    _LOGGER.info("=" * 60)
    return hashlib.sha256(engine_bytes).hexdigest()


# ---------------------------------------------------------------------------
# Engine verification
# ---------------------------------------------------------------------------


def verify_engine(
    engine_path: str,
    expected_sha256: str,
    batch_size: int,
    num_frames: int,
    resolution: int,
) -> bool:
    """
    Load the TRT engine and run a forward pass with random input.

    Prints the output shape and a few values so you can confirm the engine
    is healthy before deploying it in Triton.

    Args:
        engine_path: Path to .engine file.
        batch_size:  Must match the engine's fixed batch size.
        num_frames:  Must match the engine's fixed frame count.
        resolution:  Must match the engine's spatial resolution.

    Returns:
        True if verification passed.
    """
    try:
        import tensorrt as trt
    except ImportError:
        _LOGGER.error("TensorRT is required for engine verification.")
        return False

    if not torch.cuda.is_available():
        _LOGGER.error("CUDA is required for engine verification.")
        return False

    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

    _LOGGER.info(f"Verifying engine: {engine_path}")
    device = torch.device("cuda:0")
    torch.cuda.set_device(0)

    engine_bytes = read_verified_artifact(engine_path, expected_sha256, ".engine")
    runtime = trt.Runtime(TRT_LOGGER)
    engine = runtime.deserialize_cuda_engine(engine_bytes)

    if engine is None:
        _LOGGER.error("Failed to deserialize engine.")
        return False

    context = engine.create_execution_context()
    input_name = engine.get_tensor_name(0)
    output_name = engine.get_tensor_name(1)

    # Torch-owned input / output buffers on GPU. We hand TRT raw data_ptr()s.
    input_tensor = torch.rand(batch_size, num_frames, 3, resolution, resolution,
                              dtype=torch.float32, device=device).contiguous()
    output_shape = tuple(context.get_tensor_shape(output_name))
    output_tensor = torch.empty(output_shape, dtype=torch.float32, device=device)

    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        context.set_tensor_address(input_name, input_tensor.data_ptr())
        context.set_tensor_address(output_name, output_tensor.data_ptr())
        ok = context.execute_async_v3(stream_handle=stream.cuda_stream)
        if not ok:
            _LOGGER.error("TensorRT execute_async_v3 returned False")
            return False
    stream.synchronize()

    # Apply softmax to get boundary probability (mirrors the Triton model)
    probs = torch.softmax(output_tensor, dim=1)
    boundary_scores = probs[:, 1].cpu().numpy()

    _LOGGER.info(f"Verification passed!")
    _LOGGER.info(f"  Input:            {tuple(input_tensor.shape)}  (batch, frames, C, H, W)")
    _LOGGER.info(f"  Output (logits):  {tuple(output_tensor.shape)}")
    _LOGGER.info(f"  Boundary scores:  {boundary_scores.round(4)}")

    del context, engine, runtime
    return True


# ---------------------------------------------------------------------------
# DDM source discovery
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export DDM-Net to TensorRT (batch_size=8, static shapes)"
    )

    # Model / checkpoint
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Absolute path to an approved DDM-Net safetensors checkpoint",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        required=True,
        choices=[224, 384, 512],
        help="Input spatial resolution H=W",
    )
    parser.add_argument("--checkpoint-sha256", required=True, help="Approved checkpoint SHA-256")
    parser.add_argument(
        "--frames-per-side",
        type=int,
        default=5,
        help="Frames on EACH side of the center frame. "
             "Total temporal window T = 2 * <value> + 1. "
             "(default: 5 → T = 11)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Fixed batch size baked into the engine (default: 8). "
             "Dynamic batch is not supported for this model; the runtime "
             "backend chunks+pads to whatever the engine was built with.",
    )

    # Output
    parser.add_argument(
        "--output-dir",
        default="./trt_output",
        help="Directory for the requested artifact (default: ./trt_output). "
             "Ignored if --engine-path is set.",
    )
    parser.add_argument(
        "--engine-path",
        default=None,
        help="Full path to write the .engine file. If set, takes precedence "
             "over --output-dir + auto-derived filename.",
    )

    # TRT options
    parser.add_argument(
        "--precision",
        choices=["fp32", "fp16", "bf16"],
        default="fp16",
        help="Engine precision (default: fp16, the verified setting). "
             "Pick bf16 if FP16 numerical drift hurts accuracy.",
    )
    parser.add_argument(
        "--workspace-size",
        type=int,
        default=16,
        help="TensorRT workspace size in GB (default: 16)",
    )
    parser.add_argument("--trt-verbose", action="store_true", help="Enable verbose TensorRT logging")

    # Pipeline control
    parser.add_argument("--skip-trt", action="store_true", help="Only export ONNX, skip TRT build")
    parser.add_argument("--verify", action="store_true", help="Verify engine with a random forward pass after build")

    args = parser.parse_args()

    num_frames = 2 * args.frames_per_side + 1

    if args.engine_path:
        engine_path = Path(args.engine_path)
        engine_path.parent.mkdir(parents=True, exist_ok=True)
        # ONNX shares the engine's directory and stem (just a different suffix).
        onnx_path = engine_path.with_suffix(".onnx")
    else:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = f"ddm_res{args.resolution}_frs{args.frames_per_side}_b{args.batch_size}"
        onnx_path = output_dir / f"{stem}.onnx"
        engine_path = output_dir / f"{stem}_{args.precision}.engine"

    _LOGGER.info("=" * 60)
    _LOGGER.info("DDM-Net TensorRT Export")
    _LOGGER.info(f"  Checkpoint:    {args.checkpoint}")
    _LOGGER.info(f"  Resolution:    {args.resolution}")
    _LOGGER.info(f"  Frames/side:   {args.frames_per_side}  (total: {num_frames})")
    _LOGGER.info(f"  Batch size:    {args.batch_size}  (FIXED — no dynamic batch)")
    _LOGGER.info(f"  Precision:     {args.precision.upper()}")
    _LOGGER.info(f"  ONNX path:     {onnx_path}")
    _LOGGER.info(f"  Engine path:   {engine_path}")
    _LOGGER.info("=" * 60)

    model = load_ddm_cpu_model(args.checkpoint, args.checkpoint_sha256, args.frames_per_side)
    wrapped = DDMWrapper(model)
    if args.skip_trt:
        if onnx_path.exists():
            parser.error("Choose an unused output path for ONNX")
        export_to_onnx(wrapped, str(onnx_path), args.batch_size, num_frames, args.resolution)
        _LOGGER.info("ONNX export complete: %s", onnx_path)
        return

    if engine_path.suffix != ".engine" or engine_path.exists():
        parser.error("Choose an unused .engine output path")

    # Only parse ONNX and sidecars produced by this invocation.
    with TemporaryDirectory(prefix="ddm-build-") as private_build_dir:
        private_onnx = Path(private_build_dir) / "model.onnx"
        private_engine = Path(private_build_dir) / "model.engine"
        export_to_onnx(wrapped, str(private_onnx), args.batch_size, num_frames, args.resolution)
        engine_sha256 = build_trt_engine(
            onnx_path=str(private_onnx),
            engine_path=str(private_engine),
            batch_size=args.batch_size,
            precision=args.precision,
            workspace_gb=args.workspace_size,
            verbose=args.trt_verbose,
        )
        if engine_sha256 is None:
            sys.exit("TensorRT engine build failed")
        if args.verify and not verify_engine(
            str(private_engine), engine_sha256, args.batch_size, num_frames, args.resolution
        ):
            sys.exit("TensorRT engine verification failed")
        verified_bytes = read_verified_artifact(str(private_engine), engine_sha256, ".engine")
        with engine_path.open("xb") as output:
            output.write(verified_bytes)
    _LOGGER.info("Engine built: %s", engine_path)
    _LOGGER.info("Engine SHA-256: %s", engine_sha256)


if __name__ == "__main__":
    main()
