<!-- Modification notice: This unofficial security-remediation derivative differs from the NVIDIA upstream file. -->

# § 5 — Triton GEBD Model Repository (default: DDM)

> **Generates**: `nvds_action_detector/triton_model_repo/ddm/` directory
> **Reference files to copy**: `triton_config_template.pbtxt`, `triton_model_reference.py`, `ddm_net_reference.py`
> **Critical Rules**: DDM_TEMPORAL_CONFIGURABLE, DDM_TRT_OPTIONAL_PATH, DDM_TRT_STREAM_ORDERING
> **Pipeline stage**: Stage 1 backend — **Generic Event Boundary Detection (GEBD)** model served via Triton Python backend. The default GEBD model shipped here is **DDM** (MCG-NJU/DDM).

---

## GEBD ↔ DDM relationship

Stage 1 expects any **GEBD-style** network — i.e. a model that ingests a sliding
window of frames and emits a per-frame **boundary score** (probability that the
current frame is a temporal event boundary). The pipeline downstream of Stage 1
only consumes that score sequence and does not depend on a specific architecture.

DDM is the **default** GEBD model packaged with this skill: a temporal sliding-
window model from [MCG-NJU/DDM](https://github.com/MCG-NJU/DDM). All references
to "DDM" in this skill describe the default; substitute another GEBD model by:

1. Replacing `triton_model_repo/ddm/1/model.py` and `ddm_net.py` with the new
   model's Triton Python backend wrapper. (DDM's own Python backend also ships an
   optional in-process **TensorRT** path — see "Optional TensorRT path
   (DDM_TRT_OPTIMIZATION)" below — which is distinct from swapping `config.pbtxt`
   `backend:` to a native `onnxruntime` / `tensorrt` backend.)
2. Keeping the input/output **tensor contract**: input window shape
   `[batch, T, C, H, W]` (T = sliding-window length) and output tensor shape
   `[batch, T]` of per-frame boundary scores in `[0, 1]`.
3. Updating `DDM_MODEL_PATH` to the new checkpoint and (if window length
   differs) the `SLIDING_WINDOWS_SIZE` / `FRAMES_PER_SIDE` constants used by
   `ds_3d_action_pipeline.py` and `SOPVideoProcessor`.
4. Leaving `nvdspreprocess` template (§ 4) and the
   `InferenceOutputTensorParser` (§ 3) unchanged — they're model-agnostic as
   long as the tensor contract above holds.

The remainder of this section documents the DDM-specific defaults; treat them
as the reference implementation of the GEBD slot.

---

## Directory Structure

```
nvds_action_detector/triton_model_repo/
└── ddm/
    ├── config_template.pbtxt   # Template (vars replaced at startup by § 4 rendering)
    ├── config.pbtxt            # Generated at runtime (DO NOT hand-edit)
    └── 1/
        └── model.py            # Triton Python backend entry point

nvds_action_detector/ddm_net.py # digest-verified tensor and engine loader
```

---

## config_template.pbtxt

**CRITICAL**: (1) Do NOT add `EXECUTION_ENV_PATH` — Triton Python backend fails at
startup if the path doesn't exist; use `FORCE_CPU_ONLY_INPUT_TENSORS: "no"` instead.
(2) Input `dims` second element must be `-1` (variable sequence length), not `18` —
`model.py` handles sliding-window batching internally.

```
name: "ddm"
backend: "python"
max_batch_size: 4

dynamic_batching {
    max_queue_delay_microseconds: 1000
}

input [{
  name: "input_0"
  data_type: TYPE_FP32
  # dims: [C=3, T=-1 (variable), H, W]
  # T is variable because model.py splits the 18-frame window into
  # overlapping 11-frame sub-windows internally
  dims: [3, -1, ${DS_ACTION_IN_RESOLUTION}, ${DS_ACTION_IN_RESOLUTION}]
}]
output [{
  name: "output_0"
  data_type: TYPE_FP32
  dims: [-1]    # One boundary score per sub-window
}]
instance_group [{ count: 1 kind: KIND_GPU gpus: 0 }]
parameters {
  key: "FORCE_CPU_ONLY_INPUT_TENSORS"
  value { string_value: "no" }
}
```

---

## model.py (Triton Python Backend)

Import the packaged loader from nvds_action_detector.ddm_net. The reviewed image includes the pinned DDM model code under nvds_sop_ddm. The runtime never adds a model directory, request-supplied path, or working directory to its module search path.

The execute method must handle **sliding-window batching**: the input tensor has
variable sequence length `[B, C, T, H, W]` where `T` can be 18 (=LONG_WINDOW_SIZE).
It must be permuted to `[B, T, C, H, W]`, split into overlapping windows of size
`SINGLE_BATCH_SEQUENCE_FRAME_NUMBER` (11), run through the DDM net, and the output
scores processed with `F.softmax(..., dim=1)[:, 1]`.

```python
import triton_python_backend_utils as pb_utils
import torch, torch.nn.functional as F, os, json, time, logging
from torch.utils.dlpack import from_dlpack, to_dlpack

from nvds_action_detector.ddm_net import load_ddm_net_model

# --- DDM model constants ---
DDM_MODEL_PATH = os.getenv("DDM_MODEL_PATH", "/models/gbed_models/ddm/checkpoint.safetensors")
DDM_MODEL_SHA256 = os.getenv("DDM_MODEL_SHA256", "")
FRAMES_PER_SIDE = int(os.getenv("FRAMES_PER_SIDE", "5"))
SEQUENCE_BATCH = int(os.getenv("SEQUENCE_BATCH", "8"))
# FRAMES_PER_SIDE is checkpoint-bound — lower it (e.g. 1, 2, 3) for a smaller-context DDM
# checkpoint. SEQUENCE_BATCH is runtime grouping/stride. Constraint: SEQUENCE_BATCH > 1, so
# LONG_WINDOW_SIZE > SINGLE_BATCH_SEQUENCE_FRAME_NUMBER (model.py asserts this). Comments show defaults.
SINGLE_BATCH_SEQUENCE_FRAME_NUMBER = 2 * FRAMES_PER_SIDE + 1  # 11 per sub-window (defaults 5,8)
LONG_WINDOW_SIZE = 2 * FRAMES_PER_SIDE + SEQUENCE_BATCH       # 18 total window (defaults 5,8)

class TritonPythonModel:
    def initialize(self, args):
        """Load DDM model on the assigned GPU device."""
        self._device_id = int(json.loads(args["model_instance_device_id"]))
        self._cuda_device = f"cuda:{self._device_id}"
        self._ddm_net = load_ddm_net_model(
            checkpoint=DDM_MODEL_PATH, frames_per_side=FRAMES_PER_SIDE,
            gpu_id=self._device_id, checkpoint_sha256=DDM_MODEL_SHA256
        )
        # Dummy tensor for batch-size-1 workaround (DDM requires batch >= 2)
        self.dummy_tensor = torch.randint(
            0, 256, (1, SINGLE_BATCH_SEQUENCE_FRAME_NUMBER, 3, 224, 224),
            dtype=torch.float32, device=self._cuda_device
        )

    def execute(self, requests):
        """Run DDM inference with sliding-window batching.

        Input: [B, C, T, H, W] tensor from nvdspreprocess (T=18)
        Processing:
          1. Permute to [B, T, C, H, W]
          2. Split into overlapping sub-windows of size 11 (stride=1)
             → 18 - 11 + 1 = 8 sub-windows per request
          3. Concatenate all sub-windows across requests into one batch
          4. Run DDM net → softmax → extract boundary probability (class 1)
          5. Return per-request score vectors
        """
        torch.set_default_device(self._cuda_device)
        batched_inputs, batch_nums = [], []
        for request in requests:
            input_0 = pb_utils.get_input_tensor_by_name(request, "input_0")
            tensors = from_dlpack(input_0.to_dlpack())
            tensors = torch.permute(tensors, (0, 2, 1, 3, 4))  # [B,C,T,H,W] → [B,T,C,H,W]
            seq_batch_size = tensors.shape[1] - SINGLE_BATCH_SEQUENCE_FRAME_NUMBER + 1
            for i in range(seq_batch_size):
                batched_inputs.append(tensors[:, i : i + SINGLE_BATCH_SEQUENCE_FRAME_NUMBER])
            batch_nums.append(seq_batch_size)

        # DDM requires batch_size >= 2; pad with dummy if only 1 sub-window
        if len(batched_inputs) == 1:
            batched_inputs.append(self.dummy_tensor)
            batch_nums.append(1)

        batched_inputs = torch.cat(batched_inputs, dim=0).contiguous()
        with torch.no_grad():
            batched_outputs, _, _ = self._ddm_net(batched_inputs)
            if isinstance(batched_outputs, (tuple, list)):
                batched_outputs = batched_outputs[-1]
            # Softmax → class 1 probability = boundary score
            window_scores = F.softmax(batched_outputs, dim=1)[:, 1].unsqueeze(1)

        outputs = list(torch.split(window_scores, batch_nums))
        responses = []
        for i, request in enumerate(requests):
            output = outputs[i].reshape(-1, batch_nums[i])
            out_tensor = pb_utils.Tensor("output_0", output.cpu().numpy())
            responses.append(pb_utils.InferenceResponse(output_tensors=[out_tensor]))
        return responses

    def finalize(self):
        del self._ddm_net
```

> The inline snippet above is the **PyTorch-only** teaching version. The file actually copied
> from `references/triton_model_reference.py` additionally contains the optional TensorRT path
> documented next; the two runtimes are mutually exclusive (exactly one is loaded per process).

---

## Optional TensorRT path

The owner exports an engine offline from the approved safetensors checkpoint using the reviewed build image. Record the exporter version, GPU architecture, shape, batch size, expected artifact SHA-256, and source checkpoint identity. Mount the reviewed artifacts read-only during deployment.

Set DDM_TRT_OPTIMIZATION to true only when DDM_TRT_ENGINE_PATH and DDM_TRT_ENGINE_SHA256 refer to the approved engine. Startup verifies the exact bytes before deserialization and checks shape and batch compatibility. Missing or invalid artifacts stop initialization. There is no startup exporter or runtime engine download.

## DDM model loader

Keep the approved model code baked into the reviewed image. PyTorch mode accepts only a safetensors state dictionary and requires DDM_MODEL_SHA256. The reference loader checks the exact bytes before parsing and loads an exact matching state dictionary. Legacy pickle checkpoints must be replaced with trusted tensor-only artifacts before deployment. See the packaged ddm_net_reference.py and the offline export_ddm_to_tensorrt_reference.py.
