---
name: tao-setup-nvidia-gpu-host
description: >-
  Check NVIDIA driver, CUDA Toolkit, NVIDIA Container Toolkit and runtime
  prerequisites for TAO Docker and Kubernetes GPU workers. Report missing
  components for a host administrator to provision.
license: Apache-2.0 AND CC-BY-4.0
compatibility: Read-only Linux diagnostics. Docker access is required for the Docker runtime check. Kubernetes capacity is queried only when using the Kubernetes backend and kubectl is available.
metadata:
  author: NVIDIA Corporation
  version: "0.1.2"
allowed-tools: Read Bash
tags:
- setup
- nvidia
- cuda
- docker
- kubernetes
---
<!-- Modification notice: This unofficial security-remediation derivative differs from the NVIDIA upstream file. -->


# NVIDIA GPU Host Setup

Use this diagnostic before TAO workloads that run on a Docker host or
Kubernetes GPU worker. Default minimums are NVIDIA driver `580`, CUDA Toolkit
`13.0`, and NVIDIA Container Toolkit `1.19.0`. The Docker backend also needs
Docker with the NVIDIA runtime. Honor model-specific minimums by passing
`--min-driver-version`, `--min-cuda-version`, or
`--min-container-toolkit-version`.

From the installed skill root, run the check matching the intended backend:

```bash
bash scripts/setup-nvidia-gpu-host.sh --backend docker --check-only
bash scripts/setup-nvidia-gpu-host.sh --backend kubernetes --check-only
```

Run the Kubernetes check on the intended worker host. Its optional cluster
capacity diagnostic reads the current Kubernetes context.

If the diagnostic reports a gap, give the results to the host administrator.
Use the vendor documentation to plan remediation outside this skill:

- [NVIDIA CUDA installation guide for Linux](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/)
- [NVIDIA Container Toolkit installation guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
- [Docker Engine installation guide](https://docs.docker.com/engine/install/)

Rerun the same diagnostic after the administrator completes remediation.
Passing the version/runtime checks establishes prerequisites for separately
approved workload validation with its chosen image.
