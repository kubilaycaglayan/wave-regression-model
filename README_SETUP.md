# Setup and configuration

This guide covers installation and persistent configuration. For the project
overview, see [README.md](README.md); for day-to-day commands, see the
[pipeline run guide](README_RUN.md).

Run setup commands from the repository root. Examples use repository-relative
paths or `$HOME`, never a particular user's home directory. Keep environments
on persistent storage, not in a temporary directory.

## Main project environment

Install Python 3.14, then create the environment used for pipeline commands:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-cpu.txt
```

The CPU requirements are an alternative to GPU-specific PyTorch packages.
For GPU training, install PyTorch and torchvision matching your GPU and ROCm
or CUDA installation, together with `requirements-common.txt`. Do not install
CPU and GPU PyTorch variants into the same environment. Machine-specific ROCm
requirements are local configuration and are not tracked by this repository.

The default fast-v2.2 preprocessing and prediction backend additionally needs
the separate MIGraphX environment below; CPU PyTorch packages alone do not
provide that backend.

## Persistent MIGraphX runtime

The main process launches this isolated Python 3.12 interpreter as a local
service. Keep it separate from the main project environment.

### Prerequisites

- Python 3.12 with virtual-environment support.
- A supported AMD GPU with working ROCm and permission to access its GPU devices.
- ROCm libraries available under `/opt/rocm/lib` for the existing service launcher.
- The bundled SegFormer ONNX file in `models/fast-v2.1/` and matched regressor
  and manifest in `models/fast-v2.2/`.

The following versions reproduce the restored ROCm 10.1 runtime. They are not
universal GPU requirements: for a different ROCm release, consult AMD's
[ONNX Runtime installation guide](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/inference/onnxruntime.html)
and [MIGraphX installation guide](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/inference/migraphx.html)
and select matching packages. MIGraphX must be installed through its Python
wheel repository to satisfy the execution-provider dependency.

### Create and install

```bash
python3.12 -m venv "$HOME/.venvs/wave-migraphx-312"
"$HOME/.venvs/wave-migraphx-312/bin/python" -m pip install --upgrade pip
"$HOME/.venvs/wave-migraphx-312/bin/python" -m pip install --no-cache-dir \
  --extra-index-url https://stable.repo.amd.com/rocm/migraphx/whl-next/ \
  --extra-index-url https://stable.repo.amd.com/rocm/onnxruntime/whl-next/ \
  'migraphx==2.18.0+rocm10.1.0' \
  'migraphx-libs==2.18.0+rocm10.1.0' \
  'onnxruntime-ep-migraphx==1.0.0+rocm10.1.0' \
  'onnxruntime==1.29.0' \
  'opencv-python-headless==5.1.0.95' 'numpy==2.5.5' \
  'pillow==13.0.0' 'pillow-heif==1.8.1' 'numba==0.68.1'
```

The restored environment occupied approximately **965 MiB (1.01 GB)** on disk.
This excludes the main environment, existing ROCm installation, model files,
and any installer caches or temporary download space. Measure your installation:

```bash
du -sh "$HOME/.venvs/wave-migraphx-312"
```

### Configure the interpreter

Create or edit the repository-root `.env`, preserving unrelated settings, and
add this line:

```dotenv
PREDICT_MIGRAPHX_PYTHON=~/.venvs/wave-migraphx-312/bin/python
```

The client expands `~`. Its `.env` reader does not perform shell-variable
expansion, so do not put a literal `$HOME` in that file. A shell override is
also supported and takes precedence over `.env`:

```bash
export PREDICT_MIGRAPHX_PYTHON="$HOME/.venvs/wave-migraphx-312/bin/python"
```

Both Step 1 preprocessing and Step 7 prediction use this setting. Configure it
explicitly rather than relying on the legacy runtime default. `.env` is ignored
by Git; keep machine-specific settings and private paths there.

### Check imports without running the pipeline

```bash
LD_LIBRARY_PATH="$HOME/.venvs/wave-migraphx-312/lib/python3.12/site-packages/migraphx_libs:/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "$HOME/.venvs/wave-migraphx-312/bin/python" - <<'PY'
import importlib
import sys

print(f"Python: {sys.version.split()[0]}")
for module_name in (
    "onnxruntime", "onnxruntime_ep_migraphx", "migraphx", "cv2",
    "numpy", "PIL", "pillow_heif", "numba",
):
    importlib.import_module(module_name)
    print(f"{module_name}: OK")
PY
```

This checks imports only; it does not launch the service, load models, process
photos, or prove GPU inference works. During normal operation the client sets
the service's library search path automatically.

### Troubleshooting

- **Runtime not found:** check that the configured interpreter exists. Restore
  the environment at its persistent location if it was deleted; do not point
  the setting at the main interpreter unless it has the required runtime.
- **Missing module:** install it into the Python 3.12 runtime, not just `.venv`.
- **Shared-library or GPU errors:** check matching ROCm/MIGraphX versions,
  library availability, and device permissions. Passing imports alone does
  not verify GPU access.
- **Existing standardized input skipped:** normal incremental behavior, not an
  error. Preserve completed outputs and rerun after repairing the runtime.

## Model selection

The default fast-v2.2 service uses
`models/fast-v2.2/wave-regression-efficientnet-b0-fast-v2.2.onnx` and reuses
`models/fast-v2.1/segformer-b0-step1-448-fp32.onnx` with FP16 enabled.
An unavailable runtime causes an error, not a silent backend fallback.

Training creates PyTorch checkpoints; changing `PREDICT_CHECKPOINT_PATH` alone
does not replace the fast-v2.2 ONNX regressor. To deploy a later compatible
checkpoint, export it using its actual run directory and filename:

```bash
python experiments/from-one-to-zero/fp16-retrained-regressor/export_regressor.py \
  step-5-checkpoints/<run-directory>/<best-checkpoint>.ckpt \
  step-5-checkpoints/<run-directory>/regressor-fast-v2.2.onnx
```

Set the following keys in `.env` as needed, using repository-relative paths:

| Setting | Purpose |
| --- | --- |
| `PREDICT_REGRESSOR_ONNX_PATH` | Select the exported ONNX regressor for fast-v2.2 preprocessing and prediction. Remove the override to restore the bundled model. |
| `PREDICT_CHECKPOINT_PATH` | Select a PyTorch checkpoint for the optional `torch-v19` prediction backend. |
| `EVALUATION_CHECKPOINT_PATH` | Pin test evaluation to a particular checkpoint instead of the newest training manifest's best checkpoint. |

Only use checkpoints matching the selected preprocessing profile. Reuse the
exact paths printed by training rather than guessing versioned filenames.
