# RemBG for SDCodex

Remove or replace image backgrounds with a visual studio and batch processor powered by `rembg`, BiRefNet models, and ONNX Runtime.

## Features

- Preview transparent cutouts, solid-color backgrounds, replacement images, and masks.
- Tune thresholds, erosion, feathering, and despill controls.
- Compare original and result with the studio's split wipe and zoom controls.
- Process batches with visible progress and pause/cancel controls.
- Select from supported removal models; model weights are cached for reuse.

## Storage and GPU

- `REMBG_OUTPUT` — generated cutouts and masks (`./rembg_output` → `/data/rembg_output`).
- `HFH` — downloaded model weights (`./Huggingface` → `/data/huggingface`).

CPU execution is supported. CUDA acceleration requires an NVIDIA driver and Container Toolkit on the host, GPU access enabled for the SDCodex container, and compatible ONNX Runtime CUDA/cuDNN libraries. The plugin reports CUDA in use after a loaded model session selects the CUDA provider; otherwise it can use CPU. Install or update RemBG from the SDCodex Plugin Hub.
