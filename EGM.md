# RemBG Plugin

## Overview

The **RemBG** plugin removes image backgrounds with the `rembg` ONNX models and
exposes the result as a cutout. It offers a single-image mode (upload, path or
base64) and a batch mode (staged uploads processed in a background thread with
pause / cancel), plus an output browser and a small queue view of the input
directory.

The plugin is split across two Python modules:

- `plugin.py` — the plugin entry point; registers the blueprint.
- `rembg_backend.py` — the whole backend: model sessions, the input / output /
  cache directories, the matte refinements, the batch worker and the routes.

## Interface

### GPU execution

- `requirements.txt` installs `rembg[gpu]` plus ONNX Runtime's CUDA/cuDNN
  runtime packages; `_preload_onnx_runtime_libraries` loads those libraries
  before session creation. RemBG selects CUDA when available and can fall back
  to CPU if provider initialization fails.
- Docker hosts need a working NVIDIA driver and NVIDIA Container Toolkit. The
  optional core `docker-compose.gpu.yml` overlay requests GPU devices without
  changing the default or development compose stack.
- `rembg_status` reports ONNX Runtime's available providers separately from
  the providers active in each loaded model session, so a listed CUDA provider
  is not mistaken for GPU inference.

### `plugin.py`

- `init_plugin(app, db, plugin_info=None)` — imports `rembg_backend` and
  registers `rembg_bp` at most once; returns `True`.

### `rembg_backend.py` — blueprint `rembg_bp` (url_prefix `/rembg/api`)

- `rembg_status` — `GET /status` → `engine` / `device` / `cuda` (true only
  when a loaded model session is actively using CUDA) / `cuda_available` /
  `execution_providers` / per-model `active_model_providers` /
  `active_models` / `rembg_available` / `input_dir` / `output_dir` /
  `model_cache_dir` / `model_cache_warning` / `model_errors`.
- `list_models` — `GET /models` → `{'models':[{id,name,desc,default,source}…]}`
  of 15 hard-coded models.
- `process_image` — `POST /process`. Accepts a multipart `file`, a JSON
  `image` (base64) or a JSON `path`; the options are `model`,
  `target_mode` (`transparent|color|composite|mask`), `bgcolor`, `format`
  (`png|webp|mask`), `save`, `threshold`, `erosion`, `feather` and `despill`.
  It returns `ok`, `width`, `height`, `inference_ms`, `model`, `image`, `mask`,
  `original`, `saved_path`, `saved_filename` and `save_error`.
- `list_queue` — `GET /queue` → `{'items':[{name,path,size,mtime}], 'total', 'dir'}`
  capped at 50 items.
- `stage_batch_file` — `POST /batch/stage`. Accepts a multipart `file` or a JSON
  `{name, image}`; returns `{'ok':True, 'path', 'name'}`.
- `start_batch` — `POST /batch`. Accepts a multipart `files` + `options` JSON or
  a JSON `{items, model, target_mode, bgcolor, format, threshold, erosion, feather, despill}`;
  returns `{'ok':True, 'total'}`.
- `staged_batch_file` — `GET /batch/staged/<path:name>`.
- `batch_status` — `GET /batch/status` → the batch state dict plus the derived
  `active`, `current`, `detail` and `message`.
- `pause_batch` — `POST /batch/pause` → `{'ok':True, 'state', 'paused'}`.
- `cancel_batch` — `POST /batch/cancel` → `{'ok':True}`.
- `list_outputs` — `GET /outputs` → `{'outputs':[{name,size,mtime,url}], 'total'}`
  capped at 50 and reverse-sorted.
- `stream_file` — `GET /file/<path:filename>`.
- `api_exception` — the `errorhandler(Exception)` returning
  `{'ok':False,'error'}` with the HTTP code or 500.
- Public helpers — `get_input_dir`, `get_output_dir`, `get_model_cache_dir`,
  `get_model_session`, `pil_to_base64`, `base64_to_pil`, `hex_to_rgb`,
  `apply_matte_refinements`, `get_staging_dir`.
- Constant — `IMAGE_EXTENSIONS` (`.jpg .jpeg .png .webp .bmp .tiff .tif .jfif`).

### Subdirectories

- `pages/` — the static plugin pages (`studio.html`, `settings.html`).

## Invariants

- `rembg_backend.py:_rembg_auth_guard` — every request on `rembg_bp` is
  rejected with 401 `{'error':'unauthorized'}` when the core auth module reports
  no current user; a missing core module means standalone (allowed) and an
  auth-module exception means unauthorized.
- `rembg_backend.py:process_image` — the `/process` `path` input is
  realpath-resolved and must satisfy
  `os.path.commonpath((input_root, full_path)) == input_root`, else 400.
- `rembg_backend.py:start_batch` — the batch items must resolve under the
  staging directory (dict items) or the input directory (string items) via
  `os.path.commonpath`; otherwise the item is counted as an error and skipped.
- `rembg_backend.py:staged_batch_file` — `/batch/staged/<name>` reduces the name
  to `os.path.basename` and requires `commonpath(root, target) == root` and
  `isfile`, else 404.
- `rembg_backend.py:stream_file` — `/file/<filename>` strips the leading slashes /
  backslashes and requires the containment in `output_root` or `input_root`, else 404.
- `rembg_backend.py:stage_batch_file` / `start_batch` — the staged / batch upload
  filenames go through `secure_filename` and their extension must be in
  `IMAGE_EXTENSIONS`; the unsupported extensions are rejected (400) or skipped.
- `rembg_backend.py:start_batch` — only one batch may run: a second `POST /batch`
  returns 409 "A batch job is already running" under `_batch_lock`.
- `rembg_backend.py:start_batch` / `pause_batch` / `cancel_batch` — the batch
  state machine: the start sets `running` / state `"running"`; the pause sets
  `"paused"` and the worker loops on `_batch_pause` every 0.2 s; the cancel sets
  `_batch_cancel` and clears the pause; the `finally` sets `running = False` and
  the terminal state `"cancelled"` or `"error"` when all the images failed,
  otherwise it leaves a success / warning message.
- `rembg_backend.py:pause_batch` — a no-op success reporting `paused: False`
  when no batch is running.
- `rembg_backend.py:start_batch` — the multipart `options` must parse as JSON
  and be a dict; `items` must be a list; `threshold` / `erosion` / `feather`
  must be numeric, else 400.
- `rembg_backend.py:get_staging_dir` — the staging directory falls back from
  `<output>/.staging` to `<tempdir>/rembg-staging` when the mkdir fails.
- `rembg_backend.py:_clear_staging_dir` / `start_batch` — the staging is cleared
  before a staged-path batch (keeping only the submitted paths) and after the job
  finishes; the job's own `mkdtemp` directory and the staged paths are removed
  in the `finally`.
- `rembg_backend.py:get_model_session` — the model sessions are cached in
  `_sessions` under `_session_lock` and the model names are normalized through
  the alias map; an existing cached session is returned without reloading.
- `rembg_backend.py:get_model_session` — a model init failure records the error
  in `_session_errors` and returns `(None, target_name)` rather than substituting
  another model.
- `rembg_backend.py:get_model_session` / `_fallback_cache_dir` /
  `_is_out_of_space` — on ENOSPC ("no space left" / `errno 28`) the model init
  retries once with `_fallback_cache_dir`, which probes the writability and
  requires >64 MiB free, setting `_model_cache_warning`.
- `rembg_backend.py:get_model_cache_dir` — it writes the resolved cache into
  `U2NET_HOME` and falls back to `~/.u2net` if the configured directory cannot be created.
- `rembg_backend.py:get_input_dir` / `get_output_dir` — the input, output and
  cache directories are always created (`makedirs exist_ok`) and returned absolute.
- `rembg_backend.py:process_image` — a failed cutout save (`OSError`) does not
  fail `/process`: the final image is still returned with `saved_path` `None` and
  `save_error` set.
- `rembg_backend.py:process_image` — a model session failure during `/process`
  raises "Could not initialize model …" and returns 500 with the session error detail.
- `rembg_backend.py:process_image` — the `target_mode` / `output_format` `mask`
  produces a grayscale-RGB alpha mask; `color` / `composite` composites over
  `hex_to_rgb(bgcolor)`; otherwise it is a transparent RGBA.
- `rembg_backend.py:apply_matte_refinements` — the thresholding zeroes the alpha
  below `threshold*255`, `erosion > 0` uses a `MinFilter`, `erosion < 0` uses a
  `MaxFilter`, `feather > 0` uses a `GaussianBlur` and `despill` suppresses the green spill.
- `rembg_backend.py:start_batch` — the batch runs in a daemon thread with the
  Flask app object captured before the request ends (`current_app._get_current_object`).
- `rembg_backend.py:start_batch` / `process_image` — the batch output extension
  is `png` except `webp` when `format=='webp'` and `target_mode!='transparent'`;
  `/process` uses `png` for `png` / `mask` / `transparent` and `webp` otherwise.

## Side Effects

- `rembg_backend.py:get_input_dir` — creates the input directory `REMBG_INPUT`
  or `GALLERY_ROOT` or `<workspace>/downloads`.
- `rembg_backend.py:get_output_dir` — creates the output directory `REMBG_OUTPUT`
  or `<workspace>/rembg_output`.
- `rembg_backend.py:get_model_cache_dir` — creates / uses the model cache
  `U2NET_HOME` or `HFH` or `/data/huggingface`, mutating `os.environ['U2NET_HOME']`.
- `rembg_backend.py:_fallback_cache_dir` — writes and deletes a `.write-probe`
  file when probing the fallback cache directories.
- `rembg_backend.py:get_model_session` — loads / downloads the ONNX model weights
  into the model cache via `rembg.new_session` and caches the session object in `_sessions`.
- `rembg_backend.py:process_image` / `start_batch` — runs the neural inference
  via `rembg.remove` in `/process` and in the batch worker.
- `rembg_backend.py:process_image` / `start_batch` — writes the cutout PNG / WEBP
  files to the output directory as `<stem>_cutout_<epoch_ms>.<ext>`.
- `rembg_backend.py:get_staging_dir` / `stage_batch_file` — writes the
  `.staging` directory under the output directory (or `tempdir/rembg-staging`)
  and the staged upload files named `<uuid>_<safe_name>`.
- `rembg_backend.py:_clear_staging_dir` / `start_batch` — deletes the staging
  leftovers and removes the job's staged paths and the `mkdtemp` batch directory.
- `rembg_backend.py:start_batch` — creates a `tempfile.mkdtemp(prefix='rembg-batch-')`
  directory for the multipart batch uploads.
- `rembg_backend.py:list_queue` / `list_outputs` — reads the input directory
  listing and the file stats in `/queue`, and reads the output directory listing in `/outputs`.
- `rembg_backend.py:process_image` / `start_batch` — reads the model files from
  disk with `Image.open` in `/process` and in the batch.
- `rembg_backend.py:_batch_status` — mutates the in-memory batch state
  `_batch_status`, `_batch_cancel`, `_batch_pause` and `_session_errors` under the locks.
- `rembg_backend.py:start_batch` — spawns a daemon `Thread` per batch job.
- `rembg_backend.py:api_exception` / `process_image` / `stage_batch_file` /
  `start_batch` — logging: `current_app.logger.exception` on the unhandled API
  errors, a warning on a failed cutout save, a warning on a staging write
  failure and an exception on a staging-dir removal failure.
- `rembg_backend.py:rembg_status` — imports `torch` / `rembg` lazily to report
  the device and the availability.

## Verification

- Run: `<test-command>`
