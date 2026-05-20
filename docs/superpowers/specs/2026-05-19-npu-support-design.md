# Ascend NPU Support Design

## Purpose

Add first-class single-card Huawei Ascend NPU support to Ultralytics through `torch_npu`, using the existing CUDA backend behavior as the reference implementation.

This document is the primary artifact for the work. Code changes made during iteration are validation tools for the design. When implementation feedback exposes a flaw, update this design first, then adjust code to match the revised design. The final goal is a document that can guide a fresh agent, with no prior context, to implement NPU support from scratch.

## Source Reference

Use `docs/cuda_backend_code_summary.md` as the CUDA capability checklist. For every CUDA-specific path listed there, decide one of:

- implement the corresponding `torch.npu` path;
- explicitly keep the feature CUDA-only;
- explicitly fall back to CPU or the existing non-CUDA backend;
- explicitly fail with a clear error.

Silent accidental CUDA fallback is not acceptable for user-requested `device=npu`.

## CUDA Checklist Mapping

| CUDA area from `docs/cuda_backend_code_summary.md` | NPU decision |
| --- | --- |
| `select_device()` and device logging | Implement explicit `npu` / `npu:0` parsing through `torch_npu` and `torch.npu`. |
| `device=-1` idle GPU selection through NVML | Keep CUDA-only. Do not auto-select idle NPU in this phase. |
| Trainer device setup | Support single-card NPU; keep DDP setup CUDA-only. |
| AMP and GradScaler | Add NPU-specific AMP validation using `torch.amp.autocast("npu")` and `torch.amp.GradScaler("npu")`; do not reuse CUDA reference checks. |
| Memory, cache, timing, profile | Add `torch.npu` equivalents and avoid CUDA calls when `device.type == "npu"`. |
| AutoBatch | Implement NPU memory inspection and profile-based batch fitting using `torch.npu` memory APIs; fall back only when NPU APIs are unavailable. |
| Predictor and validator | Reuse `select_device()` and `AutoBackend`; ensure unsupported third-party backends do not treat NPU as CUDA. |
| ONNX Runtime CUDA provider | Keep CUDA-only; `device=npu` should not request `onnxruntime-gpu` or `CUDAExecutionProvider`. |
| TensorRT runtime/export/DLA | Keep CUDA/NVIDIA-only; reject `device=npu` with a clear error. |
| Paddle GPU backend | Keep CUDA-only; `device=npu` should not install or enable `paddlepaddle-gpu`. |
| `check_yolo()` / `collect_system_info()` | Add NPU reporting without affecting CPU/CUDA users. |
| Data movement | Move tensors to `self.device`; keep `non_blocking` CUDA-only unless Ascend testing proves otherwise. |

## Scope

First version targets Huawei Ascend NPU through `torch_npu` only.

In scope:

- device selection for `device=npu` and `device=npu:0`;
- automatic device selection when no `device` is passed;
- single-card train, val, and predict flows;
- PyTorch `.pt` and in-memory `nn.Module` execution on NPU;
- AMP and GradScaler behavior on NPU;
- accelerator memory reporting and cache clearing;
- NPU OOM recognition;
- profiling and timing without CUDA calls;
- AutoBatch behavior on NPU;
- export path behavior for `device=npu`;
- environment and system-info reporting;
- real Ascend NPU tests that skip when no NPU is available.

Out of scope for the first version:

- NPU multi-card training;
- NPU DDP/HCCL;
- interpreting `device=0` as NPU;
- ONNX Runtime Ascend/CANN/ACL provider integration;
- TensorRT, DLA, and NVIDIA-only export/runtime paths;
- broad `DeviceBackend` abstraction refactor.

The design should leave room for a later `DeviceBackend` abstraction, but this iteration should use explicit NPU branches beside existing CUDA logic.

## User API

Supported NPU device inputs:

- `device=npu`: select `npu:0`;
- `device=npu:0`: select NPU index 0 explicitly.

Unsupported NPU device inputs:

- `device=npu:0,npu:1`;
- `device=npu,0`;
- any other multi-NPU spelling.

Unsupported multi-NPU inputs must fail clearly and mention that NPU multi-card/DDP is not part of this version.

Existing CUDA semantics remain unchanged:

- `device=0` means CUDA device 0;
- `device=0,1` means CUDA multi-GPU;
- `device=-1` keeps the existing idle CUDA GPU selection behavior.

When `device` is omitted, keep Ultralytics' accelerator auto-selection behavior:

1. CUDA if available;
2. Ascend NPU if `torch_npu` is importable, `torch.npu` exists, and `torch.npu.is_available()` is true;
3. MPS if available;
4. CPU.

This is intentionally different from raw PyTorch, where tensors default to CPU.

Automatic NPU probing is best-effort. If `torch_npu` import or `torch.npu.is_available()` raises `ImportError`, `OSError`, `RuntimeError`, or another native-extension error, omitted `device` selection must ignore NPU and continue to MPS/CPU instead of breaking CPU/CUDA users.

## Implementation Map

### Device Selection

Modify `ultralytics/utils/torch_utils.py`.

`select_device()` must:

- parse `npu` and `npu:0`;
- import `torch_npu` before using `torch.npu`;
- fail clearly if `torch_npu` is installed but cannot be imported because the local CANN, driver, ABI, or wheel combination is broken;
- validate that `torch.npu` exists;
- validate `torch.npu.is_available()`;
- validate `torch.npu.device_count()`;
- call `torch.npu.set_device(index)`;
- return `torch.device(f"npu:{index}")`;
- log NPU name with `torch.npu.get_device_name(index)` when available.

Error messages must distinguish:

- `torch_npu` not installed;
- `torch.npu` missing after import;
- NPU unavailable;
- requested index out of range;
- unsupported multi-NPU syntax.

Do not set `CUDA_VISIBLE_DEVICES` for NPU. Continue clearing it for explicit `cpu` and `mps` as today.

### Training

Modify `ultralytics/engine/trainer.py`.

Training must treat single-card NPU as an accelerator but not as a DDP target.

Required behavior:

- `self.device = select_device(self.args.device)` may return `npu:0`;
- `self.args.device` should become `str(self.device)` for NPU so resume/final val does not re-run ambiguous selection;
- `world_size` for `npu` is 1;
- NPU multi-card input must fail before DDP launch;
- `_setup_ddp()` remains CUDA-only and must not be reached for NPU;
- `self.model.to(self.device)` must work for NPU;
- AMP tensor, autocast, and GradScaler must support `device.type == "npu"`;
- memory and OOM paths must call NPU APIs rather than CUDA APIs.

Keep CUDA behavior unchanged.

### AMP and GradScaler

Modify `ultralytics/utils/checks.py` and training setup.

NPU must not simply return `False` from `check_amp()`. Instead:

- detect `device.type == "npu"`;
- run a real minimal NPU AMP validation using `torch.amp.autocast("npu", enabled=True)`;
- use `torch.amp.GradScaler("npu", enabled=...)` when PyTorch version supports the device-type argument;
- if NPU AMP validation fails, return `False` and log the reason.

Training setup must not construct `torch.amp.GradScaler("npu", enabled=False)` after AMP has already been downgraded. If NPU AMP is disabled, use the existing disabled scaler path. If `torch.amp.GradScaler("npu", enabled=True)` fails during setup despite validation, log the reason, set `amp=False`, and create a disabled non-NPU scaler so training setup does not crash after partial initialization.

The validation should be lightweight. It should not rely on CUDA-only device probes or CUDA reference inference. A suitable first implementation is:

1. create a tiny local `torch.nn.Sequential` model with convolutional layers;
2. move it to the selected NPU;
3. create an NPU tensor input;
4. run forward under `torch.amp.autocast("npu", enabled=True)`;
5. scale the loss with `torch.amp.GradScaler("npu", enabled=True)`;
6. run backward, optimizer step, scaler update, and `torch.npu.synchronize()`.

If the local `torch_npu` version does not support a needed AMP API, training with `amp=True` must degrade to `amp=False` with a clear warning, not crash after partial setup.

### Timing, Memory, Profile, and OOM

Modify `ultralytics/utils/torch_utils.py`, `ultralytics/utils/ops.py`, and `ultralytics/engine/trainer.py`.

NPU equivalents:

- `torch.cuda.synchronize(device)` -> `torch.npu.synchronize()`;
- `torch.cuda.empty_cache()` -> `torch.npu.empty_cache()`;
- `torch.cuda.memory_reserved(device)` -> `torch.npu.memory_reserved(device)` when supported, else `torch.npu.memory_reserved()`;
- `torch.cuda.memory_allocated(device)` -> `torch.npu.memory_allocated(device)` when supported, else `torch.npu.memory_allocated()`;
- `torch.cuda.get_device_properties(device).total_memory` -> `torch.npu.get_device_properties(device).total_memory` when supported, else no total-memory fraction.

Any NPU helper must tolerate minor `torch_npu` API signature differences by trying the device argument first and falling back to no-argument form on `TypeError`.

OOM handling:

- CUDA keeps `isinstance(e, torch.cuda.OutOfMemoryError)`;
- NPU should use a `torch_npu` specific OOM exception if one is consistently available;
- otherwise match NPU OOM messages such as `out of memory` or `oom`;
- non-OOM NPU errors must not be swallowed.

### AutoBatch

Modify `ultralytics/utils/autobatch.py`.

Current non-CUDA behavior returns a default batch size for CPU/MPS/NPU. NPU should try to match CUDA behavior where practical:

- inspect the model device;
- for `device.type == "npu"`, query reserved, allocated, and total memory through `torch.npu`;
- run the same or equivalent batch-size profiling curve used for CUDA;
- clear NPU cache in `finally`.

If required NPU memory APIs are unavailable, explicitly warn and return the default batch size. That fallback is acceptable only with a clear message.

Implementation details:

- use `torch.npu.get_device_properties(device).total_memory` when possible;
- fall back to `torch.npu.get_device_properties()` on `TypeError`;
- use `torch.npu.memory_reserved(device)` and `torch.npu.memory_allocated(device)` when possible;
- fall back to no-argument forms on `TypeError`;
- reuse `profile_ops(..., device=device, max_num_obj=max_num_obj)`;
- call `torch.npu.empty_cache()` in cleanup for NPU;
- do not gate NPU AutoBatch on `torch.backends.cudnn.benchmark`.

### Inference and AutoBackend

Modify `ultralytics/nn/autobackend.py` and predictor/validator call sites as needed.

Required behavior:

- PyTorch `.pt` and in-memory `nn.Module` support NPU;
- `AutoBackend.from_numpy()` creates tensors on `self.device`;
- warmup tensors are allocated on NPU for NPU-supported formats;
- unsupported third-party formats must not be treated as NPU-capable just because `device.type != "cpu"`.

Backend boundaries:

- ONNX Runtime CUDA provider remains CUDA-only;
- TensorRT remains CUDA-only;
- Paddle GPU remains CUDA-only;
- OpenVINO/CoreML/TFLite/MNN/NCNN/RKNN keep existing backend semantics.

If a user asks for `device=npu` with a format that cannot run on NPU, the code should either fall back according to the existing backend's documented behavior or raise a clear unsupported-backend error. Do not silently run a CUDA provider.

Initial supported NPU runtime formats:

- `pt`;
- `torchscript`, if the exported artifact is compatible with `torch_npu`.

Initial unsupported NPU runtime formats should fall back to CPU or fail clearly:

- `onnx` / `dnn`;
- `engine`;
- `paddle`;
- `coreml`, `saved_model`, `pb`, `tflite`, `edgetpu`;
- `openvino`, `mnn`, `ncnn`, `imx`, `rknn`, `triton`, `executorch`, `axelera`.

### Export

Modify `ultralytics/engine/exporter.py` and export helpers where needed.

Required export design:

- `device=npu` must be accepted by the common export entry path;
- TorchScript export should run on NPU if `torch_npu` supports the required operations, otherwise fail or fall back with clear messaging;
- ONNX export should support exporting a model selected with `device=npu`; if PyTorch ONNX export requires CPU for a specific path, move deliberately and log it;
- `half=True` on NPU export must have explicit rules per format;
- TensorRT/engine export must reject `device=npu` clearly because it is NVIDIA CUDA-only;
- DLA remains NVIDIA Jetson-only;
- `optimize=True` CPU-only rules remain unchanged.

For explicit `device=npu`, unsupported export formats must be rejected using the raw requested device string before `select_device()`, `model.to(device)`, or dummy input creation. This ensures a machine without Ascend hardware still reports the format boundary, not a misleading `torch_npu` installation or availability error.

Export tests must cover at least one successful `device=npu` export path and one clear CUDA-only rejection path.

Export behavior matrix:

| Format | `device=npu` behavior |
| --- | --- |
| `torchscript` | Attempt NPU export if supported by the local `torch_npu`; otherwise fail or fall back with explicit logging. |
| `onnx` | Accept `device=npu`, then deliberately switch to CPU export with a warning to avoid unsupported `torch_npu` ONNX paths. |
| `openvino`, `coreml`, `saved_model`, `pb`, `tflite`, `edgetpu`, `mnn`, `ncnn`, `rknn`, `executorch`, `axelera`, `paddle` | Reject `device=npu` before moving model or inputs to NPU; use `device=cpu` for these export chains. |
| `engine` / TensorRT | Reject `device=npu` clearly because TensorRT is NVIDIA CUDA-only. |
| DLA | Keep NVIDIA Jetson-only. |

Error text should use "accelerator devices" when the restriction applies to CUDA and NPU, not "cuda devices".

### Data Movement

Audit YOLO task train/val/predict files for tensor movement.

Rules:

- all batch tensors must move with `.to(self.device)`;
- keep `non_blocking=self.device.type == "cuda"` unless Ascend documentation and testing prove an NPU equivalent is beneficial;
- tensor creation with `device=self.device` should work for NPU;
- no task-specific path should call CUDA solely because the device is an accelerator.

### Environment Reporting

Modify `ultralytics/utils/checks.py` and add small helpers in `ultralytics/utils/torch_utils.py` if needed.

`check_yolo()` and `collect_system_info()` should report NPU information when NPU is selected or available:

- NPU device count;
- NPU device name;
- `torch_npu` version if available;
- CANN/driver information only if available through stable APIs.

`collect_system_info()` should first attempt `import torch_npu`, because a fresh process may not have `torch.npu` attached until the package is imported. If `torch_npu` import or `torch.npu` probing raises a native-extension error, keep NPU fields `None` and do not fail system reporting for CPU/CUDA users.

Do not make NPU reporting mandatory for CPU/CUDA users.

## Testing Strategy

NPU success-path tests should use real `torch_npu` and real `torch.npu`. They should not mock a successful NPU.

Create a dedicated NPU test module, for example `tests/test_npu.py`, with module-level skip:

```python
try:
    import torch_npu  # noqa
except ImportError:
    pytest.skip("torch_npu is not installed", allow_module_level=True)

if not hasattr(torch, "npu") or not torch.npu.is_available() or torch.npu.device_count() == 0:
    pytest.skip("Ascend NPU is not available", allow_module_level=True)
```

Real NPU tests should cover:

- `select_device("npu")`;
- `select_device("npu:0")`;
- tensor creation and `.to("npu:0")`;
- minimal YOLO prediction on NPU;
- minimal YOLO training for one epoch on NPU;
- minimal YOLO validation on NPU;
- AMP training path on NPU, with documented safe downgrade if unsupported;
- AutoBatch NPU behavior;
- `profile_ops(..., device="npu:0")`;
- at least one successful export path;
- at least one CUDA-only export rejection such as TensorRT with `device=npu`.

Mocking is allowed only for negative or hard-to-trigger branches:

- `torch_npu` missing;
- `torch.npu` missing after import;
- NPU unavailable;
- index out of range;
- unsupported multi-NPU syntax;
- missing optional `torch.npu.memory_*` API.

Mock tests must not be used as evidence that NPU execution works.

## Acceptance Criteria

Implementation is complete when:

- CUDA, CPU, and MPS behavior remain unchanged;
- `device=npu` and `device=npu:0` work for single-card Ascend NPU;
- omitted `device` follows CUDA > NPU > MPS > CPU;
- NPU train, val, and predict paths execute on real NPU;
- AMP is either validated on NPU or safely disabled with a clear warning;
- NPU memory, timing, profiling, cache clearing, and OOM behavior avoid CUDA APIs;
- AutoBatch has a real NPU attempt or a clear API-limited fallback;
- export behavior for `device=npu` is explicit for each relevant format;
- unsupported NPU multi-card and CUDA-only backends fail clearly;
- real NPU tests pass on Ascend hardware and skip elsewhere;
- normal CI passes without Ascend hardware.

## Current Workspace Status

Current code has partial NPU support but is not complete. This iteration addresses:

- local NPU AMP smoke validation instead of unconditional `False`;
- NPU AutoBatch memory inspection and profile-based fitting;
- ONNX Runtime and Paddle CUDA checks constrained to `device.type == "cuda"`;
- `AutoBackend` CPU fallback for NPU with unsupported third-party runtime formats;
- TensorRT export rejection for `device=npu`;
- `collect_system_info()` NPU fields;
- fresh-process `collect_system_info()` attempts `import torch_npu` before checking `torch.npu`;
- omitted-device auto-selection honors CUDA > NPU > MPS > CPU;
- NPU device logging uses `get_npu_info()` fallback instead of assuming `torch.npu.get_device_name()`;
- ONNX simplify dependencies and Paddle export dependencies are selected from the requested device type, not host CUDA availability;
- NPU OOM detection avoids broad substring matching such as matching `boom`;
- unsupported NPU runtime formats fail clearly instead of silently falling back to CPU;
- NPU export formats outside TorchScript/ONNX fail clearly before model/input tensors move to NPU;
- ONNX export with `device=npu` performs an explicit logged CPU transition before dummy input/model creation;
- unsupported multi-NPU device strings include an explicit out-of-scope message;
- explicit `device=npu` distinguishes `torch_npu` missing, `torch.npu` missing after import, and NPU unavailable;
- NPU branches in `time_sync()`, `Profile`, `memory_usage()`, and trainer memory helpers;
- real-hardware `tests/test_npu.py` with module-level skip when Ascend NPU is unavailable.

Remaining gaps:

- `select_device()` supports `npu` / `npu:0`, but error handling should still be reviewed for all invalid spellings.
- Real Ascend hardware verification is still required for train, predict, export, AMP, and AutoBatch.

## Iteration Rules

When code review feedback or user dissatisfaction appears:

1. identify which design assumption failed;
2. update this document first;
3. then update code to match the revised design;
4. add or adjust tests to protect the new design;
5. keep implementation details aligned with the CUDA checklist.

If repeated explicit branches become unmanageable, propose a second-phase `DeviceBackend` abstraction. Do not introduce that abstraction in this phase unless the design is revised and approved.
