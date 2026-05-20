# CUDA 后端相关代码位置与逻辑总结

本文档总结当前项目源码中与 CUDA 后端选择、CUDA 推理/训练/导出相关的主要代码位置和逻辑。行号基于当前工作区版本，后续代码变动后可能需要重新核对。

## 1. CUDA 设备选择入口

### `ultralytics/utils/torch_utils.py`

核心函数：

- `select_device()`：`ultralytics/utils/torch_utils.py:136`
- `get_gpu_info()`：`ultralytics/utils/torch_utils.py:129`
- `autocast()`：`ultralytics/utils/torch_utils.py:88`

主要逻辑：

1. `select_device(device="", ...)` 是项目内统一的设备选择入口。
2. 输入参数支持 `cpu`、`mps`、`cuda`、`cuda:0`、`0`、`0,1,2,3`、`-1`、`npu` 等形式。
3. 函数会把 `cuda:0` 规范化为 `0`，把列表/括号/空格等格式清理成逗号分隔的设备字符串。
4. 当用户传入 `cpu` 或 `mps` 时，会设置：

   ```python
   os.environ["CUDA_VISIBLE_DEVICES"] = ""
   ```

   这样可以强制 `torch.cuda.is_available()` 返回 false，避免后续路径误判为 CUDA。

5. 当用户显式请求 CUDA 设备时，例如 `device=0`、`device=0,1` 或 `device=cuda`：

   - `device=cuda` 会被改写为 `0`。
   - 设置 `CUDA_VISIBLE_DEVICES=device`。
   - 使用 `torch.cuda.is_available()` 和 `torch.cuda.device_count()` 校验可用性。
   - 校验失败时抛出 `ValueError`，提示用户改用 CPU 或传入有效 CUDA 设备。

6. 当没有显式指定设备时，逻辑优先选择 CUDA：

   ```python
   if not cpu and not mps and torch.cuda.is_available():
       arg = "cuda:0"
   ```

7. `get_gpu_info(index)` 使用 `torch.cuda.get_device_properties(index)` 获取 GPU 名称和显存大小，用于日志输出。

## 2. 自动选择空闲 CUDA GPU

### `ultralytics/utils/autodevice.py`

核心类：

- `GPUInfo`：`ultralytics/utils/autodevice.py:12`
- `GPUInfo.select_idle_gpu()`：`ultralytics/utils/autodevice.py:137`

触发位置：

- `select_device()` 中检测到 `device` 包含 `-1` 时调用：`ultralytics/utils/torch_utils.py:199`

主要逻辑：

1. 用户传入 `device=-1` 或 `device=-1,-1` 时，表示自动选择一个或多个空闲 GPU。
2. `GPUInfo` 通过 `pynvml` 查询 NVIDIA GPU 状态，包括：

   - GPU index
   - GPU name
   - utilization
   - memory used / total / free
   - temperature
   - power usage

3. `select_idle_gpu()` 会按照空闲程度筛选 GPU：

   - 空闲显存比例满足 `min_memory_fraction`
   - 空闲利用率满足 `min_util_fraction`
   - 按 GPU utilization 低、free memory 高排序
   - 加入随机 tie-breaker，降低多个进程同时启动时选中同一张卡的概率

4. 选中的 GPU index 会回填到 `device` 字符串，再交给 `select_device()` 的 CUDA 校验逻辑。

## 3. 训练中的 CUDA 逻辑

### `ultralytics/engine/trainer.py`

关键位置：

- 初始化设备：`ultralytics/engine/trainer.py:128`
- 计算 DDP world size：`ultralytics/engine/trainer.py:165`
- DDP 设置 CUDA device：`ultralytics/engine/trainer.py:256`
- 模型移动到设备：`ultralytics/engine/trainer.py:298`
- AMP / GradScaler：`ultralytics/engine/trainer.py:327`
- 显存读取与清理：`ultralytics/engine/trainer.py:599`
- CUDA OOM 判断：`ultralytics/engine/trainer.py:638`

主要逻辑：

1. Trainer 初始化时调用：

   ```python
   self.device = select_device(self.args.device)
   ```

2. 如果选择到 CUDA，会把 `self.args.device` 更新为 `CUDA_VISIBLE_DEVICES`，这样后续验证或恢复训练不会重复执行 `device=-1` 的搜索。
3. 根据 `args.device` 推导 `world_size`：

   - `device="0,1,2,3"` 时，`world_size=4`
   - `device=[0,1]` 时，`world_size=2`
   - `device=cpu` 或 `device=mps` 时，`world_size=0`
   - 未指定 device 但 `torch.cuda.is_available()` 为 true 时，默认 `world_size=1`

4. 多 GPU DDP 初始化时：

   ```python
   torch.cuda.set_device(RANK)
   self.device = torch.device("cuda", RANK)
   dist.init_process_group(backend="nccl" if dist.is_nccl_available() else "gloo", ...)
   ```

5. 训练开始前，模型会移动到当前设备：

   ```python
   self.model = self.model.to(self.device)
   ```

6. AMP 逻辑：

   - `self.amp` tensor 会放到当前设备。
   - `check_amp(self.model)` 用于检查当前 CUDA GPU 是否适合 AMP。
   - PyTorch 新版本使用 `torch.amp.GradScaler(device_type, ...)`。
   - 旧版本回退到 `torch.cuda.amp.GradScaler(...)`。

7. 显存统计：

   - CUDA 路径使用 `torch.cuda.memory_reserved()`。
   - 总显存使用 `torch.cuda.get_device_properties(self.device).total_memory`。

8. 显存清理：

   - CPU 直接返回。
   - MPS 使用 `torch.mps.empty_cache()`。
   - NPU 使用 `torch.npu.empty_cache()`。
   - 其他非 CPU 后端默认使用 `torch.cuda.empty_cache()`。

9. OOM 判断：

   ```python
   isinstance(e, torch.cuda.OutOfMemoryError)
   ```

   CUDA OOM 会被识别，用于训练中自动降低 batch size 等恢复逻辑。

## 4. 自动 batch size 与 CUDA 显存

### `ultralytics/utils/autobatch.py`

核心函数：

- `check_train_batch_size()` / `autobatch()` 相关逻辑：`ultralytics/utils/autobatch.py:59`

主要逻辑：

1. 该模块明确面向 CUDA 显存估算。
2. 如果当前模型设备是 `cpu`、`mps` 或 `npu`，会直接警告并返回默认 batch size。
3. 如果 `torch.backends.cudnn.benchmark` 为 true，也会返回默认 batch size。
4. CUDA 路径会读取：

   - `torch.cuda.get_device_properties(device)`
   - `torch.cuda.memory_reserved(device)`
   - `torch.cuda.memory_allocated(device)`

5. 函数会 profile 多个 batch size，拟合显存占用曲线，估算在指定显存比例内可用的最大 batch size。
6. finally 中调用：

   ```python
   torch.cuda.empty_cache()
   ```

## 5. 推理中的 CUDA 逻辑

### `ultralytics/engine/predictor.py`

关键位置：

- `setup_model()`：`ultralytics/engine/predictor.py:400`

主要逻辑：

1. 预测初始化模型时调用：

   ```python
   self.model = AutoBackend(
       model=model or self.args.model,
       device=select_device(self.args.device, verbose=verbose),
       ...
   )
   ```

2. 实际 CUDA 推理能力由 `AutoBackend` 根据模型格式和 device 决定。
3. 初始化后使用：

   ```python
   self.device = self.model.device
   self.args.half = self.model.fp16
   ```

   以同步后端实际采用的 device 和 FP16 状态。

### `ultralytics/nn/autobackend.py`

关键位置：

- 后端设备检查：`ultralytics/nn/autobackend.py:187`

主要逻辑：

1. `AutoBackend` 根据模型格式选择具体后端。
2. 如果当前 device 是 CUDA 但模型格式不在以下集合中：

   ```python
   {"pt", "torchscript", "engine", "onnx", "paddle"}
   ```

   则会把 device 回退为 CPU。

3. 这意味着不是所有导出格式都支持 CUDA 推理，CUDA 主要用于 PyTorch、TorchScript、TensorRT engine、ONNX Runtime、Paddle 等后端。

## 6. ONNX Runtime CUDA 后端

### `ultralytics/nn/backends/onnx.py`

关键位置：

- CUDA 判断与依赖选择：`ultralytics/nn/backends/onnx.py:43`
- Provider 选择：`ultralytics/nn/backends/onnx.py:58`
- CUDA IO binding：`ultralytics/nn/backends/onnx.py:88`

主要逻辑：

1. CUDA 条件：

   ```python
   cuda = isinstance(self.device, torch.device) and torch.cuda.is_available() and self.device.type != "cpu"
   ```

2. CUDA 为 true 时要求安装 `onnxruntime-gpu`，否则使用 `onnxruntime`。
3. 如果 ONNX Runtime 可用 provider 中包含 `CUDAExecutionProvider`：

   ```python
   providers = [("CUDAExecutionProvider", {"device_id": self.device.index}), "CPUExecutionProvider"]
   ```

4. 如果请求 CUDA 但 `CUDAExecutionProvider` 不可用：

   - 日志警告
   - `self.device = torch.device("cpu")`
   - `cuda = False`

5. 静态 shape 且 CUDA 可用时启用 IO binding，把输出 tensor 直接绑定在 CUDA device 上，减少 CPU/GPU 拷贝。

## 7. TensorRT CUDA 后端

### `ultralytics/nn/backends/tensorrt.py`

关键位置：

- TensorRT 后端初始化：`ultralytics/nn/backends/tensorrt.py:18`
- CPU 强制切 CUDA：`ultralytics/nn/backends/tensorrt.py:45`
- 反序列化 CUDA engine：`ultralytics/nn/backends/tensorrt.py:62`

主要逻辑：

1. TensorRT backend 专门用于 NVIDIA TensorRT engine。
2. 如果传入 device 是 CPU，会强制改成：

   ```python
   self.device = torch.device("cuda:0")
   ```

3. 使用 TensorRT Runtime 读取 `.engine` 文件，并调用：

   ```python
   runtime.deserialize_cuda_engine(...)
   ```

4. 支持：

   - TensorRT 7-9
   - TensorRT 10+
   - dynamic shape
   - FP16
   - DLA core metadata

## 8. Paddle CUDA 后端

### `ultralytics/nn/backends/paddle.py`

关键位置：

- CUDA 判断与依赖选择：`ultralytics/nn/backends/paddle.py:29`
- Paddle GPU 启用：`ultralytics/nn/backends/paddle.py:54`

主要逻辑：

1. 如果当前 device 非 CPU 且 `torch.cuda.is_available()` 为 true，则认为 Paddle 推理应走 CUDA。
2. CUDA 路径要求安装：

   ```text
   paddlepaddle-gpu>=3.0.0,<3.3.0
   ```

3. 通过 Paddle Inference config 启用 GPU：

   ```python
   config.enable_use_gpu(memory_pool_init_size_mb=2048, device_id=self.device.index or 0)
   ```

## 9. TensorRT 导出相关 CUDA 逻辑

### `ultralytics/engine/exporter.py`

关键位置：

- TensorRT 格式归一化：`ultralytics/engine/exporter.py:283`
- TensorRT 默认分配 GPU：`ultralytics/engine/exporter.py:303`
- DLA 参数处理：`ultralytics/engine/exporter.py:306`
- 统一 select_device：`ultralytics/engine/exporter.py:314`
- TorchScript half 与 CPU 兼容检查：`ultralytics/engine/exporter.py:369`
- `optimize=True` 禁止 CUDA：`ultralytics/engine/exporter.py:375`
- TensorRT export 入口：`ultralytics/engine/exporter.py:878`

主要逻辑：

1. `format=tensorrt` 或 `format=trt` 会归一化为 `engine`。
2. 导出 TensorRT engine 时，如果用户没有传 device：

   ```python
   self.args.device = "0"
   ```

   因为 TensorRT 导出必须在 GPU 上执行。

3. 如果传入 `device=dla:0` 或 `device=dla:1`：

   - 保存 DLA core id
   - 将实际导出 device 改为 `"0"`
   - 校验 DLA core 只能是 `0` 或 `1`

4. 导出时统一调用：

   ```python
   self.device = select_device("cpu" if self.args.device is None else self.args.device)
   ```

5. `half=True` 导出 TorchScript 时，如果当前是 CPU，会自动关闭 half。
6. `optimize=True` 只允许 CPU，不兼容 CUDA。
7. `export_engine()` 中明确要求当前输入 tensor 不在 CPU：

   ```python
   assert self.im.device.type != "cpu", "export running on CPU but must be on GPU, i.e. use 'device=0'"
   ```

### `ultralytics/utils/export/engine.py`

关键位置：

- `onnx2engine()`：`ultralytics/utils/export/engine.py:110`
- TensorRT builder/config：`ultralytics/utils/export/engine.py:155`
- FP16/INT8 能力判断：`ultralytics/utils/export/engine.py:166`
- DLA 设置：`ultralytics/utils/export/engine.py:169`
- INT8 calibration：`ultralytics/utils/export/engine.py:210`
- calibration batch 移动到 CUDA：`ultralytics/utils/export/engine.py:256`

主要逻辑：

1. `onnx2engine()` 将 ONNX 转为 TensorRT engine。
2. 读取 TensorRT 版本，创建 builder、network、config。
3. 根据硬件能力判断：

   ```python
   half = builder.platform_has_fast_fp16 and half
   int8 = builder.platform_has_fast_int8 and int8
   ```

4. DLA 仅支持 NVIDIA Jetson：

   - 非 Jetson 使用 DLA 会抛出 `ValueError`
   - DLA 要求 `half=True` 或 `int8=True`
   - 设置 `trt.DeviceType.DLA`
   - 设置 `trt.BuilderFlag.GPU_FALLBACK`

5. INT8 calibration 时，校准 batch 会确保在 CUDA 上：

   ```python
   im0s = im0s.to("cuda") if im0s.device.type == "cpu" else im0s
   return [int(im0s.data_ptr())]
   ```

## 10. 其它 CUDA 相关辅助逻辑

### `ultralytics/utils/checks.py`

关键位置：

- TensorRT 依赖检查：`ultralytics/utils/checks.py:528`
- AMP 检查：`ultralytics/utils/checks.py:860`
- CUDA 设备数量检查：`ultralytics/utils/checks.py:971`

主要逻辑：

1. `check_tensorrt()` 在 Linux 上根据 `torch.version.cuda` 选择 `tensorrt-cuXX` 包。
2. `check_amp()`：

   - CPU/MPS/NPU 直接返回 false
   - CUDA 下根据 GPU 名称过滤已知 AMP 问题设备
   - 使用 FP32 与 AMP 推理结果做一致性校验

3. `cuda_device_count()`：

   - Jetson 使用 `torch.cuda.device_count()`
   - 其他平台优先使用 `nvidia-smi --query-gpu=count`

### `ultralytics/utils/ops.py`

关键位置：

- `Profile`：`ultralytics/utils/ops.py:18`

主要逻辑：

1. 如果 device 字符串以 `cuda` 或 `npu` 开头，则认为需要加速器同步计时。
2. CUDA 路径调用：

   ```python
   torch.cuda.synchronize(self.device)
   ```

### `ultralytics/data/loaders.py`

关键位置：

- stream loader 初始化：`ultralytics/data/loaders.py:103`

主要逻辑：

1. 对固定尺寸 stream 推理启用：

   ```python
   torch.backends.cudnn.benchmark = True
   ```

2. 这是典型 CUDA/cuDNN 性能优化。

### `ultralytics/models/yolo/detect/train.py`

关键位置：

- batch 移动到设备：`ultralytics/models/yolo/detect/train.py:116`

主要逻辑：

```python
batch[k] = v.to(self.device, non_blocking=self.device.type == "cuda")
```

CUDA 下启用 non-blocking tensor transfer。

### `ultralytics/models/yolo/detect/val.py`

关键位置：

- 验证 batch 移动到设备：`ultralytics/models/yolo/detect/val.py:72`

主要逻辑同训练：

```python
batch[k] = v.to(self.device, non_blocking=self.device.type == "cuda")
```

## 11. 整体 CUDA 逻辑流

典型训练流程：

```text
CLI / Python API 传入 device
        |
        v
get_cfg() 读取配置
        |
        v
Trainer.__init__()
        |
        v
select_device()
        |
        +--> device=cpu/mps: 清空 CUDA_VISIBLE_DEVICES
        |
        +--> device=0/0,1/cuda: 设置 CUDA_VISIBLE_DEVICES 并校验 torch.cuda
        |
        +--> device=-1: GPUInfo 自动选择空闲 GPU 后再走 CUDA 校验
        |
        v
model.to(self.device)
        |
        v
AMP / GradScaler / DDP / CUDA memory / CUDA OOM handling
```

典型推理流程：

```text
Predictor.setup_model()
        |
        v
select_device()
        |
        v
AutoBackend(...)
        |
        +--> PyTorch/TorchScript: 使用 torch device
        +--> ONNX: CUDAExecutionProvider 或 CPUExecutionProvider
        +--> TensorRT: CUDA engine
        +--> Paddle: enable_use_gpu()
        +--> 其它不支持 CUDA 的格式回退 CPU
```

典型 TensorRT 导出流程：

```text
Exporter.__call__()
        |
        v
format=tensorrt/trt -> engine
        |
        v
未指定 device 时自动设置 device=0
        |
        v
select_device()
        |
        v
model/input tensor 移动到 CUDA
        |
        v
export_onnx()
        |
        v
onnx2engine()
        |
        +--> TensorRT builder
        +--> FP16/INT8 能力判断
        +--> DLA/GPU fallback
        +--> INT8 calibration 数据移到 CUDA
```

## 12. 重点结论

1. 项目中 CUDA 后端选择的中心是 `select_device()`，它负责解析用户输入、设置 `CUDA_VISIBLE_DEVICES`、校验 CUDA 可用性并返回 `torch.device`。
2. `device=-1` 的自动空闲 GPU 选择依赖 `ultralytics/utils/autodevice.py` 中的 NVML 查询。
3. 训练、预测、验证、导出都不直接各自解析 CUDA，而是大多通过 `select_device()` 获取规范化设备。
4. CUDA 专用逻辑主要集中在：

   - DDP：`torch.cuda.set_device()`、NCCL
   - AMP：`torch.amp` / `torch.cuda.amp`
   - 显存：`torch.cuda.memory_reserved()`、`torch.cuda.get_device_properties()`、`torch.cuda.empty_cache()`
   - OOM：`torch.cuda.OutOfMemoryError`
   - ONNX Runtime：`CUDAExecutionProvider` 与 IO binding
   - TensorRT：engine 加载、导出、FP16/INT8/DLA
   - Paddle：`enable_use_gpu()`

5. 如果某个后端格式不支持 CUDA，`AutoBackend` 会把 device 回退为 CPU，避免错误地在 CUDA 上运行不支持的模型格式。
