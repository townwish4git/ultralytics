# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

import pytest
import torch

try:
    import torch_npu  # noqa
except ImportError:
    pytest.skip("torch_npu is not installed", allow_module_level=True)

if not hasattr(torch, "npu") or not torch.npu.is_available() or torch.npu.device_count() == 0:
    pytest.skip("Ascend NPU is not available", allow_module_level=True)

from ultralytics import YOLO
from ultralytics.utils import ASSETS
from ultralytics.utils.autobatch import autobatch
from ultralytics.utils.torch_utils import profile_ops, select_device


def test_select_device_npu():
    """Test explicit Ascend NPU device selection on real hardware."""
    device = select_device("npu", verbose=False)

    assert device.type == "npu"
    assert device.index == 0


def test_tensor_moves_to_npu():
    """Test basic tensor movement to Ascend NPU."""
    device = select_device("npu:0", verbose=False)
    x = torch.ones(1, device="cpu").to(device)

    assert x.device.type == "npu"
    assert x.item() == 1


@pytest.mark.slow
def test_yolo_predict_on_npu():
    """Test minimal YOLO prediction on Ascend NPU."""
    model = YOLO("yolo26n.yaml")
    results = model.predict(ASSETS / "bus.jpg", imgsz=32, device="npu", verbose=False)

    assert len(results) == 1


@pytest.mark.slow
def test_yolo_train_one_epoch_on_npu():
    """Test minimal single-card YOLO training on Ascend NPU."""
    results = YOLO("yolo26n.yaml").train(
        data="coco8.yaml",
        imgsz=32,
        epochs=1,
        batch=1,
        device="npu",
        plots=False,
        val=False,
    )

    assert results is not None


@pytest.mark.slow
def test_yolo_val_on_npu():
    """Test minimal YOLO validation on Ascend NPU."""
    metrics = YOLO("yolo26n.yaml").val(data="coco8.yaml", imgsz=32, batch=1, device="npu")

    assert metrics is not None


@pytest.mark.slow
def test_yolo_train_amp_on_npu():
    """Test minimal AMP training request on Ascend NPU."""
    results = YOLO("yolo26n.yaml").train(
        data="coco8.yaml",
        imgsz=32,
        epochs=1,
        batch=1,
        device="npu",
        amp=True,
        plots=False,
        val=False,
    )

    assert results is not None


@pytest.mark.slow
def test_autobatch_on_npu():
    """Test AutoBatch profiling path on Ascend NPU."""
    device = select_device("npu", verbose=False)
    model = YOLO("yolo26n.yaml").model.to(device)
    batch = autobatch(model, imgsz=32, batch_size=1, dataset_size=1)

    assert isinstance(batch, int)
    assert batch >= 1


@pytest.mark.slow
def test_profile_ops_on_npu():
    """Test operation profiling on Ascend NPU."""
    device = select_device("npu", verbose=False)
    x = torch.ones(1, 3, 8, 8, device=device)
    module = torch.nn.Identity().to(device)

    results = profile_ops(x, [module], n=1, device=device)

    assert len(results) == 1


@pytest.mark.slow
def test_yolo_torchscript_export_on_npu():
    """Test a minimal TorchScript export request on Ascend NPU."""
    path = YOLO("yolo26n.yaml").export(format="torchscript", imgsz=32, device="npu")

    assert path


@pytest.mark.slow
def test_yolo_onnx_export_with_npu_request():
    """Test ONNX export accepts device=npu and uses the explicit CPU export fallback."""
    path = YOLO("yolo26n.yaml").export(format="onnx", imgsz=32, device="npu")

    assert path
