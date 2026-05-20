# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

import sys
import builtins
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from tests import MODEL, SOURCE, TASK_MODEL_DATA
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.engine.exporter import Exporter
from ultralytics.engine.trainer import BaseTrainer
from ultralytics.models.yolo import classify, detect, obb, pose, segment
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils import ASSETS, DEFAULT_CFG, WEIGHTS_DIR


def test_func(*args, **kwargs):
    """Test function used as a callback stub to verify callback registration."""
    print("callback test passed")


def test_export():
    """Test model exporting functionality by adding a callback and verifying its execution."""
    exporter = Exporter()
    exporter.add_callback("on_export_start", test_func)
    assert test_func in exporter.callbacks["on_export_start"], "on_export_start callback not registered"
    f = exporter(model=YOLO("yolo26n.yaml").model)
    YOLO(f)(SOURCE)  # exported model inference


def test_tensorrt_export_rejects_npu_device():
    """Test TensorRT export fails clearly for NPU because TensorRT is CUDA-only."""
    exporter = Exporter(overrides={"format": "engine", "device": "npu"})

    with pytest.raises(ValueError, match="CUDA-only"):
        exporter(model=SimpleNamespace())


def test_non_torchscript_onnx_export_rejects_npu_device(monkeypatch):
    """Test unsupported NPU export formats fail before moving model or inputs to NPU."""
    exporter = Exporter(overrides={"format": "paddle", "device": "npu"})
    monkeypatch.setattr(
        "ultralytics.engine.exporter.select_device",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("select_device should not run")),
    )

    with pytest.raises(ValueError, match="(?i)paddle.*does not support device='npu'"):
        exporter(model=SimpleNamespace(task="detect"))


def test_onnx_export_simplify_uses_cpu_runtime_for_npu_device(monkeypatch):
    """Test ONNX simplify dependencies do not request onnxruntime-gpu for NPU export."""
    exporter = Exporter(overrides={"format": "onnx", "simplify": True})
    exporter.device = SimpleNamespace(type="npu")
    exporter.args.nms = False
    exporter.args.opset = 12
    exporter.model = SimpleNamespace(task="detect")
    exporter.file = ASSETS / "dummy.pt"

    captured = {}

    def fake_check_requirements(requirements, *args, **kwargs):
        captured["requirements"] = requirements
        raise RuntimeError("stop after requirements")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr("ultralytics.engine.exporter.check_requirements", fake_check_requirements)

    with pytest.raises(RuntimeError, match="stop after requirements"):
        exporter.export_onnx()

    assert "onnxruntime" in captured["requirements"]
    assert "onnxruntime-gpu" not in captured["requirements"]


def test_onnx_export_npu_request_moves_to_cpu_before_input_creation(monkeypatch):
    """Test ONNX export with device=npu deliberately switches to CPU before building dummy input."""
    exporter = Exporter(overrides={"format": "onnx", "device": "npu"})
    model = SimpleNamespace(
        task="detect",
        names={0: "class0"},
        yaml={"channels": 3},
        stride=torch.tensor([32]),
    )
    captured = {}

    class FakeZeros:
        def to(self, device):
            captured["device"] = device
            raise RuntimeError("stop after input device")

    monkeypatch.setattr(
        "ultralytics.engine.exporter.select_device",
        lambda *_args, **_kwargs: SimpleNamespace(type="npu"),
    )
    monkeypatch.setattr(torch, "zeros", lambda *args, **kwargs: FakeZeros())

    with pytest.raises(RuntimeError, match="stop after input device"):
        exporter(model=model)

    assert captured["device"] == torch.device("cpu")


def test_paddle_export_uses_cpu_package_for_npu_input(monkeypatch, tmp_path):
    """Test Paddle export does not request paddlepaddle-gpu when the example tensor is on NPU."""
    from ultralytics.utils.export import paddle as paddle_export

    captured = {}

    class FakeTensor:
        device = SimpleNamespace(type="npu")

    def fake_check_requirements(requirements, *args, **kwargs):
        captured["requirements"] = requirements
        raise RuntimeError("stop after requirements")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(paddle_export, "check_requirements", fake_check_requirements, raising=False)

    with pytest.raises(RuntimeError, match="stop after requirements"):
        paddle_export.torch2paddle(SimpleNamespace(), FakeTensor(), tmp_path)

    assert "paddlepaddle-gpu>=3.0.0,<3.3.0" not in captured["requirements"]
    assert any(str(req).startswith("paddlepaddle") for req in captured["requirements"])


def test_select_device_defaults_to_mps_when_cuda_and_npu_unavailable(monkeypatch):
    """Test omitted device keeps the documented CUDA > NPU > MPS > CPU selection order."""
    from ultralytics.utils import torch_utils

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "torch_npu":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True, raising=False)
    monkeypatch.setattr(torch_utils, "TORCH_2_0", True)

    assert torch_utils.select_device("", verbose=False) == torch.device("mps")


def test_select_device_auto_ignores_broken_torch_npu(monkeypatch):
    """Test automatic device probing ignores broken torch_npu installs for CPU/CUDA users."""
    from ultralytics.utils import torch_utils

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "torch_npu":
            raise OSError("CANN library mismatch")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False, raising=False)

    assert torch_utils.select_device("", verbose=False) == torch.device("cpu")


def test_select_device_npu_tolerates_missing_get_device_name(monkeypatch):
    """Test NPU selection logs through helper fallback when get_device_name is unavailable."""
    from ultralytics.utils import torch_utils

    fake_npu = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        set_device=lambda *_: None,
        get_device_properties=lambda *_: SimpleNamespace(name="Ascend 910B"),
    )
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    monkeypatch.setattr(torch_utils, "get_npu_info", lambda index=0: "Ascend 910B")
    monkeypatch.setattr(torch_utils.torch, "device", lambda value: SimpleNamespace(type="npu", index=0))
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())

    assert torch_utils.select_device("npu", verbose=True).type == "npu"


def test_select_device_npu_missing_torch_npu_attribute_has_specific_error(monkeypatch):
    """Test importing torch_npu without attaching torch.npu produces a distinct error."""
    from ultralytics.utils import torch_utils

    monkeypatch.delattr(torch, "npu", raising=False)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())

    with pytest.raises(ValueError, match="torch.npu is unavailable after importing torch_npu"):
        torch_utils.select_device("npu", verbose=False)


def test_select_device_rejects_multi_npu_with_clear_message(monkeypatch):
    """Test multi-NPU spellings fail with an explicit scope message."""
    from ultralytics.utils import torch_utils

    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(is_available=lambda: True, device_count=lambda: 2),
        raising=False,
    )
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())

    with pytest.raises(ValueError, match="Multi-NPU.*not supported"):
        torch_utils.select_device("npu:0,npu:1", verbose=False)


@pytest.mark.parametrize(
    "trainer_cls,validator_cls,predictor_cls,data,model,weights",
    [
        (
            detect.DetectionTrainer,
            detect.DetectionValidator,
            detect.DetectionPredictor,
            "coco8.yaml",
            "yolo26n.yaml",
            MODEL,
        ),
        (
            segment.SegmentationTrainer,
            segment.SegmentationValidator,
            segment.SegmentationPredictor,
            "coco8-seg.yaml",
            "yolo26n-seg.yaml",
            WEIGHTS_DIR / "yolo26n-seg.pt",
        ),
        (
            classify.ClassificationTrainer,
            classify.ClassificationValidator,
            classify.ClassificationPredictor,
            "imagenet10",
            "yolo26n-cls.yaml",
            None,
        ),
        (obb.OBBTrainer, obb.OBBValidator, obb.OBBPredictor, "dota8.yaml", "yolo26n-obb.yaml", None),
        (pose.PoseTrainer, pose.PoseValidator, pose.PosePredictor, "coco8-pose.yaml", "yolo26n-pose.yaml", None),
    ],
)
def test_task(trainer_cls, validator_cls, predictor_cls, data, model, weights):
    """Test YOLO training, validation, and prediction for various tasks."""
    overrides = {
        "data": data,
        "model": model,
        "imgsz": 32,
        "epochs": 1,
        "save": False,
        "mask_ratio": 1,
        "overlap_mask": False,
    }

    # Trainer
    trainer = trainer_cls(overrides=overrides)
    trainer.add_callback("on_train_start", test_func)
    assert test_func in trainer.callbacks["on_train_start"], "on_train_start callback not registered"
    trainer.train()

    # Validator
    cfg = get_cfg(DEFAULT_CFG)
    cfg.data = data
    cfg.imgsz = 32
    val = validator_cls(args=cfg)
    val.add_callback("on_val_start", test_func)
    assert test_func in val.callbacks["on_val_start"], "on_val_start callback not registered"
    val(model=trainer.best)

    # Predictor
    pred = predictor_cls(overrides={"imgsz": [64, 64]})
    pred.add_callback("on_predict_start", test_func)
    assert test_func in pred.callbacks["on_predict_start"], "on_predict_start callback not registered"

    # Determine model path for prediction
    model_path = weights if weights else trainer.best
    if model == "yolo26n.yaml":  # only for detection
        # Confirm there is no issue with sys.argv being empty
        with mock.patch.object(sys, "argv", []):
            result = pred(source=ASSETS, model=model_path)
            assert len(result) > 0, f"Predictor returned no results for {model}"
    else:
        result = pred(source=ASSETS, model=model_path)
        assert len(result) > 0, f"Predictor returned no results for {model}"

    # Test resume functionality
    with pytest.raises(AssertionError):
        trainer_cls(overrides={**overrides, "resume": trainer.last}).train()


@pytest.mark.parametrize("task,weight,data", TASK_MODEL_DATA)
def test_resume_incomplete(task, weight, data, tmp_path):
    """Test training resumes from an incomplete checkpoint."""
    train_args = {
        "data": data,
        "epochs": 2,
        "save": True,
        "plots": False,
        "workers": 0,
        "project": tmp_path,
        "name": task,
        "imgsz": 32,
        "exist_ok": True,
    }

    def stop_after_first_epoch(trainer):
        if trainer.epoch == 0:
            trainer.stop = True

    def disable_final_eval(trainer):
        trainer.final_eval = lambda: None

    model = YOLO(weight)
    model.add_callback("on_train_start", disable_final_eval)
    model.add_callback("on_train_epoch_end", stop_after_first_epoch)
    model.train(**train_args)
    last_path = model.trainer.last
    _, ckpt = load_checkpoint(last_path)
    assert ckpt["epoch"] == 0, "checkpoint should be resumable"

    # Resume training using the checkpoint
    resume_model = YOLO(last_path)
    resume_model.train(resume=True, **train_args)
    assert resume_model.trainer.start_epoch == resume_model.trainer.epoch == 1, "resume test failed"


def test_nan_recovery():
    """Test NaN loss detection and recovery during training."""
    nan_injected = [False]

    def inject_nan(trainer):
        """Inject NaN into loss during batch processing to test recovery mechanism."""
        if trainer.epoch == 1 and trainer.tloss is not None and not nan_injected[0]:
            trainer.tloss *= torch.tensor(float("nan"))
            nan_injected[0] = True

    overrides = {"data": "coco8.yaml", "model": "yolo26n.yaml", "imgsz": 32, "epochs": 3}
    trainer = detect.DetectionTrainer(overrides=overrides)
    trainer.add_callback("on_train_batch_end", inject_nan)
    trainer.train()
    assert nan_injected[0], "NaN injection failed"


@pytest.mark.parametrize(
    "kwargs,uses_weights",
    [({}, True), ({"pretrained": True}, True), ({"pretrained": False}, False), ({"pretrained": MODEL}, True)],
)
def test_train_reuses_loaded_checkpoint_model(monkeypatch, kwargs, uses_weights):
    """Test training reuses loaded checkpoint config while respecting the pretrained argument."""
    model = YOLO("yolo26n.yaml")
    model.ckpt = {"checkpoint": True}
    model.ckpt_path = "/tmp/fake.pt"
    model.overrides["model"] = "ul://glenn-jocher/m2/exp-14"
    model.overrides["pretrained"] = False
    original_model = model.model
    captured = {}

    class FakeTrainer:
        def __init__(self, overrides=None, _callbacks=None):
            self.overrides = overrides
            self.callbacks = _callbacks
            self.model = None
            self.validator = SimpleNamespace(metrics=None)
            self.best = MODEL.parent / "nonexistent-best.pt"
            self.last = MODEL
            captured["trainer"] = self

        def get_model(self, cfg=None, weights=None, verbose=True):
            captured["cfg"] = cfg
            captured["weights"] = weights
            return original_model

        def train(self):
            return None

    monkeypatch.setattr("ultralytics.engine.model.checks.check_pip_update_available", lambda: None)
    monkeypatch.setattr(model, "_smart_load", lambda key: FakeTrainer)
    monkeypatch.setattr(
        "ultralytics.engine.model.load_checkpoint",
        lambda path: (original_model, {"checkpoint": True}),
    )

    model.train(data="coco8.yaml", epochs=1, **kwargs)

    assert captured["trainer"].model is original_model, "Trainer model does not match original"
    assert captured["cfg"] == original_model.yaml, f"Config mismatch: {captured['cfg']} != {original_model.yaml}"
    assert captured["weights"] is (original_model if uses_weights else None), "Unexpected weights loaded"


@pytest.mark.parametrize("pretrained,uses_weights", [(True, True), (False, False), (MODEL, True)])
def test_setup_model_respects_pretrained_arg_for_pt_models(monkeypatch, pretrained, uses_weights):
    """Test .pt models use checkpoint config while respecting the pretrained argument."""
    captured = {}
    checkpoint_model = SimpleNamespace(yaml={"nc": 80})
    trainer = object.__new__(BaseTrainer)
    trainer.model = "yolo26n.pt"
    trainer.args = SimpleNamespace(pretrained=pretrained)
    trainer.resume = False

    def fake_get_model(cfg=None, weights=None, verbose=True):
        captured["cfg"] = cfg
        captured["weights"] = weights
        return SimpleNamespace()

    trainer.get_model = fake_get_model
    monkeypatch.setattr(
        "ultralytics.engine.trainer.load_checkpoint", lambda path: (checkpoint_model, {"checkpoint": True})
    )

    trainer.setup_model()

    assert captured["cfg"] == checkpoint_model.yaml, "Checkpoint config was not used"
    assert captured["weights"] is (checkpoint_model if uses_weights else None), "Unexpected weights loaded"


def test_check_amp_uses_npu_validation_without_cuda_probe(monkeypatch):
    """Test AMP checks use the NPU validation path without calling CUDA-only device APIs."""
    from ultralytics.utils.checks import check_amp

    class FakeModel:
        def parameters(self):
            return iter([SimpleNamespace(device=SimpleNamespace(type="npu"))])

    monkeypatch.setattr(
        torch.cuda,
        "get_device_name",
        lambda *_: (_ for _ in ()).throw(AssertionError("CUDA should not be queried for NPU")),
    )
    monkeypatch.setattr("ultralytics.utils.checks._check_amp_npu", lambda *_: True, raising=False)

    assert check_amp(FakeModel()) is True


def test_trainer_npu_memory_helpers(monkeypatch):
    """Test trainer memory helpers use torch.npu APIs for NPU devices."""
    calls = {"empty_cache": 0}

    fake_npu = SimpleNamespace(
        memory_reserved=lambda *_: 2 * 2**30,
        get_device_properties=lambda *_: SimpleNamespace(total_memory=8 * 2**30),
        empty_cache=lambda: calls.__setitem__("empty_cache", calls["empty_cache"] + 1),
    )
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)

    trainer = object.__new__(BaseTrainer)
    trainer.device = SimpleNamespace(type="npu", index=0)

    assert trainer._get_memory() == 2
    assert trainer._get_memory(fraction=True) == 0.25

    trainer._clear_memory()
    assert calls["empty_cache"] == 1


def test_trainer_disabled_npu_amp_uses_safe_grad_scaler(monkeypatch):
    """Test disabled NPU AMP does not construct a disabled NPU GradScaler."""
    from ultralytics.engine import trainer as trainer_module

    calls = []

    class DummyScaler:
        pass

    def fake_grad_scaler(device, enabled=True):
        calls.append((device, enabled))
        if device == "npu":
            raise RuntimeError("NPU scaler unsupported")
        return DummyScaler()

    monkeypatch.setattr(trainer_module, "TORCH_2_4", True)
    monkeypatch.setattr(torch.amp, "GradScaler", fake_grad_scaler)

    trainer = object.__new__(BaseTrainer)
    trainer.device = SimpleNamespace(type="npu")
    trainer.amp = False

    assert isinstance(trainer._get_grad_scaler(), DummyScaler)
    assert calls == [("cuda", False)]
    assert trainer.amp is False


def test_trainer_npu_amp_scaler_failure_disables_amp(monkeypatch):
    """Test NPU GradScaler construction failures downgrade AMP instead of crashing setup."""
    from ultralytics.engine import trainer as trainer_module

    calls = []

    class DummyScaler:
        pass

    def fake_grad_scaler(device, enabled=True):
        calls.append((device, enabled))
        if device == "npu":
            raise RuntimeError("NPU scaler unsupported")
        return DummyScaler()

    monkeypatch.setattr(trainer_module, "TORCH_2_4", True)
    monkeypatch.setattr(torch.amp, "GradScaler", fake_grad_scaler)

    trainer = object.__new__(BaseTrainer)
    trainer.device = SimpleNamespace(type="npu")
    trainer.amp = True

    assert isinstance(trainer._get_grad_scaler(), DummyScaler)
    assert calls == [("npu", True), ("cuda", False)]
    assert trainer.amp is False


def test_trainer_detects_npu_oom():
    """Test trainer recognizes NPU OOM errors without relying on CUDA exception types."""
    trainer = object.__new__(BaseTrainer)
    trainer.device = SimpleNamespace(type="npu")

    assert trainer._is_oom_error(RuntimeError("NPU out of memory"))
    assert trainer._is_oom_error(RuntimeError("ACL OOM while allocating tensor"))
    assert not trainer._is_oom_error(RuntimeError("NPU internal compiler error"))
    assert not trainer._is_oom_error(RuntimeError("NPU compiler boom"))


def test_autobackend_rejects_unsupported_npu_backend(monkeypatch):
    """Test third-party backends fail clearly when explicitly requested on NPU."""
    from ultralytics.nn.autobackend import AutoBackend

    class DummyBackend:
        def __init__(self, _model, device, fp16):
            self.device = device
            self.fp16 = fp16
            self.names = {0: "class0"}
            self.task = "detect"
            self.stride = 32

    monkeypatch.setattr(AutoBackend, "_model_type", staticmethod(lambda *_args, **_kwargs: "onnx"))
    monkeypatch.setattr(AutoBackend, "_BACKEND_MAP", {"onnx": DummyBackend})

    with pytest.raises(ValueError, match="does not support Ascend NPU"):
        AutoBackend("model.onnx", device=SimpleNamespace(type="npu", index=0))


def test_collect_system_info_reports_npu(monkeypatch):
    """Test system info includes Ascend NPU fields when torch.npu is available."""
    from ultralytics.utils import checks

    monkeypatch.setattr(checks, "check_yolo", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            get_device_name=lambda index=0: "Ascend 910B",
        ),
        raising=False,
    )
    monkeypatch.setattr(checks.metadata, "version", lambda name: "2.5.1" if name == "torch_npu" else "0.0.0")
    monkeypatch.setattr(checks, "parse_requirements", lambda package: [])

    info = checks.collect_system_info()

    assert info["NPU"] == "Ascend 910B"
    assert info["NPU count"] == 1
    assert info["torch_npu"] == "2.5.1"


def test_collect_system_info_imports_torch_npu_before_checking_npu(monkeypatch):
    """Test system info can report NPU in a fresh process where importing torch_npu attaches torch.npu."""
    import builtins

    from ultralytics.utils import checks

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "torch_npu":
            monkeypatch.setattr(
                torch,
                "npu",
                SimpleNamespace(
                    is_available=lambda: True,
                    device_count=lambda: 1,
                    get_device_name=lambda index=0: "Ascend 910B",
                ),
                raising=False,
            )
            return SimpleNamespace(__version__="2.5.1")
        return real_import(name, *args, **kwargs)

    monkeypatch.delattr(torch, "npu", raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(checks, "check_yolo", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(checks.metadata, "version", lambda name: "2.5.1" if name == "torch_npu" else "0.0.0")
    monkeypatch.setattr(checks, "parse_requirements", lambda package: [])

    info = checks.collect_system_info()

    assert info["NPU"] == "Ascend 910B"
    assert info["NPU count"] == 1


def test_collect_system_info_ignores_broken_torch_npu_import(monkeypatch):
    """Test system info does not fail CPU/CUDA users when torch_npu import is broken."""
    from ultralytics.utils import checks

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "torch_npu":
            raise RuntimeError("broken native extension")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(checks, "check_yolo", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.delattr(torch, "npu", raising=False)
    monkeypatch.setattr(checks, "parse_requirements", lambda package: [])

    info = checks.collect_system_info()

    assert info["NPU"] is None
    assert info["NPU count"] is None
    assert info["torch_npu"] is None
