import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np


def _load_metric_utils():
    """Load the real module without initializing the CUDA runtime in unit tests."""
    torch = types.ModuleType("torch")
    torch.Tensor = object

    verl = types.ModuleType("verl")
    verl.DataProto = object
    import_utils = types.ModuleType("verl.utils.import_utils")
    import_utils.deprecated = lambda *_args, **_kwargs: lambda func: func

    module_path = Path(__file__).with_name("metric_utils.py")
    spec = importlib.util.spec_from_file_location("metric_utils_under_test", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    with patch.dict(sys.modules, {
        "torch": torch,
        "verl": verl,
        "verl.utils": types.ModuleType("verl.utils"),
        "verl.utils.torch_functional": types.ModuleType("verl.utils.torch_functional"),
        "verl.utils.import_utils": import_utils,
    }):
        spec.loader.exec_module(module)
    return module


def test_validation_metrics_skip_mapping_reward_extras():
    """Validation aggregation must not average structured reward metadata."""
    result = _load_metric_utils().process_validation_metrics(
        np.asarray(["metric"]),
        ["sample-1"],
        {
            "reward": [2.0],
            "accuracy_reward": [1.0],
            "reward_extra_item": [{"question_type": "height"}],
        },
    )

    assert result["metric"]["reward"]["mean@1"] == 2.0
    assert "reward_extra_item" not in result["metric"]


def test_metric_loader_restores_existing_runtime_modules():
    names = ("torch", "verl", "verl.utils", "verl.utils.torch_functional", "verl.utils.import_utils")
    before = {name: sys.modules.get(name) for name in names}
    _load_metric_utils()
    for name in names:
        assert sys.modules.get(name) is before[name], f"isolated metric test replaced {name}"
