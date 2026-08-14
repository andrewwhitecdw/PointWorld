import pytest

from pointworld.checkpoint_contract import (
    LEGACY_MODEL_CONTRACT_DEFAULTS,
    _validate_model_contract,
)


def _base_contract():
    return {
        "ptv3_size": "small",
        "ptv3_patch_size": 4,
        "predictor_dim": 64,
        "max_scene_points": 1000,
        "max_robot_points": 500,
        "grid_size": 0.05,
        "depth_threshold": 5.0,
        "norm_stats_path": "/tmp/stats.pt",
    }


def test_error_message_omits_legacy_defaults():
    contract = _base_contract()
    del contract["predictor_dim"]
    with pytest.raises(RuntimeError, match=r"missing keys: \['predictor_dim'\]"):
        _validate_model_contract(contract, context="test")


def test_legacy_defaults_are_filled_without_error():
    result = _validate_model_contract(_base_contract(), context="legacy")
    for key, value in LEGACY_MODEL_CONTRACT_DEFAULTS.items():
        assert result[key] == value
