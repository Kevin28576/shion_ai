from aurora.utils.config import load_config


def test_load_config():
    cfg = load_config("configs/base.yaml")
    assert "project" in cfg
    assert "model" in cfg
