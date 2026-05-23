from experiments.config_loader import load_baselines_registry


def test_b16_has_hypotheses():
    reg = load_baselines_registry()
    assert "B16" in reg
    ids = reg["B16"].get("hypothesis_ids", [])
    assert "H1a" in ids
    assert "P1" in ids


def test_all_baselines_registered():
    reg = load_baselines_registry()
    for i in range(1, 19):
        assert f"B{i}" in reg
