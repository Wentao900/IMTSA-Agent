from experiments.agents.reflector import Reflector, ReflectorConfig, TriggerKind


def test_event_triggered():
    r = Reflector(ReflectorConfig(mode="event_triggered"))
    t = r.should_reflect(
        day_index=1,
        is_event=True,
        forecast_error=0.0,
        r_net=0.0,
        error_threshold=1.0,
        r_net_threshold=-1.0,
    )
    assert TriggerKind.EVENT in t


def test_test_split_frozen():
    r = Reflector(ReflectorConfig(mode="event_triggered"))
    r.freeze_for_test()
    r.update([TriggerKind.EVENT], split="val", tool_mse={"a": 0.1})
    n = len(r.state.updates)
    r.update([TriggerKind.EVENT], split="test", tool_mse={"a": 0.2})
    assert len(r.state.updates) == n
