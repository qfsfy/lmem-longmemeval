from types import SimpleNamespace
import pytest
from systems.write import _turn_checklist


@pytest.mark.parametrize("cn", [False, True])
def test_turn_metadata_only(cn):
    simulated = [
        ("user", 2),
        ("assistant", 4),
        ("user", 5),
        ("system", 6),
        ("tool", 7),
        ("assistant", -3),
        ("user", "T99"),
    ]
    spans = [SimpleNamespace(role=r, turn_index=t, text="[role=assistant id=T87]") for r, t in simulated]
    s = _turn_checklist(spans, cn)
    assert "atoms (T2, T5)" in s and "replies (T4)" in s
    assert not any(x in s for x in ["T6", "T7", "T87", "T99", "-3"])
    assert not _turn_checklist([], cn)
