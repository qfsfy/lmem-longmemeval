"""Keep both the successful resolution and the negative controls in the probe."""

import pytest

from scripts.benchmark_numbered_followups import measure


@pytest.mark.parametrize("language", ["zh", "en"])
@pytest.mark.parametrize("merged", [False, True])
@pytest.mark.parametrize("offset", [0, 1, 2])
def test_probe_requires_a_dated_dependency_and_rejects_invalid_choices(language, merged, offset):
    counts = measure(language, index=offset, action=2, offset=offset, merged=merged)
    assert counts == {"total": 3, "positive": 1, "negative": 2, "linked_day": 1, "wrong": 0}
