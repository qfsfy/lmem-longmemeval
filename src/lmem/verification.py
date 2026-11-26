"""Answer-review policy shared by direct, runtime and Harness entry points."""

from typing import Literal

VerificationStrategy = Literal["legacy", "claims"]
DEFAULT_VERIFICATION_STRATEGY: VerificationStrategy = "legacy"


def validate_verification_strategy(value: str) -> VerificationStrategy:
    if value == "legacy" or value == "claims":
        return value
    raise ValueError(f"verification_strategy must be 'legacy' or 'claims', got {value!r}")
