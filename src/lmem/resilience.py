"""Shared resilience defaults and validation for JSON and legacy environment input."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Annotated, Mapping

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ResilienceDocument(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False,
                              str_strip_whitespace=True)

    llm_timeout_s: Annotated[float, Field(gt=0, le=600)] = 15.0
    operation_timeout_s: Annotated[float, Field(gt=0, le=600)] = 30.0
    llm_cooldown_s: Annotated[float, Field(ge=0, le=86400)] = 300.0
    embedding_timeout_s: Annotated[float, Field(gt=0, le=600)] = 15.0
    embedding_cooldown_s: Annotated[float, Field(ge=0, le=86400)] = 30.0
    index_wait_s: Annotated[float, Field(ge=0, le=600)] = 2.0
    index_retry_min_s: Annotated[float, Field(gt=0, le=86400)] = 5.0
    index_retry_max_s: Annotated[float, Field(gt=0, le=86400)] = 60.0

    @model_validator(mode="after")
    def ordered_retry(self):
        if self.index_retry_max_s < self.index_retry_min_s:
            raise ValueError("index_retry_max_s must be at least index_retry_min_s")
        return self


def resilience_from_environment(values: Mapping) -> ResilienceDocument:
    """Validate an entire explicit section; callers choose how to report invalid input."""
    updates = {}
    for name in ResilienceDocument.model_fields:
        value = values.get("LMEM_" + name.upper())
        if isinstance(value, str) and value.strip():
            updates[name] = float(value.strip())
    return ResilienceDocument.model_validate(updates)


_DEFAULTS = ResilienceDocument()


@dataclass(frozen=True)
class ResilienceConfig:
    llm_timeout_s: float = _DEFAULTS.llm_timeout_s
    operation_timeout_s: float = _DEFAULTS.operation_timeout_s
    llm_cooldown_s: float = _DEFAULTS.llm_cooldown_s
    embedding_timeout_s: float = _DEFAULTS.embedding_timeout_s
    embedding_cooldown_s: float = _DEFAULTS.embedding_cooldown_s
    index_wait_s: float = _DEFAULTS.index_wait_s
    index_retry_min_s: float = _DEFAULTS.index_retry_min_s
    index_retry_max_s: float = _DEFAULTS.index_retry_max_s

    @classmethod
    def from_env(cls, env=None):
        try:
            document = resilience_from_environment(os.environ if env is None else env)
        except ValueError:
            # Match shared-settings migration: an invalid section uses safe defaults.
            return cls()
        return cls(**document.model_dump(mode="json"))
