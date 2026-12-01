"""The mission spec: the typed contract between the intent layer and the planner.

Whatever produces a spec (a language model, the rule parser, a JSON file, the
dashboard) it passes through `validate_spec` before anything is planned. A spec
that names a zone, task type or unit that does not exist is rejected with a
readable reason; it is never passed on to fail somewhere downstream.
"""
from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

from .domain import DRONE_DEFS, TASK_CAP, ZONES

MAX_TASKS = 24


@dataclass(frozen=True)
class SpecContext:
    """What exists in the world a spec is checked against."""
    task_types: tuple[str, ...]
    zones: tuple[str, ...]
    units: tuple[str, ...]


def context_for(zones: Iterable[str], units: Iterable[str]) -> SpecContext:
    return SpecContext(tuple(TASK_CAP), tuple(zones), tuple(units))


# the built-in scenario; a staging area is somewhere units wait, not somewhere to send a task
DEFAULT_CONTEXT = context_for(
    zones=(z.id for z in ZONES.values() if z.kind != "staging"),
    units=(d[0] for d in DRONE_DEFS),
)


class SpecError(ValueError):
    """A spec failed validation. `problems` holds one readable line per defect."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("; ".join(problems))


def _ctx(info: ValidationInfo) -> SpecContext:
    return (info.context or {}).get("spec_context", DEFAULT_CONTEXT)


def _one_of(kind: str, value: str, allowed: tuple[str, ...]) -> str:
    if value not in allowed:
        raise ValueError(f"unknown {kind} {value!r} (valid: {', '.join(allowed)})")
    return value


class TaskSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    type: str
    zone: str

    @field_validator("type")
    @classmethod
    def _known_type(cls, v: str, info: ValidationInfo) -> str:
        return _one_of("task type", v, _ctx(info).task_types)

    @field_validator("zone")
    @classmethod
    def _known_zone(cls, v: str, info: ValidationInfo) -> str:
        return _one_of("zone", v, _ctx(info).zones)


class MissionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    tasks: tuple[TaskSpec, ...] = Field(min_length=1, max_length=MAX_TASKS)
    standby: tuple[str, ...] = ()

    @field_validator("standby")
    @classmethod
    def _known_units(cls, v: tuple[str, ...], info: ValidationInfo) -> tuple[str, ...]:
        for unit in v:
            _one_of("unit", unit, _ctx(info).units)
        if len(set(v)) != len(v):
            raise ValueError("a unit is listed on standby more than once")
        return v

    @model_validator(mode="after")
    def _coherent(self, info: ValidationInfo) -> MissionSpec:
        seen: set[tuple[str, str]] = set()
        for t in self.tasks:
            if (t.type, t.zone) in seen:
                raise ValueError(f"duplicate task: {t.type} at {t.zone}")
            seen.add((t.type, t.zone))
        if set(self.standby) >= set(_ctx(info).units):
            raise ValueError("every unit is on standby, so nothing could be assigned")
        return self


def validate_spec(obj: object, context: SpecContext = DEFAULT_CONTEXT) -> MissionSpec:
    """Return a validated MissionSpec or raise SpecError. Accepts a MissionSpec,
    a dict, or a JSON string; an existing MissionSpec is re-checked, because the
    world it is being used in may differ from the one it was built for."""
    if isinstance(obj, MissionSpec):
        obj = obj.model_dump()
    if isinstance(obj, (str, bytes)):
        try:
            obj = json.loads(obj)
        except json.JSONDecodeError as e:
            raise SpecError([f"not valid JSON: {e.msg} at position {e.pos}"]) from e
    try:
        return MissionSpec.model_validate(obj, context={"spec_context": context})
    except ValidationError as e:
        errors = e.errors()
        # when a task entry is itself invalid, pydantic also reports the list as too
        # short; that second message is noise next to the real one
        bad_entry = any(len(err["loc"]) > 1 and err["loc"][0] == "tasks" for err in errors)
        problems = []
        for err in errors:
            if bad_entry and err["loc"] == ("tasks",) and err["type"] == "too_short":
                continue
            where = ".".join(str(p) for p in err["loc"])
            msg = err["msg"].removeprefix("Value error, ")
            problems.append(f"{where}: {msg}" if where else msg)
        raise SpecError(problems) from e


def tool_input_schema(context: SpecContext = DEFAULT_CONTEXT) -> dict:
    """JSON Schema for the spec, written for strict tool use: closed objects and
    enums only, so a model's tool call cannot name anything that is not in the
    world. Rules a schema cannot express (duplicates, an all-standby fleet) are
    still enforced by `validate_spec` on the result."""
    return {
        "type": "object",
        "properties": {
            "tasks": {
                "type": "array",
                "minItems": 1,
                "description": "One entry per task. Never repeat the same type at the same zone.",
                "items": {
                    "type": "object",
                    "properties": {
                        "type": {"type": "string", "enum": list(context.task_types)},
                        "zone": {"type": "string", "enum": list(context.zones)},
                    },
                    "required": ["type", "zone"],
                    "additionalProperties": False,
                },
            },
            "standby": {
                "type": "array",
                "description": "Units to hold in reserve. Empty unless the command asks for a reserve.",
                "items": {"type": "string", "enum": list(context.units)},
            },
        },
        "required": ["tasks", "standby"],
        "additionalProperties": False,
    }


DEFAULT_SPEC = validate_spec({
    "tasks": [
        {"type": "sweep", "zone": "BLK-1"},
        {"type": "sweep", "zone": "BLK-2"},
        {"type": "sweep", "zone": "BLK-3"},
        {"type": "sweep", "zone": "BLK-4"},
        {"type": "thermal", "zone": "COLLAPSE"},
        {"type": "map", "zone": "CORRIDOR"},
    ],
    "standby": ["DELTA"],
})
