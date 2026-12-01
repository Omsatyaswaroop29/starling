"""The typed mission spec: what is accepted, what is rejected, and why."""
import json

import pytest

from starling.domain import default_fleet
from starling.planner import plan
from starling.spec import (
    DEFAULT_CONTEXT,
    DEFAULT_SPEC,
    MissionSpec,
    SpecError,
    context_for,
    tool_input_schema,
    validate_spec,
)

GOOD = {"tasks": [{"type": "sweep", "zone": "BLK-1"}, {"type": "thermal", "zone": "COLLAPSE"}],
        "standby": ["DELTA"]}


def _problems(obj, **kw):
    with pytest.raises(SpecError) as exc:
        validate_spec(obj, **kw)
    return exc.value.problems


def test_accepts_a_dict_a_json_string_and_an_existing_spec():
    spec = validate_spec(GOOD)
    assert isinstance(spec, MissionSpec)
    assert validate_spec(json.dumps(GOOD)) == spec
    assert validate_spec(spec) == spec
    assert validate_spec({"tasks": GOOD["tasks"]}).standby == (), "standby is optional"


@pytest.mark.parametrize("bad, expected", [
    ({"tasks": [{"type": "inspect", "zone": "BLK-1"}]}, "unknown task type 'inspect'"),
    ({"tasks": [{"type": "sweep", "zone": "BLK-9"}]}, "unknown zone 'BLK-9'"),
    ({"tasks": [{"type": "sweep", "zone": "STAGING"}]}, "unknown zone 'STAGING'"),
    ({"tasks": GOOD["tasks"], "standby": ["ZULU"]}, "unknown unit 'ZULU'"),
    ({"standby": ["DELTA"]}, "tasks: Field required"),
    ({"tasks": []}, "at least 1 item"),
    ({"tasks": GOOD["tasks"] + [GOOD["tasks"][0]]}, "duplicate task: sweep at BLK-1"),
    ({"tasks": GOOD["tasks"], "standby": ["DELTA", "DELTA"]}, "on standby more than once"),
    ({"tasks": GOOD["tasks"], "standby": ["ALPHA", "BRAVO", "CHARLIE", "DELTA"]}, "every unit is on standby"),
    ({"tasks": GOOD["tasks"], "priority": "high"}, "priority: Extra inputs are not permitted"),
    ({"tasks": [{"type": "sweep", "zone": "BLK-1", "unit": "ALPHA"}]}, "unit: Extra inputs"),
    ({"tasks": "sweep everything"}, "tasks:"),
    ("{not json", "not valid JSON"),
    (["sweep"], "valid dictionary"),
])
def test_rejects_with_a_readable_reason(bad, expected):
    problems = _problems(bad)
    assert any(expected in p for p in problems), problems


def test_error_names_the_offending_field_and_the_valid_choices():
    (problem,) = _problems({"tasks": [GOOD["tasks"][0], {"type": "sweep", "zone": "BLK-9"}]})
    assert problem.startswith("tasks.1.zone:")
    assert all(z in problem for z in DEFAULT_CONTEXT.zones)


def test_one_bad_entry_yields_one_problem_not_a_spurious_second_one():
    problems = _problems({"tasks": [{"type": "sweep", "zone": "BLK-9"}], "standby": ["ZULU"]})
    assert len(problems) == 2, problems
    assert problems[0].startswith("tasks.0.zone:") and problems[1].startswith("standby:")


def test_too_many_tasks_is_rejected():
    many = [{"type": t, "zone": z} for t in DEFAULT_CONTEXT.task_types for z in DEFAULT_CONTEXT.zones] * 2
    assert any("at most" in p for p in _problems({"tasks": many}))


def test_validation_is_against_the_world_in_use():
    depot = context_for(zones=["DOCK-A", "DOCK-B"], units=["U1", "U2"])
    spec = validate_spec({"tasks": [{"type": "map", "zone": "DOCK-A"}], "standby": ["U2"]}, depot)
    assert spec.tasks[0].zone == "DOCK-A"
    assert any("unknown zone 'DOCK-A'" in p for p in _problems(spec)), "not valid in the default world"
    assert any("unknown zone 'BLK-1'" in p for p in _problems(GOOD, context=depot))


def test_planner_refuses_an_invalid_spec_and_leaves_the_fleet_untouched():
    fleet = default_fleet()
    fleet[0].queue = ["sentinel"]
    with pytest.raises(SpecError):
        plan({"tasks": [{"type": "sweep", "zone": "BLK-9"}]}, fleet)
    assert fleet[0].queue == ["sentinel"], "nothing is planned from a spec that failed validation"


def test_planner_checks_standby_against_the_fleet_it_is_given():
    three = [d for d in default_fleet() if d.id != "DELTA"]
    with pytest.raises(SpecError, match="unknown unit 'DELTA'"):
        plan(DEFAULT_SPEC, three)


def _objects(schema):
    if isinstance(schema, dict):
        if schema.get("type") == "object":
            yield schema
        for v in schema.values():
            yield from _objects(v)
    elif isinstance(schema, list):
        for v in schema:
            yield from _objects(v)


def test_tool_schema_is_closed_and_uses_only_strict_mode_features():
    schema = tool_input_schema()
    objects = list(_objects(schema))
    assert len(objects) == 2
    for obj in objects:
        assert obj["additionalProperties"] is False
        assert sorted(obj["required"]) == sorted(obj["properties"]), "strict mode: every property required"
    text = json.dumps(schema)
    for unsupported in ("maxItems", "minLength", "maxLength", "minimum", "maximum", "pattern", "$ref"):
        assert unsupported not in text
    assert schema["properties"]["tasks"]["minItems"] == 1, "strict mode allows minItems of 0 or 1 only"


def test_tool_schema_and_validator_agree_on_what_exists():
    schema = tool_input_schema()
    item = schema["properties"]["tasks"]["items"]["properties"]
    assert tuple(item["type"]["enum"]) == DEFAULT_CONTEXT.task_types
    assert tuple(item["zone"]["enum"]) == DEFAULT_CONTEXT.zones
    assert tuple(schema["properties"]["standby"]["items"]["enum"]) == DEFAULT_CONTEXT.units
    for task_type in item["type"]["enum"]:
        for zone in item["zone"]["enum"]:
            validate_spec({"tasks": [{"type": task_type, "zone": zone}], "standby": []})
