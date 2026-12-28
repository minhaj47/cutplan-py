"""Contract tests (plan D24, T8): every fixture must validate against its JSON
Schema and parse with the Pydantic models; engine responses must validate
against the response schemas."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator
from pydantic import BaseModel
from referencing import Registry, Resource

from cutplan_engine import contracts as c
from cutplan_engine.__main__ import run

ROOT = Path(__file__).resolve().parents[2]
CONTRACTS = ROOT / "contracts"
FIXTURES = CONTRACTS / "fixtures"

MODELS: dict[tuple[str, str], type[BaseModel]] = {
    ("solve_cut_order", "request"): c.SolveCutOrderRequest,
    ("solve_cut_order", "response"): c.SolveCutOrderResponse,
    ("allocate_rolls", "request"): c.AllocateRollsRequest,
    ("allocate_rolls", "response"): c.AllocateRollsResponse,
    ("estimate_markers", "request"): c.EstimateMarkersRequest,
    ("estimate_markers", "response"): c.EstimateMarkersResponse,
    ("version", "response"): c.VersionResponse,
}


def _registry() -> Registry:  # type: ignore[type-arg]
    resources = []
    for p in CONTRACTS.glob("*.schema.json"):
        schema = json.loads(p.read_text())
        res = Resource.from_contents(schema)
        resources.append((schema["$id"], res))
        resources.append((p.name, res))
    return Registry().with_resources(resources)


REGISTRY = _registry()


def _validator(command: str, kind: str) -> Draft202012Validator:
    schema = json.loads((CONTRACTS / f"{command}.{kind}.schema.json").read_text())
    return Draft202012Validator(schema, registry=REGISTRY)


def _fixtures() -> list[tuple[str, str, Path]]:
    out = []
    for p in sorted(FIXTURES.glob("*/*.json")):
        command = p.parent.name
        kind = "request" if p.name.endswith(".request.json") else "response"
        out.append((command, kind, p))
    return out


@pytest.mark.parametrize(("command", "kind", "path"), _fixtures(), ids=lambda x: str(x))
def test_fixture_matches_schema_and_model(command: str, kind: str, path: Path) -> None:
    data = json.loads(path.read_text())
    errors = list(_validator(command, kind).iter_errors(data))
    assert not errors, [e.message for e in errors]
    MODELS[(command, kind)].model_validate(data)


def test_every_command_has_fixtures() -> None:
    seen = {(cmd, kind) for cmd, kind, _ in _fixtures()}
    assert seen == set(MODELS)


@pytest.mark.parametrize("command", ["solve_cut_order", "allocate_rolls"])
def test_solver_response_matches_schema(command: str) -> None:
    raw = (FIXTURES / command / "basic.request.json").read_text()
    out, code = run(command, raw)
    assert code == 0
    data: dict[str, Any] = json.loads(out)
    assert not list(_validator(command, "response").iter_errors(data))
    assert data["request_id"] == json.loads(raw)["request_id"]
    assert data["status"] == "ok"


def test_version_matches_schema() -> None:
    out, code = run("version", "")
    assert code == 0
    data = json.loads(out)
    assert not list(_validator("version", "response").iter_errors(data))
    assert "solve_cut_order" in data["commands"]


@pytest.mark.parametrize(
    "raw",
    ["not json", "[]", '{"contract_version": "1"}', '{"contract_version": "2", "request_id": "x"}'],
)
def test_bad_request_gives_schema_valid_error(raw: str) -> None:
    out, code = run("allocate_rolls", raw)
    assert code == 0
    data = json.loads(out)
    assert data["status"] == "error"
    assert not list(_validator("allocate_rolls", "response").iter_errors(data))


def test_unknown_command() -> None:
    out, code = run("frobnicate", "{}")
    assert code == 2
    assert json.loads(out)["status"] == "error"


def test_models_reject_unknown_fields() -> None:
    data = json.loads((FIXTURES / "allocate_rolls" / "basic.request.json").read_text())
    data["surprise"] = 1
    with pytest.raises(ValueError):
        c.AllocateRollsRequest.model_validate(data)


def test_estimate_markers_fixture_request() -> None:
    raw = (FIXTURES / "estimate_markers" / "basic.request.json").read_text()
    out, code = run("estimate_markers", raw)
    assert code == 0
    data = json.loads(out)
    assert not list(_validator("estimate_markers", "response").iter_errors(data))
    assert data["status"] == "ok", data["message"]
    est = data["estimates"][0]
    assert est["lower_mm"] <= est["length_mm"] <= est["upper_mm"]
