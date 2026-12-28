"""Entry point: `cutplan-engine <command>`.

Reads one JSON request from stdin and writes one JSON response to stdout.
Logs go to stderr. The process always answers with JSON (status "error" on
bad input) and exits non-zero only if it crashes (plan D22, D26).
"""

from __future__ import annotations

import json
import platform
import sys
from collections.abc import Callable
from importlib import metadata
from typing import Any

from pydantic import BaseModel, ValidationError

from . import __version__, cut_order, estimator, roll_alloc
from .contracts import (
    AllocateRollsRequest,
    AllocateRollsResponse,
    Estimate,
    EstimateMarkersRequest,
    EstimateMarkersResponse,
    HistoryMarker,
    ModelInfo,
    SolveCutOrderRequest,
    SolveCutOrderResponse,
    SolverInfo,
    VersionResponse,
)


def _ortools_version() -> str | None:
    try:
        return metadata.version("ortools")
    except metadata.PackageNotFoundError:
        return None


def solve_cut_order(req: SolveCutOrderRequest) -> SolveCutOrderResponse:
    o = req.options
    r = cut_order.solve(
        req.order, req.markers, req.rules, o.time_limit_s, o.seed, o.workers or 1, hint=req.hint
    )
    return SolveCutOrderResponse(
        request_id=req.request_id,
        status=r.status,
        message=r.message,
        lays=r.lays,
        solver=SolverInfo(
            name="cp-sat",
            version=_ortools_version() or "unknown",
            status=r.solver_status,
            objective=r.objective,
            best_bound=r.best_bound,
            wall_time_s=round(r.wall_time_s, 3),
        ),
    )


def allocate_rolls(req: AllocateRollsRequest) -> AllocateRollsResponse:
    o = req.options
    r = roll_alloc.solve(
        req.lays, req.rolls, req.rules, o.time_limit_s, o.seed, o.workers or 1, hint=req.hint
    )
    return AllocateRollsResponse(
        request_id=req.request_id,
        status=r.status,
        message=r.message,
        allocations=r.allocations,
        solver=SolverInfo(
            name="cp-sat",
            version=_ortools_version() or "unknown",
            status=r.solver_status,
            objective=r.objective,
            best_bound=r.best_bound,
            wall_time_s=round(r.wall_time_s, 3),
        ),
    )


def estimate_markers(req: EstimateMarkersRequest) -> EstimateMarkersResponse:
    def of(markers: list[HistoryMarker]) -> list[estimator.Marker]:
        return [
            estimator.Marker(ratio=h.ratio, width_mm=h.width_mm, length_mm=h.length_mm)
            for h in markers
        ]

    history = of(req.history)
    try:
        if req.similar:
            model = estimator.fit_similar(history, [of(s.markers) for s in req.similar])
        else:
            model = estimator.fit(history)
    except estimator.EstimatorError as e:
        return EstimateMarkersResponse(
            request_id=req.request_id,
            status="error",
            message=str(e),
            estimates=[],
            model=ModelInfo(name=estimator.MODEL_NAME, n_train=len(history)),
        )
    known = [q for q in req.queries if not set(q.ratio) - set(model.sizes)]
    teaches = dict(
        zip(
            (q.query_id for q in known),
            model.teaches([q.ratio for q in known]) if known else [],
            strict=True,
        )
    )
    estimates: list[Estimate] = []
    unseen: set[str] = set()
    skipped = 0
    for q in req.queries:
        missing = set(q.ratio) - set(model.sizes)
        if missing:
            unseen |= missing
            skipped += 1
            continue
        p = model.predict(q.ratio, q.width_mm)
        estimates.append(
            Estimate(
                query_id=q.query_id,
                length_mm=p.length_mm,
                lower_mm=p.lower_mm,
                upper_mm=p.upper_mm,
                teaches=round(teaches[q.query_id], 4),
            )
        )
    message = ""
    if skipped:
        message = (
            f"skipped {skipped} queries with sizes not in history: {', '.join(sorted(unseen))}"
        )
    return EstimateMarkersResponse(
        request_id=req.request_id,
        status="ok" if estimates else "error",
        message=message or ("no estimates" if not estimates else ""),
        estimates=estimates,
        model=ModelInfo(
            name=estimator.MODEL_NAME,
            n_train=model.n_train,
            mae_mm=model.mae_mm,
            similar_styles=model.lenders or None,
        ),
    )


# command name -> (request model, handler, response model used for errors)
HANDLERS: dict[str, tuple[type[BaseModel], Callable[[Any], BaseModel], type[BaseModel]]] = {
    "solve_cut_order": (SolveCutOrderRequest, solve_cut_order, SolveCutOrderResponse),
    "allocate_rolls": (AllocateRollsRequest, allocate_rolls, AllocateRollsResponse),
    "estimate_markers": (EstimateMarkersRequest, estimate_markers, EstimateMarkersResponse),
}

_EMPTY_LIST_FIELD = {
    SolveCutOrderResponse: "lays",
    AllocateRollsResponse: "allocations",
    EstimateMarkersResponse: "estimates",
}


def version() -> VersionResponse:
    return VersionResponse(
        engine_version=__version__,
        python_version=platform.python_version(),
        ortools_version=_ortools_version(),
        commands=["version", *HANDLERS],
    )


def _error(resp_model: type[BaseModel], request_id: str, message: str) -> BaseModel:
    fields: dict[str, Any] = {
        "request_id": request_id,
        "status": "error",
        "message": message,
        _EMPTY_LIST_FIELD[resp_model]: [],
    }
    return resp_model(**fields)


def run(command: str, raw: str) -> tuple[str, int]:
    """Handle one command. Returns (json output, exit code)."""
    if command == "version":
        return version().model_dump_json(exclude_none=False), 0
    if command not in HANDLERS:
        msg = f"unknown command {command!r}; known: version, {', '.join(HANDLERS)}"
        return json.dumps({"contract_version": "1", "status": "error", "message": msg}), 2

    req_model, handler, resp_model = HANDLERS[command]
    request_id = ""
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            request_id = str(data.get("request_id", ""))
        req = req_model.model_validate(data)
    except json.JSONDecodeError as e:
        return _error(resp_model, request_id, f"request is not valid JSON: {e}").model_dump_json(
            exclude_none=True
        ), 0
    except ValidationError as e:
        return _error(resp_model, request_id, f"invalid request: {e}").model_dump_json(
            exclude_none=True
        ), 0

    resp = handler(req)
    return resp.model_dump_json(exclude_none=True), 0


def main() -> None:
    if len(sys.argv) != 2:
        print("usage: cutplan-engine <command>  (request JSON on stdin)", file=sys.stderr)
        sys.exit(2)
    command = sys.argv[1]
    raw = "" if command == "version" else sys.stdin.read()
    out, code = run(command, raw)
    sys.stdout.write(out + "\n")
    sys.stdout.flush()
    sys.exit(code)


if __name__ == "__main__":
    main()
