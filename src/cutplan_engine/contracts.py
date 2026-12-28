"""Pydantic models for the Go-Python contract (contracts/*.schema.json).

These must stay in step with the JSON Schema files. tests/test_contracts.py
checks every fixture against both the schemas and these models.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

CONTRACT_VERSION: Literal["1"] = "1"

Status = Literal["ok", "infeasible", "timeout", "error"]
PosInt = Annotated[int, Field(ge=1)]
NonNegInt = Annotated[int, Field(ge=0)]
Ratio = dict[str, PosInt]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Options(Strict):
    time_limit_s: Annotated[float, Field(gt=0)]
    seed: NonNegInt
    workers: PosInt | None = None


class SolverInfo(Strict):
    name: str
    version: str
    status: Literal["optimal", "feasible", "unknown"]
    objective: float | None = None
    best_bound: float | None = None
    wall_time_s: Annotated[float, Field(ge=0)]


# --- solve_cut_order -------------------------------------------------------


class WidthLimit(Strict):
    # Markers at least this wide share the fabric of the rolls that are.
    min_width_mm: PosInt
    available_mm: NonNegInt


class ColourQty(Strict):
    colour: Annotated[str, Field(min_length=1)]
    size_qty: dict[str, NonNegInt] = Field(min_length=1)
    available_fabric_mm: NonNegInt | None = None
    width_limits: list[WidthLimit] = []


class OrderIn(Strict):
    order_id: Annotated[str, Field(min_length=1)]
    colours: list[ColourQty] = Field(min_length=1)
    over_pct: Annotated[float, Field(ge=0, le=100)]
    under_pct: Annotated[float, Field(ge=0, le=100)]


class MarkerIn(Strict):
    marker_id: Annotated[str, Field(min_length=1)]
    ratio: Ratio = Field(min_length=1)
    length_mm: PosInt
    width_mm: PosInt


class CutOrderRules(Strict):
    max_lay_length_mm: PosInt
    max_plies: PosInt
    min_plies: PosInt = 1
    end_loss_per_ply_mm: NonNegInt
    lay_setup_cost_mm: NonNegInt
    marker_cost_mm: NonNegInt
    max_markers_per_colour: PosInt | None = None
    allow_colour_mix_in_lay: bool = False
    # For each colour in a shared lay after the first.
    colour_change_cost_mm: NonNegInt = 0


class HintLay(Strict):
    colour: Annotated[str, Field(min_length=1)]
    marker_id: Annotated[str, Field(min_length=1)]
    plies: PosInt


class SolveCutOrderRequest(Strict):
    contract_version: Literal["1"]
    request_id: Annotated[str, Field(min_length=1)]
    order: OrderIn
    markers: list[MarkerIn] = Field(min_length=1)
    rules: CutOrderRules
    options: Options
    hint: list[HintLay] | None = None


class LayOut(Strict):
    lay_id: Annotated[str, Field(min_length=1)]
    colour: Annotated[str, Field(min_length=1)]
    marker_id: Annotated[str, Field(min_length=1)]
    plies: PosInt
    # Lays with the same stack_id are spread on top of each other and cut
    # together: same marker, another colour. None: a lay of its own.
    stack_id: Annotated[str, Field(min_length=1)] | None = None


class SolveCutOrderResponse(Strict):
    contract_version: Literal["1"] = CONTRACT_VERSION
    request_id: str
    status: Status
    message: str
    lays: list[LayOut]
    solver: SolverInfo | None = None


# --- allocate_rolls --------------------------------------------------------


class LayIn(Strict):
    lay_id: Annotated[str, Field(min_length=1)]
    colour: Annotated[str, Field(min_length=1)]
    marker_id: Annotated[str, Field(min_length=1)]
    plies: PosInt
    ply_length_mm: PosInt
    width_mm: PosInt


class RollIn(Strict):
    roll_id: Annotated[str, Field(min_length=1)]
    colour: Annotated[str, Field(min_length=1)]
    shade_lot: Annotated[str, Field(min_length=1)]
    length_mm: PosInt
    usable_width_mm: PosInt
    leftover: bool = False  # from an earlier order: better used than kept


class AllocateRules(Strict):
    max_lays_per_roll: PosInt
    allow_shade_mix_in_lay: bool
    min_reusable_remnant_mm: NonNegInt


class Allocation(Strict):
    lay_id: Annotated[str, Field(min_length=1)]
    roll_id: Annotated[str, Field(min_length=1)]
    plies: PosInt


class AllocateRollsRequest(Strict):
    contract_version: Literal["1"]
    request_id: Annotated[str, Field(min_length=1)]
    lays: list[LayIn] = Field(min_length=1)
    rolls: list[RollIn] = Field(min_length=1)
    rules: AllocateRules
    options: Options
    hint: list[Allocation] | None = None


class AllocateRollsResponse(Strict):
    contract_version: Literal["1"] = CONTRACT_VERSION
    request_id: str
    status: Status
    message: str
    allocations: list[Allocation]
    solver: SolverInfo | None = None


# --- estimate_markers ------------------------------------------------------


class HistoryMarker(Strict):
    ratio: Ratio = Field(min_length=1)
    width_mm: PosInt
    length_mm: PosInt


class SimilarStyle(Strict):
    markers: list[HistoryMarker]


class MarkerQuery(Strict):
    query_id: Annotated[str, Field(min_length=1)]
    ratio: Ratio = Field(min_length=1)
    width_mm: PosInt


class EstimateMarkersRequest(Strict):
    contract_version: Literal["1"]
    request_id: Annotated[str, Field(min_length=1)]
    history: list[HistoryMarker]
    similar: list[SimilarStyle] | None = None
    queries: list[MarkerQuery] = Field(min_length=1)


class Estimate(Strict):
    query_id: Annotated[str, Field(min_length=1)]
    length_mm: PosInt
    lower_mm: NonNegInt
    upper_mm: PosInt
    teaches: Annotated[float, Field(ge=0, le=1)] | None = None


class ModelInfo(Strict):
    name: str
    n_train: NonNegInt
    mae_mm: Annotated[float, Field(ge=0)] | None = None
    similar_styles: NonNegInt | None = None


class EstimateMarkersResponse(Strict):
    contract_version: Literal["1"] = CONTRACT_VERSION
    request_id: str
    status: Status
    message: str
    estimates: list[Estimate]
    model: ModelInfo | None = None


# --- version ---------------------------------------------------------------


class VersionResponse(Strict):
    contract_version: Literal["1"] = CONTRACT_VERSION
    status: Literal["ok"] = "ok"
    engine_version: str
    python_version: str
    ortools_version: str | None
    commands: list[str]
