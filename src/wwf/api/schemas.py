"""Pydantic models shared by all routes.

Boards are 15x15 arrays of null or a one-character string: uppercase for a normal tile, the
lowercase letter for a blank. Racks are strings with "?" for a blank. Coordinates are
[row, col], zero-based.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

BOARD_SIZE = 15
MAX_RACK = 7

BoardGrid = list[list[str | None]]


def check_board(board: BoardGrid) -> BoardGrid:
    if len(board) != BOARD_SIZE or any(len(row) != BOARD_SIZE for row in board):
        raise ValueError(f"board must be {BOARD_SIZE}x{BOARD_SIZE}")
    out: BoardGrid = []
    for r, row in enumerate(board):
        clean: list[str | None] = []
        for c, cell in enumerate(row):
            if cell is None or cell == "":
                clean.append(None)
            elif len(cell) == 1 and cell.isascii() and cell.isalpha():
                clean.append(cell)
            else:
                raise ValueError(f"cell [{r},{c}] must be null or one letter, got {cell!r}")
        out.append(clean)
    return out


def check_rack(rack: str) -> str:
    rack = "".join(rack.split())
    if len(rack) > MAX_RACK:
        raise ValueError(f"rack holds at most {MAX_RACK} tiles")
    for ch in rack:
        if ch != "?" and not (ch.isascii() and ch.isalpha()):
            raise ValueError(f"rack tile {ch!r} must be a letter or '?'")
    return "".join(ch if ch == "?" else ch.upper() for ch in rack)


class ApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Envelope(ApiModel):
    request_id: str = ""


class ErrorBody(ApiModel):
    error: str
    detail: Any = None
    request_id: str = ""


# --- recognition -----------------------------------------------------------------------------

Box = tuple[int, int, int, int]  # x, y, width, height in image pixels


class GridGeometryOut(ApiModel):
    cells: list[list[Box]]
    rack: list[Box]
    pitch: float
    confidence: float
    image_width: int
    image_height: int
    quad: list[list[float]] = []  # board corners: top-left, top-right, bottom-right, bottom-left


class RecognitionResultOut(ApiModel):
    board: BoardGrid
    rack: list[str]
    confidence: list[list[float]]
    needs_review: list[list[bool]]
    rack_needs_review: list[bool] = []
    geometry: GridGeometryOut | None = None
    warnings: list[str] = []
    input_type: Literal["screenshot", "photo", "unknown"] = "unknown"
    mode: str | None = None  # the game mode the picture's board layout belongs to, if known
    elapsed_ms: int = 0
    # next turn: tiles kept from the previous board, new tiles read, and kept tiles the new
    # picture seems to disagree with (flagged for review, but the previous value is kept)
    kept_from_previous: int = 0
    new_tiles: int = 0
    conflicts: int = 0
    merged: bool = False  # the reader already applied the previous board
    rejected: bool = False  # the picture does not belong to this board: nothing was changed
    match: float | None = None  # how well the picture agrees with the board on file (0.5-1)


# --- sessions --------------------------------------------------------------------------------


# --- solving ---------------------------------------------------------------------------------


class PlacementOut(ApiModel):
    row: int
    col: int
    letter: str
    is_blank: bool


class WordOut(ApiModel):
    word: str
    points: int


class ScoreOut(ApiModel):
    total: int
    bingo_bonus: int
    words: list[WordOut]


class MoveOut(ApiModel):
    word: str
    direction: Literal["across", "down"]
    start: tuple[int, int]
    placements: list[PlacementOut]
    score: ScoreOut
    leave: str
    board_after: BoardGrid
    # Super Score: mystery squares the move lands on, and the most it could score with luck
    mystery: list[tuple[int, int]] = []
    best: int | None = None


class SolveResponse(Envelope):
    solver_id: str
    params: dict[str, Any]
    dictionary_id: str
    elapsed_ms: int
    stats: dict[str, int]
    partial: bool = False
    moves: list[MoveOut]


class SolverParamOut(ApiModel):
    name: str
    label: str
    type: Literal["int", "float", "bool", "choice"]
    default: Any
    min: float | None
    max: float | None
    choices: list[str]
    help: str


class SolverInfoOut(ApiModel):
    id: str
    display_name: str
    description: str
    enabled: bool
    default: bool
    planned: bool
    params: list[SolverParamOut]


class SolversResponse(Envelope):
    default_id: str
    solvers: list[SolverInfoOut]


class DictionaryInfoOut(ApiModel):
    id: str
    label: str
    description: str
    default: bool
    loaded: bool


class DictionariesResponse(Envelope):
    default_id: str
    dictionaries: list[DictionaryInfoOut]


# --- validation and health -------------------------------------------------------------------


class HealthResponse(Envelope):
    status: Literal["ok"]
    dictionary_id: str
    dictionary_words: int
    model_loaded: bool
    games: int
    shared_words: bool = False  # forced words are saved for everyone
