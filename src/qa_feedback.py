"""Store human preferences and apply them to a validated task graph."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING

from src.models import CONTENT_LIMIT

if TYPE_CHECKING:
    from src.task_dispatcher import Stage


EARLY = "early"
STANDARD = "standard"
QA_STRATEGIES = (EARLY, STANDARD)
_directory_lock = Lock()

_VOTES = """
    CREATE TABLE IF NOT EXISTS qa_votes (
        room_id TEXT NOT NULL,
        human_id TEXT NOT NULL,
        request_id TEXT NOT NULL,
        request_created_at TEXT NOT NULL,
        skill_id TEXT NOT NULL,
        choice TEXT NOT NULL CHECK (choice IN ('early', 'standard')),
        PRIMARY KEY (room_id, human_id, request_id, request_created_at)
    )
"""


@dataclass(frozen=True)
class QAPreference:
    early_votes: int = 0
    standard_votes: int = 0

    @property
    def strategy(self) -> str:
        return EARLY if self.early_votes > self.standard_votes else STANDARD


def _database_path() -> Path:
    from src.session import store

    return store.data_root() / "_dispatch" / "qa_feedback.sqlite3"


def record_feedback(
    room_id: str, human_id: str, skill_id: str, request_id: str, request_created_at: str, choice: str,
) -> None:
    """Save one preference for a validated, finished request. Later feedback replaces it."""
    if choice not in QA_STRATEGIES:
        raise ValueError("Choose early or standard for QA timing")
    identity = (room_id, human_id, request_id, request_created_at, skill_id)
    if any(not isinstance(part, str) or not part.strip() for part in identity):
        raise ValueError("QA feedback requires the original request ID and timestamp, room, requester, and skill")

    path = _database_path()
    with _directory_lock:
        path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as database, database:
        database.execute(_VOTES)
        written = database.execute(
            """INSERT INTO qa_votes VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT (room_id, human_id, request_id, request_created_at)
               DO UPDATE SET choice = excluded.choice WHERE qa_votes.skill_id = excluded.skill_id""",
            (*identity, choice),
        )
        if written.rowcount == 0:
            raise ValueError("This delivery already has feedback for a different skill")


def preference_for(room_id: str, human_id: str, skill_id: str) -> QAPreference:
    """Use the majority preference for this requester, room, and skill."""
    path = _database_path()
    if not path.is_file():
        return QAPreference()
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as database:
        initialized = database.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'qa_votes'",
        ).fetchone()
        if initialized is None:
            return QAPreference()
        early, standard = database.execute(
            """SELECT SUM(choice = ?), SUM(choice = ?) FROM qa_votes
               WHERE room_id = ? AND human_id = ? AND skill_id = ?""",
            (EARLY, STANDARD, room_id, human_id, skill_id),
        ).fetchone()
    return QAPreference(early or 0, standard or 0)


def plan_qa_timing(stages: tuple[Stage, ...], strategy: str) -> tuple[tuple[Stage, ...], bool, str | None]:
    """Choose the first eligible reviewer and optionally schedule a checklist."""
    by_id = {stage.id: stage for stage in stages}
    for review in stages:
        if review.kind != "review" or review.revises is None:
            continue
        target = by_id[review.revises]
        if review.assignee == target.assignee or _reviewer_already_precedes(target, review, by_id):
            continue
        if strategy == STANDARD:
            return stages, True, None

        stage_id = "qa_precheck"
        suffix = 1
        while stage_id in by_id:
            suffix += 1
            stage_id = f"qa_precheck_{suffix}"
        instruction = (
            "Define the acceptance checks and edge cases for the planned implementation. "
            "Return a short checklist for the implementer. Planned work: "
        )
        precheck = replace(
            review, id=stage_id, goal=instruction + target.goal[:CONTENT_LIMIT - len(instruction)],
            kind="work", depends_on=target.depends_on, revises=None, reuse_delivery=False,
        )
        updated_target = replace(target, depends_on=target.depends_on + (stage_id,))
        position = stages.index(target)
        updated = (*stages[:position], precheck, updated_target, *stages[position + 1:])
        return updated, True, stage_id
    return stages, False, None


def _reviewer_already_precedes(target: Stage, review: Stage, by_id: dict[str, Stage]) -> bool:
    pending = list(target.depends_on)
    visited = set()
    while pending:
        key = pending.pop()
        if key in visited:
            continue
        visited.add(key)
        earlier = by_id[key]
        if earlier.kind == "work" and earlier.assignee == review.assignee:
            return True
        pending.extend(earlier.depends_on)
    return False
