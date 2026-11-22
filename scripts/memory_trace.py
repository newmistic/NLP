"""Record metadata for memory disclosure during an interactive CLI run."""
from contextlib import contextmanager
from datetime import datetime
import json
import logging
from pathlib import Path
from unittest.mock import patch

from src.materials import MaterialCache
from src.models import SHANGHAI

log = logging.getLogger(__name__)


@contextmanager
def trace_memory_access(path: Path):
    original = MaterialCache.fetch

    def observed(cache, ref, prompt):
        from src import orchestrator
        before = dict(cache.stats)
        outcome = "ok"
        try:
            return original(cache, ref, prompt)
        except Exception:
            outcome = "error"
            raise
        finally:
            # Recording must not change the task's success or failure.
            record = {
                "at": datetime.now(SHANGHAI).isoformat(), "agent_id": cache.agent_id,
                "room_id": cache.room_id, "task_id": cache.scope[2],
                "request_id": getattr(orchestrator._turn, "request_id", None),
                "kind": "memory" if ref.startswith("memory:") else "other",
                "status": outcome,
                "body_reads": cache.stats["body_reads"] - before["body_reads"],
                "reused": cache.stats["reused"] - before["reused"],
            }
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            except OSError:
                log.exception("Could not record memory access metadata")

    with patch.object(MaterialCache, "fetch", observed):
        yield


def access_summary(path: Path, room_id: str, request_id: str) -> dict:
    summary = {"requests": 0, "body_reads": 0, "reused": 0, "errors": 0}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return summary  # No material was fetched, so no journal was created.
    except (OSError, UnicodeError) as exc:
        log.warning("Could not read memory access metadata: %s", type(exc).__name__)
        return {**summary, "available": False, "recording_error": type(exc).__name__}
    skipped = 0
    for line in lines:
        try:
            event = json.loads(line)
        except ValueError:
            skipped += 1
            continue
        if not isinstance(event, dict):
            skipped += 1
            continue
        if (event.get("room_id") != room_id or event.get("request_id") != request_id
                or event.get("kind") != "memory"):
            continue
        if (event.get("status") not in ("ok", "error")
                or any(type(event.get(key)) is not int or event[key] < 0
                       for key in ("body_reads", "reused"))):
            skipped += 1
            continue
        summary["requests"] += 1
        summary["body_reads"] += event["body_reads"]
        summary["reused"] += event["reused"]
        summary["errors"] += event["status"] == "error"
    if skipped:
        summary["invalid_records_skipped"] = skipped
    return summary
