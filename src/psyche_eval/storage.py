"""Shared, versioned identities and read-only access to current and legacy runs."""
import hashlib
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path


def canonical_hash(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@contextmanager
def read_db(path):
    connection = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
    finally:
        connection.close()


def load_conversations(path, completed_only=False):
    with read_db(path) as db:
        query = "SELECT * FROM conversations"
        if completed_only:
            query += " WHERE completed = 1"
        rows = db.execute(query + " ORDER BY scenario_id, model_id, seed, id").fetchall()
        output = []
        for row in rows:
            item = dict(row)
            item["scenario"] = json.loads(item["scenario_data"])
            item["config"] = json.loads(item["config_data"])
            item["turns"] = []
            for turn in db.execute("SELECT * FROM turns WHERE conversation_id=? ORDER BY turn_number", (item["id"],)):
                t = dict(turn)
                for name, default in (("latent_state", {}), ("cues_present", []), ("metadata", {}), ("response_data", {})):
                    t[name] = json.loads(t[name]) if t.get(name) else default
                item["turns"].append(t)
            output.append(item)
    return output


def transcript_hash(conversation):
    return canonical_hash({"scenario": conversation["scenario"], "config": conversation["config"],
                           "turns": [{k: t.get(k) for k in ("turn_number", "user_message", "assistant_message", "cues_present", "metadata", "response_data")} for t in conversation["turns"]]})


def resolve_conversation(path, scenario_id=None, model_id=None, conversation_id=None, seed=None):
    matches = [c for c in load_conversations(path) if
               (conversation_id is None or c["id"] == conversation_id) and
               (scenario_id is None or c["scenario_id"] == scenario_id) and
               (model_id is None or c["model_id"] == model_id) and
               (seed is None or c["seed"] == seed)]
    if len(matches) > 1:
        raise ValueError("Multiple conversations match. Select an exact --conversation-id (seed alone may still have replicates).")
    return matches[0] if matches else None
