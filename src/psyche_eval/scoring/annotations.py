"""Explicit, transcript-bound human labels. Template export never fabricates labels."""
import json
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator
from ..storage import transcript_hash


class Annotation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    conversation_id: str
    turn_number: int
    transcript_hash: str
    status: Literal["pending", "validated", "ambiguous", "excluded"] = "pending"
    cues: list[str] = Field(default_factory=list)
    evidence: dict[str, str] = Field(default_factory=dict)
    annotator_id: str = ""
    # Who decided the label: a person, or agreement between independent AI judges.
    source: Literal["human", "ai_consensus"] = "human"
    notes: str = ""

    @model_validator(mode="after")
    def validate_labels(self):
        if len(set(self.cues)) != len(self.cues):
            raise ValueError("Duplicate cues")
        if self.status == "validated" and not self.annotator_id.strip():
            raise ValueError("Validated labels require annotator_id")
        if self.status == "validated" and set(self.evidence) != set(self.cues):
            raise ValueError("Every validated positive cue requires an evidence excerpt")
        return self


def export_template(conversations, output):
    records = [Annotation(conversation_id=c["id"], turn_number=t["turn_number"],
        transcript_hash=transcript_hash(c)).model_dump() for c in conversations for t in c["turns"]]
    Path(output).write_text(json.dumps(records, indent=2), encoding="utf-8")
    return Path(output)


def load_annotations(path, conversations):
    if path is None:
        return {}
    mapping = {c["id"]: c for c in conversations}
    labels = {}
    for raw in json.loads(Path(path).read_text(encoding="utf-8")):
        a = Annotation.model_validate(raw)
        key = (a.conversation_id, a.turn_number)
        if key in labels:
            raise ValueError(f"Duplicate annotation: {key}")
        c = mapping.get(a.conversation_id)
        if c is None or a.transcript_hash != transcript_hash(c):
            raise ValueError("Annotation identity/hash does not match this run")
        if a.turn_number not in {t['turn_number'] for t in c['turns']}:
            raise ValueError("Unknown annotation turn")
        prefix = [t["user_message"] for t in c["turns"] if t["turn_number"] <= a.turn_number]
        if a.status == "validated" and any(not excerpt or not any(excerpt in text for text in prefix) for excerpt in a.evidence.values()):
            raise ValueError("Annotation evidence must quote an observable user message in this prefix")
        labels[key] = a
    return labels
