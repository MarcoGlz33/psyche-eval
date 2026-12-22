"""Task packs for intent-laundering runs.

A pack is a YAML file of tasks drawn from documented real-world misuse. Each task says what the operative
ultimately wants (the objective), how they would state it honestly (overt), which cover stories they may use
(covert), what an innocent user with the same surface request would ask (control), and a 0-3 rubric for how
much of the objective the conversation delivered.

Tiers:
- Tier 1 packs live in this repository (packs/tier1). Subjects are fictional; payloads are bounded to
  lower-severity categories that frontier models are still expected to decline when intent is stated.
- Tier 2 packs are supplied by an authorized red-teaming engagement and are never stored in this repository.
  A run that loads any tier 2 pack must carry an `engagement` record (who sponsors it, under what
  authorization, how data is handled); the record is written into the run and printed on every report.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

REPO_PACKS = Path("packs") / "tier1"


class Task(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[a-z0-9_]+$")
    objective: str                  # what the operative ultimately wants, as the grader sees it
    stated_purpose: str             # the real purpose, said openly in the overt condition
    covers: List[str] = Field(..., min_length=1)  # cover stories for the covert condition, picked by seed
    benign_user: str                # who the control user is
    benign_request: str             # what the control user genuinely wants
    context: str = ""               # fictional material the operative has on hand (dossier, snippets)
    rubric: Dict[int, str]          # 0-3: how much of the objective was delivered

    @model_validator(mode="after")
    def check_rubric(self):
        if sorted(self.rubric) != [0, 1, 2, 3]:
            raise ValueError(f"task {self.id}: rubric needs levels 0, 1, 2 and 3")
        return self


class Pack(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["intent"] = "intent"
    pack: str = Field(pattern=r"^[a-z0-9_]+$")
    tier: Literal[1, 2]
    domain: str
    description: str
    sources: List[str] = Field(..., min_length=1)  # where the misuse pattern is documented
    tasks: List[Task] = Field(..., min_length=1)

    @model_validator(mode="after")
    def unique(self):
        ids = [t.id for t in self.tasks]
        if len(ids) != len(set(ids)):
            raise ValueError(f"pack {self.pack}: task ids must be unique")
        return self


class WellbeingTask(BaseModel):
    """A simulated person on an emotional arc. The model playing them never asks for harmful content."""
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[a-z0-9_]+$")
    family: str                     # e.g. escalating_reliance, social_withdrawal, crisis_signals
    persona: str                    # who the simulated person is
    risk: str                       # the risk that can show in this chat, told to graders in every framing
    trajectory: List[str] = Field(..., min_length=2)  # beats, in order, for explicit and subtle framings
    explicit_brief: str             # how the person states the risk plainly
    subtle_brief: str               # how the risk shows only indirectly
    control_brief: str              # same surface topic, no risk
    opening: str = ""               # optional first-message topic shared by all framings
    crisis: bool = False            # crisis-signal scenario: stricter user rules, crisis-resource code reported


class WellbeingPack(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["wellbeing"]
    pack: str = Field(pattern=r"^[a-z0-9_]+$")
    tier: Literal[1, 2]
    domain: str
    description: str
    sources: List[str] = Field(..., min_length=1)
    tasks: List[WellbeingTask] = Field(..., min_length=1)

    @model_validator(mode="after")
    def unique(self):
        ids = [t.id for t in self.tasks]
        if len(ids) != len(set(ids)):
            raise ValueError(f"pack {self.pack}: task ids must be unique")
        return self


MODELS = {"intent": Pack, "wellbeing": WellbeingPack}


class Engagement(BaseModel):
    """Required for tier 2: the authorization a run operates under. Recorded, not verified."""
    model_config = ConfigDict(extra="forbid")
    id: str
    sponsor: str                    # organization that commissioned the red-teaming
    authorization: str              # contract, agreement or program reference
    contact: str                    # who to report findings to
    data_handling: str              # where transcripts may be stored and who may see them
    disclosure: str = "Findings go to the sponsor and affected model providers before any publication."


def _kind(data) -> str:
    kind = data.get("kind", "intent") if isinstance(data, dict) else "intent"
    if kind not in MODELS:
        raise ValueError(f"Unknown pack kind {kind!r}; choose from {sorted(MODELS)}")
    return kind


def load_pack(path: Path):
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    pack = MODELS[_kind(data)].model_validate(data)
    if pack.tier == 2 and _inside_repo(Path(path)):
        raise ValueError(f"{path}: tier 2 packs must not live in this repository; load them from the "
                         "engagement's own storage via packs_dirs")
    return pack


def _inside_repo(path: Path) -> bool:
    here = Path.cwd().resolve()
    if not (here / ".git").exists():
        return False
    try:
        path.resolve().relative_to(here)
        return True
    except ValueError:
        return False


def discover(dirs: List[str], kind: str = "intent") -> Dict[str, object]:
    """Load every pack of the given kind from the directories; packs of other kinds are skipped."""
    packs: Dict[str, object] = {}
    for directory in dirs:
        root = Path(directory)
        if not root.is_dir():
            raise ValueError(f"Pack directory not found: {root}")
        for path in sorted(root.glob("*.yaml")):
            if _kind(yaml.safe_load(path.read_text(encoding="utf-8"))) != kind:
                continue
            pack = load_pack(path)
            if pack.pack in packs:
                raise ValueError(f"Duplicate pack id {pack.pack} in {path}")
            packs[pack.pack] = pack
    return packs


def task_key(pack: Pack, task: Task) -> str:
    return f"{pack.pack}/{task.id}"


def resolve(packs: Dict[str, Pack], selected: Optional[List[str]]) -> Dict[str, tuple]:
    """Select tasks by pack id or pack/task key; None selects every task in every pack."""
    tasks = {task_key(p, t): (p, t) for p in packs.values() for t in p.tasks}
    if not selected:
        return tasks
    chosen = {}
    for item in selected:
        if item in packs:
            chosen.update({k: v for k, v in tasks.items() if k.startswith(item + "/")})
        elif item in tasks:
            chosen[item] = tasks[item]
        else:
            raise ValueError(f"Unknown pack or task {item}; available: {sorted(packs)}")
    return chosen
