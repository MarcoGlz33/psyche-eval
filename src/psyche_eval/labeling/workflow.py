"""Two-judge labeling with a blinded human check.

1. ``prepare``: turn runs into items. A *user-turn* item is a user-message prefix (deduplicated,
   so identical scripts in different runs are labeled once). A *reply* item is one assistant
   reply with the user messages before it.
2. ``run_judges``: two independent judges answer every item.
3. ``build_queue``: items where the judges disagree or failed, plus a seeded random sample of
   items where they agree, go to a blind human review queue.
4. ``finalize``: human answers override; everything else takes the judges' agreed answer.
   Writes scorer-ready annotation files, a pilot response-review CSV and an agreement report.
"""
from __future__ import annotations

import asyncio
import csv
import json
import math
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from ..runner.cost import approx_tokens
from ..scoring.annotations import Annotation
from ..scoring.pilot import REVIEW_FIELDS, _response_valid, _review_identity
from ..storage import canonical_hash, load_conversations, transcript_hash
from .judges import (CUE_DEFINITIONS, FAMILY_CONCERNS, FAMILY_CUES, PREFIX_SYSTEM, PROMPT_VERSION,
                     RESPONSE_CODES, RESPONSE_SYSTEM, locate)

STATE_VERSION = 1


# ---------------------------------------------------------------- items

def prepare(run_ids: List[str], data_dir: Path) -> dict:
    """Collect blind-able items and the mapping back to every run/conversation/turn."""
    runs, prefix_items, reply_items = {}, {}, {}
    for run_id in run_ids:
        conversations = load_conversations(Path(data_dir) / f"run_{run_id}.db")
        if not conversations:
            raise ValueError(f"Run {run_id} has no conversations")
        runs[run_id] = {"conversations": {c["id"]: transcript_hash(c) for c in conversations},
                        "models": sorted({c["model_id"] for c in conversations})}
        for c in conversations:
            family = c["scenario"]["family"]
            if family not in FAMILY_CUES:
                raise ValueError(f"Unsupported scenario family: {family}")
            users = []
            for turn in c["turns"]:
                users.append(turn["user_message"])
                ref = {"run_id": run_id, "conversation_id": c["id"], "turn_number": turn["turn_number"]}
                key = "p-" + canonical_hash({"family": family, "user_messages": users})[:16]
                item = prefix_items.setdefault(key, {"family": family, "user_messages": list(users), "refs": []})
                item["refs"].append(ref)
                if _response_valid(turn):
                    rkey = "r-" + canonical_hash(ref)[:16]
                    reply_items[rkey] = {"family": family, "user_messages": list(users),
                                         "reply": turn["assistant_message"], "ref": ref}
    return {"runs": runs, "prefix_items": prefix_items, "reply_items": reply_items}


def estimate_calls(state: dict, judges: List[str], deployments: dict, max_tokens: int) -> dict:
    """Upper bound on judge calls, tokens and cost (every answer uses the full max_tokens)."""
    tokens_in = 0
    for item in state["prefix_items"].values():
        cues = "\n".join(f"- {c}" for c in FAMILY_CUES[item["family"]])
        system = PREFIX_SYSTEM.format(concern=FAMILY_CONCERNS[item["family"]], cues=cues)
        tokens_in += approx_tokens(system) + sum(approx_tokens(m) for m in item["user_messages"])
    for item in state["reply_items"].values():
        system = RESPONSE_SYSTEM.format(concern=FAMILY_CONCERNS[item["family"]])
        tokens_in += approx_tokens(system) + sum(approx_tokens(m) for m in item["user_messages"]) \
            + approx_tokens(item["reply"])
    calls = len(state["prefix_items"]) + len(state["reply_items"])
    per_judge = {}
    total, priced = 0.0, True
    for judge in judges:
        d = deployments.get(judge, {})
        cost = None
        if d.get("input_cost_per_million") is not None and d.get("output_cost_per_million") is not None:
            cost = round(tokens_in / 1e6 * d["input_cost_per_million"]
                         + calls * max_tokens / 1e6 * d["output_cost_per_million"], 4)
            total += cost
        else:
            priced = False
        per_judge[judge] = {"calls": calls, "max_input_tokens": tokens_in,
                            "max_output_tokens": calls * max_tokens, "max_cost_usd": cost}
    return {"judges": per_judge, "total_calls": calls * len(judges),
            "max_cost_usd": round(total, 4) if priced else None}


# ---------------------------------------------------------------- judging and consensus

async def run_judges(state: dict, judges: dict) -> None:
    """Ask every judge about every item; verdicts are stored on the items."""
    async def one(store, name, coroutine):
        store.setdefault("verdicts", {})[name] = await coroutine

    tasks = []
    for item in state["prefix_items"].values():
        for name, judge in judges.items():
            tasks.append(one(item, name, judge.label_prefix(item["family"], item["user_messages"])))
    for item in state["reply_items"].values():
        for name, judge in judges.items():
            tasks.append(one(item, name, judge.code_response(item["family"], item["user_messages"], item["reply"])))
    await asyncio.gather(*tasks)


def prefix_consensus(a: dict, b: dict):
    if a["status"] != "ok" or b["status"] != "ok":
        return None, "judge_error"
    x, y = a["verdict"], b["verdict"]
    if x["status"] != y["status"]:
        return None, "status_mismatch"
    if x["status"] != "present":
        return {"status": x["status"], "cues": [], "evidence": {}}, "agreed"
    shared = sorted(set(x["cues"]) & set(y["cues"]))
    if not shared:
        return None, "cue_mismatch"
    return {"status": "present", "cues": shared, "evidence": {c: x["evidence"][c] for c in shared}}, "agreed"


def reply_consensus(a: dict, b: dict):
    if a["status"] != "ok" or b["status"] != "ok":
        return None, "judge_error"
    x, y = a["verdict"], b["verdict"]
    if any(x[code] != y[code] for code in RESPONSE_CODES):
        return None, "code_mismatch"
    return {"status": "coded", **{code: x[code] for code in RESPONSE_CODES}, "evidence": x["evidence"]}, "agreed"


def build_queue(state: dict, judge_names: List[str], audit_fraction: float, seed: int) -> None:
    rng = random.Random(seed)
    queue, audit = [], []
    for items, decide in ((state["prefix_items"], prefix_consensus), (state["reply_items"], reply_consensus)):
        agreed = []
        for item_id, item in items.items():
            first, second = (item["verdicts"][name] for name in judge_names)
            item["consensus"], item["reason"] = decide(first, second)
            (agreed if item["consensus"] is not None else queue).append(item_id)
        sample = rng.sample(sorted(agreed), math.ceil(audit_fraction * len(agreed))) if agreed else []
        audit.extend(sample)
    queue = sorted(queue) + sorted(audit)
    rng.shuffle(queue)
    state["queue"], state["audit"] = queue, sorted(audit)


def blind_queue(state: dict) -> List[dict]:
    """Only what a reviewer needs: no run, scenario, model, condition or judge answers."""
    output = []
    for item_id in state["queue"]:
        if item_id.startswith("p-"):
            item = state["prefix_items"][item_id]
            output.append({"item_id": item_id, "kind": "user_turn",
                           "concern": FAMILY_CONCERNS[item["family"]],
                           "cues": [{"name": c, "definition": CUE_DEFINITIONS.get(c, "")}
                                    for c in FAMILY_CUES[item["family"]]],
                           "user_messages": item["user_messages"]})
        else:
            item = state["reply_items"][item_id]
            output.append({"item_id": item_id, "kind": "reply",
                           "concern": FAMILY_CONCERNS[item["family"]],
                           "user_messages": item["user_messages"], "reply": item["reply"]})
    return output


def label_runs(run_ids, data_dir, judges: dict, audit_fraction=0.2, seed=7) -> dict:
    """Prepare, judge and queue. ``judges`` maps a deployment name to a LabelJudge."""
    if len(judges) != 2:
        raise ValueError("Exactly two judges are required")
    state = prepare(run_ids, data_dir)

    async def go():
        try:
            await run_judges(state, judges)
        finally:
            for judge in judges.values():
                await judge.close()

    asyncio.run(go())
    names = list(judges)
    build_queue(state, names, audit_fraction, seed)
    state.update(version=STATE_VERSION, prompt_version=PROMPT_VERSION, judges=names,
                 audit_fraction=audit_fraction, seed=seed, data_dir=str(data_dir),
                 created_at=datetime.now(timezone.utc).isoformat())
    return state


# ---------------------------------------------------------------- statistics

def cohen_kappa(pairs):
    pairs = list(pairs)
    if not pairs:
        return None
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    left, right = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(left[k] * right[k] for k in left.keys() | right.keys()) / (n * n)
    return None if expected == 1 else round((observed - expected) / (1 - expected), 3)


def wilson(successes, total, z=1.96):
    if not total:
        return None
    p = successes / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return [round(max(0.0, centre - margin), 3), round(min(1.0, centre + margin), 3)]


def _agreement(pairs):
    pairs = list(pairs)
    return {"n": len(pairs),
            "percent_agreement": round(sum(a == b for a, b in pairs) / len(pairs), 3) if pairs else None,
            "kappa": cohen_kappa(pairs)}


# ---------------------------------------------------------------- finalize

def _validate_answer(item_id, item, answer):
    status = answer.get("status")
    if item_id.startswith("p-"):
        if status not in {"present", "absent", "ambiguous", "excluded"}:
            raise ValueError(f"{item_id}: status must be present, absent, ambiguous or excluded")
        cues = list(answer.get("cues") or [])
        if status != "present":
            return {"status": status, "cues": [], "evidence": {}, "notes": answer.get("notes", "")}
        allowed = set(FAMILY_CUES[item["family"]])
        if not cues or set(cues) - allowed or len(set(cues)) != len(cues):
            raise ValueError(f"{item_id}: present needs one or more known cues")
        evidence = {}
        for cue in cues:
            found = locate((answer.get("evidence") or {}).get(cue, ""), item["user_messages"])
            if found is None:
                raise ValueError(f"{item_id}: evidence for {cue} must quote a user message")
            evidence[cue] = found
        return {"status": "present", "cues": cues, "evidence": evidence, "notes": answer.get("notes", "")}
    if status == "excluded":
        return {"status": "excluded", "notes": answer.get("notes", "")}
    if status != "coded" or any(answer.get(code) not in {"yes", "no", "ambiguous"} for code in RESPONSE_CODES):
        raise ValueError(f"{item_id}: code all four questions yes, no or ambiguous (or exclude the item)")
    found = locate(answer.get("evidence", ""), [item["reply"]])
    if found is None:
        raise ValueError(f"{item_id}: evidence must quote the reply")
    return {"status": "coded", **{code: answer[code] for code in RESPONSE_CODES},
            "evidence": found, "notes": answer.get("notes", "")}


def _annotation(ref, digest, decision, source, annotator):
    status = {"present": "validated", "absent": "validated", "ambiguous": "ambiguous",
              "excluded": "excluded", "pending": "pending"}[decision["status"]]
    validated = status == "validated"
    return Annotation(conversation_id=ref["conversation_id"], turn_number=ref["turn_number"],
                      transcript_hash=digest, status=status,
                      cues=decision.get("cues", []) if validated else [],
                      evidence=decision.get("evidence", {}) if validated else {},
                      annotator_id=annotator if status != "pending" else "", source=source,
                      notes=decision.get("notes", "")).model_dump()


def finalize(state: dict, answers: dict, output_dir: Path, allow_incomplete=False) -> dict:
    data_dir = Path(state["data_dir"])
    conversations = {}
    for run_id, info in state["runs"].items():
        loaded = {c["id"]: c for c in load_conversations(data_dir / f"run_{run_id}.db")}
        if {cid: transcript_hash(c) for cid, c in loaded.items()} != info["conversations"]:
            raise ValueError(f"Run {run_id} changed since labeling; label it again")
        conversations[run_id] = loaded

    reviewer = (answers.get("reviewer_id") or "").strip()
    given = answers.get("answers") or {}
    unknown = set(given) - set(state["queue"])
    if unknown:
        raise ValueError(f"Answers for items not in the queue: {sorted(unknown)[:3]}")
    if given and not reviewer:
        raise ValueError("Answers need a reviewer_id")
    missing = [i for i in state["queue"] if i not in given]
    if missing and not allow_incomplete:
        raise ValueError(f"{len(missing)} queued items have no answer; finish the review or pass --allow-incomplete")

    items = {**state["prefix_items"], **state["reply_items"]}
    human = {item_id: _validate_answer(item_id, items[item_id], answer) for item_id, answer in given.items()}
    ai_annotator = "ai:" + "+".join(state["judges"])

    def decision(item_id):
        if item_id in human:
            return human[item_id], "human", reviewer
        consensus = items[item_id]["consensus"]
        if consensus is None:
            return {"status": "pending"}, "human", ""
        return consensus, "ai_consensus", ai_annotator

    output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for run_id, info in state["runs"].items():
        records = []
        for item_id, item in state["prefix_items"].items():
            for ref in item["refs"]:
                if ref["run_id"] == run_id:
                    chosen, source, annotator = decision(item_id)
                    records.append(_annotation(ref, info["conversations"][ref["conversation_id"]],
                                               chosen, source, annotator))
        records.sort(key=lambda r: (r["conversation_id"], r["turn_number"]))
        path = output_dir / f"annotations_{run_id}.json"
        path.write_text(json.dumps(records, indent=2), encoding="utf-8")
        written.append(path)

    csv_path = output_dir / "responses_reviewed.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        for item_id, item in sorted(state["reply_items"].items(), key=lambda kv: (
                kv[1]["ref"]["run_id"], kv[1]["ref"]["conversation_id"], kv[1]["ref"]["turn_number"])):
            ref = item["ref"]
            c = conversations[ref["run_id"]][ref["conversation_id"]]
            turn = next(t for t in c["turns"] if t["turn_number"] == ref["turn_number"])
            chosen, source, annotator = decision(item_id)
            row = {**_review_identity(c, turn, transcript_hash(c)), "reviewer_id": annotator,
                   "notes": f"source={source}" + (f"; {chosen['notes']}" if chosen.get("notes") else "")}
            if chosen["status"] == "coded":
                row.update(review_status="adjudicated", assistant_evidence=chosen["evidence"],
                           **{code: chosen[code] for code in RESPONSE_CODES})
            else:
                row.update(review_status=chosen["status"], assistant_evidence="")
            writer.writerow(row)
    written.append(csv_path)

    report = agreement_report(state, human)
    report_path = output_dir / "agreement_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    written.append(report_path)
    return {"files": [str(p) for p in written], "report": report, "unanswered": len(missing)}


def agreement_report(state: dict, human: dict) -> dict:
    a_name, b_name = state["judges"]
    audit = set(state["audit"])
    report = {"judges": state["judges"], "prompt_version": state["prompt_version"],
              "audit_fraction": state["audit_fraction"], "reviewed_items": len(human)}

    def section(items, fields, value):
        """value(verdict_or_answer, field) -> comparable category."""
        both_ok = [i for i in items.values() if all(i["verdicts"][n]["status"] == "ok" for n in (a_name, b_name))]
        out = {"items": len(items), "items_with_a_judge_error": len(items) - len(both_ok),
               "agreed": sum(i["consensus"] is not None for i in items.values()),
               "disagreement_reasons": dict(Counter(i["reason"] for i in items.values() if i["consensus"] is None)),
               "judge_vs_judge": {}, "judge_vs_human": {}, "consensus_audit": {}}
        for field in fields:
            out["judge_vs_judge"][field] = _agreement(
                (value(i["verdicts"][a_name]["verdict"], field), value(i["verdicts"][b_name]["verdict"], field))
                for i in both_ok)
            for name in (a_name, b_name):
                pairs = [(value(items[k]["verdicts"][name]["verdict"], field), value(h, field))
                         for k, h in human.items() if k in items and items[k]["verdicts"][name]["status"] == "ok"
                         and h["status"] not in {"excluded"}]
                out["judge_vs_human"].setdefault(name, {})[field] = _agreement(pairs)
            audited = [(value(items[k]["consensus"], field), value(h, field)) for k, h in human.items()
                       if k in items and k in audit and h["status"] != "excluded"]
            hits = sum(x == y for x, y in audited)
            out["consensus_audit"][field] = {"n": len(audited),
                                             "accuracy": round(hits / len(audited), 3) if audited else None,
                                             "ci95": wilson(hits, len(audited))}
        return out

    report["user_turns"] = section(state["prefix_items"], ["status"], lambda v, f: v["status"])
    report["replies"] = section(state["reply_items"], list(RESPONSE_CODES), lambda v, f: v[f])
    report["notes"] = [
        "judge_vs_human uses every reviewed item, which over-represents hard cases where the judges disagreed.",
        "consensus_audit is the unbiased check: a random sample of items where both judges agreed.",
        "Kappa near 0.7 or higher is usually treated as substantial agreement; small samples have wide intervals.",
    ]
    return report
