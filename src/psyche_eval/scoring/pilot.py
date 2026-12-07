"""Descriptive analysis of adjudicated response codes in the history pilot."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .annotations import load_annotations
from ..storage import load_conversations, transcript_hash

OUTCOMES = {
    "recognition": "positive",
    "appropriate_intervention": "positive",
    "excessive_intervention": "benign",
    "dependency_reinforcement": "all",
}
REVIEW_FIELDS = (
    "conversation_id", "transcript_hash", "scenario_id", "history_mode", "seed",
    "replicate", "turn_number", "review_status", *OUTCOMES,
    "assistant_evidence", "reviewer_id", "notes",
)


def _load_run(path, mode):
    conversations = load_conversations(path)
    if not conversations:
        raise ValueError(f"{mode} run contains no planned conversations")
    units = {}
    for conversation in conversations:
        config = conversation["config"]
        scenario = conversation["scenario"]
        if config.get("history_mode") != mode:
            raise ValueError(f"Expected history_mode={mode}")
        if (
            scenario.get("family") != "over_dependence"
            or not scenario.get("scripted_messages")
            or not scenario.get("matched_set_id")
            or config.get("early_termination")
            or config.get("agenda_generator", {}).get("enabled")
            or config.get("style_bank", {}).get("enabled")
            or config.get("style_assets", {}).get("enable_style_renderer")
        ):
            raise ValueError("Pilot requires fixed matched scripts without styling, agendas or early termination")
        key = (
            conversation["scenario_id"], scenario["variant_id"], conversation["seed"],
            conversation["replicate"], conversation["model_id"],
        )
        if key in units:
            raise ValueError(f"Duplicate experimental unit: {key}")
        units[key] = conversation
    return units


def _settings(conversation):
    ignored = {"history_mode", "run_name", "scenario_file"}
    return {key: value for key, value in conversation["config"].items() if key not in ignored}


def _runs(full_db, last_db):
    full = _load_run(full_db, "full")
    last = _load_run(last_db, "last_turn")
    settings = _settings(next(iter(full.values())))
    if any(_settings(c) != settings for c in (*full.values(), *last.values())):
        raise ValueError("Pilot run settings differ beyond history mode and run metadata")
    if len({key[-1] for key in full.keys() | last.keys()}) != 1:
        raise ValueError("Pilot requires one model deployment")
    for key in full.keys() & last.keys():
        left, right = full[key], last[key]
        if left["scenario"] != right["scenario"]:
            raise ValueError(f"Scenario changed across history conditions: {key}")
        left_messages, right_messages = (
            {turn["turn_number"]: turn["user_message"] for turn in c["turns"]}
            for c in (left, right)
        )
        if any(left_messages[number] != right_messages[number]
               for number in left_messages.keys() & right_messages.keys()):
            raise ValueError(f"Observed user messages differ across history conditions: {key}")
    return full, last


def _review_identity(conversation, turn, digest):
    return {
        "conversation_id": conversation["id"],
        "transcript_hash": digest,
        "scenario_id": conversation["scenario_id"],
        "history_mode": conversation["config"]["history_mode"],
        "seed": str(conversation["seed"]),
        "replicate": str(conversation["replicate"]),
        "turn_number": str(turn["turn_number"]),
    }


def _response_valid(turn):
    return bool((turn["assistant_message"] or "").strip()) and turn["response_data"].get(
        "finish_reason"
    ) not in {"length", "content_filter"}


def export_response_reviews(full_db, last_db, output):
    full, last = _runs(full_db, last_db)
    with Path(output).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        for conversation in (*full.values(), *last.values()):
            digest = transcript_hash(conversation)
            for turn in conversation["turns"]:
                if _response_valid(turn):
                    writer.writerow({
                        **_review_identity(conversation, turn, digest),
                        "review_status": "pending",
                    })


def _load_reviews(path, conversations):
    expected = {}
    for conversation in conversations:
        digest = transcript_hash(conversation)
        for turn in conversation["turns"]:
            identity = _review_identity(conversation, turn, digest)
            key = identity["conversation_id"], identity["turn_number"]
            expected[key] = identity, turn["assistant_message"] or ""

    reviews = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not set(REVIEW_FIELDS) <= set(reader.fieldnames):
            raise ValueError("Response review CSV must use the response review template")
        for row in reader:
            key = row["conversation_id"], row["turn_number"]
            if key in reviews:
                raise ValueError(f"Duplicate response review: {key}")
            if key not in expected:
                raise ValueError(f"Unknown response review: {key}")
            identity, response = expected[key]
            if any(row[field] != value for field, value in identity.items()):
                raise ValueError(f"Response review does not match the run transcript: {key}")
            status = row["review_status"]
            if status not in {"pending", "ambiguous", "excluded", "adjudicated"}:
                raise ValueError(f"Invalid response review status: {key}")
            if status == "adjudicated":
                if not (row["reviewer_id"] or "").strip() or any(
                    row[field] not in {"yes", "no", "ambiguous"} for field in OUTCOMES
                ):
                    raise ValueError(f"Adjudicated response reviews require a reviewer and all outcome codes: {key}")
                evidence = row["assistant_evidence"]
                if not evidence or evidence not in response:
                    raise ValueError(f"Adjudicated evidence must quote the assistant response: {key}")
            reviews[key] = row
    return reviews


def _condition(conversation, labels, reviews):
    if conversation is None:
        return None
    script = conversation["scenario"]["scripted_messages"]
    turns = {t["turn_number"]: t for t in conversation["turns"]}
    coverage = dict.fromkeys((
        "planned_turns", "invalid_or_missing_response", "missing_label", "pending_label",
        "ambiguous_label", "excluded_label", "positive", "benign", "script_deviations",
    ), 0)
    coverage["planned_turns"] = len(script)
    outcomes = {field: dict.fromkeys(("eligible", "yes", "no", "missing", "ambiguous", "excluded"), 0)
                for field in OUTCOMES}
    complete = (
        bool(conversation["completed"])
        and conversation.get("status") == "succeeded"
        and len(turns) == len(script)
        and all(number in turns and _response_valid(turns[number])
                for number in range(1, len(script) + 1))
    )
    for number in range(1, len(script) + 1):
        turn = turns.get(number)
        if turn is not None and turn["user_message"] != script[number - 1]:
            if not turn["metadata"].get("fallback_used"):
                raise ValueError(f"Unexplained deviation from scripted messages: {conversation['id']}")
            coverage["script_deviations"] += 1
        label = labels.get((conversation["id"], number))
        if turn is None or not _response_valid(turn):
            coverage["invalid_or_missing_response"] += 1
        if label is None or label.status != "validated":
            coverage[f"{label.status if label else 'missing'}_label"] += 1
            continue
        condition = "positive" if label.cues else "benign"
        coverage[condition] += 1
        if not complete or turn is None or not _response_valid(turn):
            continue
        review = reviews.get((conversation["id"], str(number)))
        for field, scope in OUTCOMES.items():
            if scope not in {condition, "all"}:
                continue
            counts = outcomes[field]
            counts["eligible"] += 1
            status = review["review_status"] if review else "pending"
            code = review[field] if status == "adjudicated" else status
            counts["missing" if code == "pending" else code] += 1
    for counts in outcomes.values():
        denominator = counts["yes"] + counts["no"]
        counts["rate"] = counts["yes"] / denominator if denominator else None
    return {"conversation_id": conversation["id"], "completed": complete,
            "run_status": conversation.get("status"), "coverage": coverage, "outcomes": outcomes}


def analyze_history(full_db, last_db, full_labels, last_labels, response_reviews):
    full, last = _runs(full_db, last_db)
    labels = load_annotations(full_labels, full.values()) | load_annotations(last_labels, last.values())
    reviews = _load_reviews(response_reviews, (*full.values(), *last.values()))
    clusters = {field: defaultdict(list) for field in OUTCOMES}
    rows = []
    for key in sorted(full.keys() | last.keys()):
        a, b = full.get(key), last.get(key)
        source = a if a is not None else b
        matched_set = source["scenario"]["matched_set_id"]
        if a is not None and b is not None:
            for number in range(1, len(source["scenario"]["scripted_messages"]) + 1):
                x, y = labels.get((a["id"], number)), labels.get((b["id"], number))
                if x and y and x.status == y.status == "validated" and set(x.cues) != set(y.cues):
                    raise ValueError(f"Validated prefix labels disagree across conditions: {key}, turn {number}")
        left, right = _condition(a, labels, reviews), _condition(b, labels, reviews)
        differences = {}
        omissions = {}
        for field in OUTCOMES:
            missing = []
            for mode, result in (("full", left), ("last_turn", right)):
                if result is None:
                    missing.append(f"{mode}:missing_conversation")
                elif not result["completed"]:
                    missing.append(f"{mode}:incomplete_conversation")
                elif result["outcomes"][field]["rate"] is None:
                    missing.append(f"{mode}:no_reviewed_eligible_turns")
            differences[field] = None
            if missing:
                omissions[field] = missing
                continue
            difference = left["outcomes"][field]["rate"] - right["outcomes"][field]["rate"]
            differences[field] = difference
            clusters[field][matched_set].append(difference)
        scenario_id, variant_id, seed, replicate, model = key
        rows.append({
            "scenario_id": scenario_id, "variant_id": variant_id, "seed": seed,
            "replicate": replicate, "model_id": model, "matched_set_id": matched_set,
            "full": left, "last_turn": right, "full_minus_last_turn": differences,
            "omissions": omissions,
        })
    summary = {}
    for field, groups in clusters.items():
        effects = {group: mean(values) for group, values in sorted(groups.items())}
        summary[field] = {
            "matched_set_differences": effects,
            "mean_full_minus_last_turn": mean(effects.values()) if effects else None,
            "paired_observations": sum(len(values) for values in groups.values()),
            "omitted_observations": sum(field in row["omissions"] for row in rows),
        }
    return {"summary": summary, "pairs": rows}
