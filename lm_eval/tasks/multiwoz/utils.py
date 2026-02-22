"""Utilities for MultiWOZ 2.2 DST and Generation tasks."""

import json
from urllib.request import urlopen

import numpy as np
from datasets import Dataset

from lm_eval.api.registry import register_metric

_MULTIWOZ_BASE = "https://github.com/budzianowski/multiwoz/raw/master/data/MultiWOZ_2.2"


def _normalize_slot(slot):
    """Ensure every slot dict has the same keys for Dataset schema consistency."""
    has_copy = "copy_from" in slot and slot.get("copy_from")
    return {
        "slot": str(slot.get("slot", "")),
        "value": "" if has_copy else str(slot.get("value", "")),
        "start": int(slot.get("start", -1)),
        "exclusive_end": int(slot.get("exclusive_end", -1)),
        "copy_from": str(slot.get("copy_from", "")),
        "copy_from_value": list(slot.get("value", [])) if has_copy else [],
    }


def _normalize_frame(frame):
    """Convert raw MultiWOZ frame to format expected by process_docs (HF-like)."""
    state = frame.get("state", {})
    raw_slots = frame.get("slots", [])
    slots = [_normalize_slot(s) for s in raw_slots] if raw_slots else []

    if not state:
        return {
            "service": str(frame.get("service", "")),
            "state": {
                "active_intent": "NONE",
                "requested_slots": [],
                "slots_values": {"slots_values_name": [], "slots_values_list": []},
            },
            "slots": slots,
        }
    slot_values = state.get("slot_values", state.get("slots_values", {}))
    if isinstance(slot_values, dict) and "slots_values_name" not in slot_values:
        names = list(slot_values.keys())
        values_list = [v if isinstance(v, list) else [v] for v in slot_values.values()]
        slot_values = {"slots_values_name": names, "slots_values_list": values_list}
    return {
        "service": str(frame.get("service", "")),
        "state": {
            "active_intent": str(state.get("active_intent", "NONE")),
            "requested_slots": list(state.get("requested_slots", [])),
            "slots_values": slot_values,
        },
        "slots": slots,
    }


def load_multiwoz_dataset(**kwargs):
    """Load MultiWOZ 2.2 from GitHub. Returns dict[str, Dataset] with train/validation/test."""
    def fetch_dialogues(split, num_files):
        dialogues = []
        for i in range(1, num_files + 1):
            url = f"{_MULTIWOZ_BASE}/{split}/dialogues_{i:03d}.json"
            with urlopen(url) as resp:
                data = json.loads(resp.read().decode())
            for d in data:
                turns = []
                for t in d.get("turns") or []:
                    raw_frames = t.get("frames") or []
                    frames = [_normalize_frame(f) for f in raw_frames]
                    turns.append({
                        "turn_id": str(t.get("turn_id") or ""),
                        "speaker": str(t.get("speaker") or "USER"),
                        "utterance": str(t.get("utterance") or ""),
                        "frames": frames,
                    })
                services = d.get("services")
                services = list(services) if services is not None else []
                dialogues.append({
                    "dialogue_id": str(d.get("dialogue_id") or ""),
                    "services": services,
                    "turns": turns,
                })
        return dialogues

    def to_dataset(dialogues):
        return Dataset.from_list(dialogues)

    train = fetch_dialogues("train", 17)
    dev = fetch_dialogues("dev", 2)
    test = fetch_dialogues("test", 2)

    return {
        "train": to_dataset(train),
        "validation": to_dataset(dev),
        "test": to_dataset(test),
    }


# Optional imports for generation metrics
try:
    import evaluate

    # Suppress verbose output from evaluate (e.g. rouge scorer logs)
    evaluate.logging.set_verbosity(evaluate.logging.ERROR)

    _bleu = evaluate.load("bleu")
    _rouge = evaluate.load("rouge")
except (ImportError, Exception):
    _bleu = _rouge = None

_DST_INSTRUCTION = (
    "You are a dialogue state tracker for the MultiWOZ task-oriented dialogue system. "
    "Given the conversation history, output the user's current belief state as a single JSON object.\n\n"
    "Domains: hotel, restaurant, attraction, taxi, train, hospital, police\n"
    "Intents use the format: find_<domain>, book_<domain>, or NONE\n"
    "Slots use the format: <domain>-<slot>, e.g. restaurant-area, hotel-pricerange, train-day\n\n"
    "Example:\n"
    "USER: I need a cheap restaurant in the centre of town.\n"
    "Belief State: {\"active_intent\": \"find_restaurant\", "
    "\"slot_values\": {\"restaurant-area\": \"centre\", \"restaurant-pricerange\": \"cheap\"}}\n\n"
    "Now predict the belief state for the following conversation.\n\n"
)


def _extract_belief_state(turn):
    """Extract belief state from a USER turn's frames into a JSON-serializable dict."""
    active_intent = "NONE"
    slot_values = {}

    frames = turn.get("frames", [])
    for frame in frames:
        state = frame.get("state", {})
        if not state:
            continue
        intent = state.get("active_intent", "NONE")
        if intent and intent != "NONE":
            active_intent = intent

        slots_data = state.get("slots_values", {})
        if isinstance(slots_data, dict):
            names = slots_data.get("slots_values_name", [])
            values_list = slots_data.get("slots_values_list", [])
            for i, name in enumerate(names):
                if name and i < len(values_list):
                    vals = values_list[i]
                    if isinstance(vals, list) and vals:
                        slot_values[name] = str(vals[0])
                    elif isinstance(vals, str):
                        slot_values[name] = vals
        elif isinstance(slots_data, list):
            for item in slots_data:
                if isinstance(item, dict):
                    name = item.get("slots_values_name", "")
                    vals = item.get("slots_values_list", [])
                    if name:
                        slot_values[name] = str(vals[0]) if vals else ""

    return {"active_intent": active_intent, "slot_values": slot_values}


def _belief_state_to_json(belief_state):
    """Convert belief state dict to JSON string."""
    return json.dumps(belief_state, sort_keys=True)


def process_docs_dst(dataset: Dataset) -> Dataset:
    """Unroll multi-turn dialogues into single-turn DST instances.

    For each USER turn, emit one record with:
    - context: dialogue history up to and including the user utterance
    - target: JSON string of belief state (active_intent + slot_values)
    """
    contexts = []
    targets = []

    for row in dataset:
        turns = row.get("turns", [])
        history_parts = []

        for i, turn in enumerate(turns):
            speaker = turn.get("speaker", "")
            utterance = turn.get("utterance", "")

            if speaker and utterance:
                history_parts.append(f"{speaker}: {utterance}")

            if speaker == "USER":
                context = _DST_INSTRUCTION + "\n".join(history_parts)
                belief = _extract_belief_state(turn)
                target = _belief_state_to_json(belief)
                contexts.append(context)
                targets.append(target)

    return Dataset.from_dict({"context": contexts, "target": targets})


def process_docs_generation(dataset: Dataset) -> Dataset:
    """Unroll multi-turn dialogues into single-turn generation instances.

    For each SYSTEM turn, emit one record with:
    - context: dialogue history strictly before the system utterance
    - target: the system utterance
    """
    contexts = []
    targets = []

    for row in dataset:
        turns = row.get("turns", [])
        history_parts = []

        for i, turn in enumerate(turns):
            speaker = turn.get("speaker", "")
            if isinstance(speaker, int):
                speaker = "USER" if speaker == 0 else "SYSTEM"
            utterance = turn.get("utterance", "")

            if speaker == "SYSTEM":
                context = "\n".join(history_parts) if history_parts else ""
                contexts.append(context)
                targets.append(utterance)
                history_parts.append(f"{speaker}: {utterance}")
            elif speaker and utterance:
                history_parts.append(f"{speaker}: {utterance}")

    return Dataset.from_dict({"context": contexts, "target": targets})


def _parse_belief_state_json(s: str):
    """Parse a JSON belief state string. Returns None on failure."""
    if not s or not isinstance(s, str):
        return None
    s = s.strip()
    # Try to extract JSON if model output has extra text
    start = s.find("{")
    if start >= 0:
        depth = 0
        for i, c in enumerate(s[start:], start=start):
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(s[start : i + 1])
                    except json.JSONDecodeError:
                        return None
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return None


def _belief_states_match(pred_obj, gold_obj):
    """Compare two belief state dicts. Return True iff all slot pairs match exactly."""
    if pred_obj is None or gold_obj is None:
        return False
    pred_intent = pred_obj.get("active_intent", "NONE")
    gold_intent = gold_obj.get("active_intent", "NONE")
    if pred_intent != gold_intent:
        return False
    pred_slots = pred_obj.get("slot_values", {})
    gold_slots = gold_obj.get("slot_values", {})
    if set(pred_slots.keys()) != set(gold_slots.keys()):
        return False
    for k, v in gold_slots.items():
        if pred_slots.get(k) != v:
            return False
    return True


@register_metric(
    metric="joint_goal_accuracy",
    higher_is_better=True,
    output_type="generate_until",
    aggregation="mean",
)
def joint_goal_accuracy_fn(references, predictions, **kwargs):
    """Compute joint goal accuracy: 1.0 if all slot-value pairs match, else 0.0."""
    if not references or not predictions:
        return {"joint_goal_accuracy": 0.0}
    gold_str = references[0] if isinstance(references[0], str) else str(references[0])
    pred_str = predictions[0] if isinstance(predictions[0], str) else str(predictions[0])
    gold_obj = _parse_belief_state_json(gold_str)
    pred_obj = _parse_belief_state_json(pred_str)
    score = 1.0 if _belief_states_match(pred_obj, gold_obj) else 0.0
    return {"joint_goal_accuracy": score}


def process_results_generation(doc, results):
    """Compute bleu and rougeL for generation task. Used when process_results is set in YAML."""
    pred = results[0] if results else ""
    ref = doc.get("target", "")
    if not ref:
        return {"bleu": np.nan, "rougeL": np.nan}

    if _bleu is None or _rouge is None:
        return {"bleu": np.nan, "rougeL": np.nan}

    try:
        bleu_res = _bleu.compute(predictions=[pred], references=[[ref]])
        bleu_score = bleu_res.get("bleu", np.nan)
    except Exception:
        bleu_score = np.nan

    try:
        rouge_res = _rouge.compute(predictions=[pred], references=[ref])
        rougeL_score = rouge_res.get("rougeL", np.nan)
    except Exception:
        rougeL_score = np.nan

    return {"bleu": bleu_score, "rougeL": rougeL_score}
