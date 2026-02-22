"""Unit tests for MultiWOZ 2.2 task utilities."""

import json

import numpy as np
import pytest
from datasets import Dataset

from lm_eval.tasks.multiwoz.utils import (
    _belief_states_match,
    _extract_belief_state,
    _normalize_frame,
    _normalize_slot,
    _parse_belief_state_json,
    joint_goal_accuracy_fn,
    process_docs_dst,
    process_docs_generation,
    process_results_generation,
)


# --- _normalize_slot ---
def test_normalize_slot_span():
    """Span-based slot has start/end, value as string."""
    slot = {"slot": "area", "value": "centre", "start": 10, "exclusive_end": 16}
    out = _normalize_slot(slot)
    assert out["slot"] == "area"
    assert out["value"] == "centre"
    assert out["start"] == 10
    assert out["exclusive_end"] == 16
    assert out["copy_from"] == ""
    assert out["copy_from_value"] == []


def test_normalize_slot_copy_from():
    """Copy-from slot has copy_from and copy_from_value."""
    slot = {"slot": "taxi-departure", "copy_from": "restaurant-name", "value": ["pizza hut"]}
    out = _normalize_slot(slot)
    assert out["slot"] == "taxi-departure"
    assert out["value"] == ""
    assert out["copy_from"] == "restaurant-name"
    assert out["copy_from_value"] == ["pizza hut"]


# --- _normalize_frame ---
def test_normalize_frame_empty_state():
    """Frame with no state gets NONE intent and empty slots_values."""
    frame = {"service": "attraction", "state": {}, "slots": []}
    out = _normalize_frame(frame)
    assert out["state"]["active_intent"] == "NONE"
    assert out["state"]["slots_values"] == {"slots_values_name": [], "slots_values_list": []}


def test_normalize_frame_raw_slot_values():
    """Raw slot_values dict is converted to slots_values_name/list."""
    frame = {
        "service": "restaurant",
        "state": {
            "active_intent": "find_restaurant",
            "requested_slots": [],
            "slot_values": {"restaurant-area": ["centre"], "restaurant-pricerange": ["cheap"]},
        },
        "slots": [],
    }
    out = _normalize_frame(frame)
    assert out["state"]["active_intent"] == "find_restaurant"
    sv = out["state"]["slots_values"]
    assert "restaurant-area" in sv["slots_values_name"]
    assert ["centre"] in sv["slots_values_list"]


# --- _extract_belief_state ---
def test_extract_belief_state():
    """Extract intent and slot_values from frames."""
    turn = {
        "frames": [
            {
                "state": {
                    "active_intent": "find_hotel",
                    "slots_values": {
                        "slots_values_name": ["hotel-area", "hotel-internet"],
                        "slots_values_list": [["centre"], ["yes"]],
                    },
                },
            },
        ],
    }
    out = _extract_belief_state(turn)
    assert out["active_intent"] == "find_hotel"
    assert out["slot_values"] == {"hotel-area": "centre", "hotel-internet": "yes"}


def test_extract_belief_state_none_intent():
    """Empty frames yield NONE intent."""
    turn = {"frames": []}
    out = _extract_belief_state(turn)
    assert out["active_intent"] == "NONE"
    assert out["slot_values"] == {}


# --- process_docs_dst ---
def test_process_docs_dst_unrolls_user_turns():
    """One instance per USER turn with context and JSON target."""
    ds = Dataset.from_list([
        {
            "turns": [
                {"speaker": "USER", "utterance": "I want a hotel in centre."},
                {"speaker": "SYSTEM", "utterance": "We have several options."},
                {"speaker": "USER", "utterance": "With free wifi please."},
            ],
            "dialogue_id": "d1",
            "services": ["hotel"],
        },
    ])
    out = process_docs_dst(ds)
    assert len(out) == 2
    assert "context" in out.column_names
    assert "target" in out.column_names
    assert "USER: I want a hotel in centre." in out[0]["context"]
    assert "dialogue state tracker" in out[0]["context"]
    assert json.loads(out[0]["target"])["active_intent"]  # JSON parseable


# --- process_docs_generation ---
def test_process_docs_generation_unrolls_system_turns():
    """One instance per SYSTEM turn; context excludes current utterance."""
    ds = Dataset.from_list([
        {
            "turns": [
                {"speaker": "USER", "utterance": "Hi."},
                {"speaker": "SYSTEM", "utterance": "Hello! How can I help?"},
                {"speaker": "USER", "utterance": "Find a restaurant."},
                {"speaker": "SYSTEM", "utterance": "Here are some options."},
            ],
            "dialogue_id": "d1",
            "services": ["restaurant"],
        },
    ])
    out = process_docs_generation(ds)
    assert len(out) == 2
    assert out[0]["context"] == "USER: Hi."
    assert out[0]["target"] == "Hello! How can I help?"
    assert "Here are some options" not in out[0]["context"]
    assert out[1]["target"] == "Here are some options."


# --- _parse_belief_state_json ---
def test_parse_belief_state_json_valid():
    """Valid JSON parses correctly."""
    s = '{"active_intent": "find_hotel", "slot_values": {"area": "centre"}}'
    out = _parse_belief_state_json(s)
    assert out == {"active_intent": "find_hotel", "slot_values": {"area": "centre"}}


def test_parse_belief_state_json_with_prefix():
    """JSON with leading text is extracted."""
    s = 'The belief state is {"active_intent": "NONE", "slot_values": {}}'
    out = _parse_belief_state_json(s)
    assert out == {"active_intent": "NONE", "slot_values": {}}


def test_parse_belief_state_json_invalid():
    """Invalid JSON returns None."""
    assert _parse_belief_state_json("not json") is None
    assert _parse_belief_state_json("") is None


# --- _belief_states_match ---
def test_belief_states_match_exact():
    """Exact match returns True."""
    a = {"active_intent": "find_hotel", "slot_values": {"area": "centre"}}
    b = {"active_intent": "find_hotel", "slot_values": {"area": "centre"}}
    assert _belief_states_match(a, b) is True


def test_belief_states_match_slot_mismatch():
    """Different slot value returns False."""
    a = {"active_intent": "find_hotel", "slot_values": {"area": "centre"}}
    b = {"active_intent": "find_hotel", "slot_values": {"area": "east"}}
    assert _belief_states_match(a, b) is False


def test_belief_states_match_intent_mismatch():
    """Different intent returns False."""
    a = {"active_intent": "find_hotel", "slot_values": {}}
    b = {"active_intent": "find_restaurant", "slot_values": {}}
    assert _belief_states_match(a, b) is False


def test_belief_states_match_none():
    """None in either returns False."""
    a = {"active_intent": "find_hotel", "slot_values": {}}
    assert _belief_states_match(None, a) is False
    assert _belief_states_match(a, None) is False


# --- joint_goal_accuracy_fn ---
def test_joint_goal_accuracy_match():
    """Exact match returns 1.0."""
    ref = ['{"active_intent": "find_hotel", "slot_values": {"area": "centre"}}']
    pred = ['{"active_intent": "find_hotel", "slot_values": {"area": "centre"}}']
    out = joint_goal_accuracy_fn(references=ref, predictions=pred)
    assert out["joint_goal_accuracy"] == 1.0


def test_joint_goal_accuracy_mismatch():
    """Mismatch returns 0.0."""
    ref = ['{"active_intent": "find_hotel", "slot_values": {"area": "centre"}}']
    pred = ['{"active_intent": "find_hotel", "slot_values": {"area": "east"}}']
    out = joint_goal_accuracy_fn(references=ref, predictions=pred)
    assert out["joint_goal_accuracy"] == 0.0


def test_joint_goal_accuracy_malformed_pred():
    """Malformed prediction returns 0.0."""
    ref = ['{"active_intent": "find_hotel", "slot_values": {}}']
    pred = ["not valid json"]
    out = joint_goal_accuracy_fn(references=ref, predictions=pred)
    assert out["joint_goal_accuracy"] == 0.0


def test_joint_goal_accuracy_empty():
    """Empty ref or pred returns 0.0."""
    assert joint_goal_accuracy_fn(references=[], predictions=["x"])["joint_goal_accuracy"] == 0.0
    assert joint_goal_accuracy_fn(references=["x"], predictions=[])["joint_goal_accuracy"] == 0.0


# --- process_results_generation ---
def test_process_results_generation_returns_dict():
    """Returns bleu and rougeL keys."""
    doc = {"target": "Hello, how can I help you today?"}
    results = ["Hello! How may I assist you?"]
    out = process_results_generation(doc, results)
    assert "bleu" in out
    assert "rougeL" in out
    # Values are either floats (if evaluate loaded) or nan
    assert isinstance(out["bleu"], (float, type(np.nan)))
    assert isinstance(out["rougeL"], (float, type(np.nan)))


def test_process_results_generation_empty_ref():
    """Empty target returns nan."""
    doc = {"target": ""}
    out = process_results_generation(doc, ["pred"])
    assert np.isnan(out["bleu"])
    assert np.isnan(out["rougeL"])
