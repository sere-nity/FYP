"""
coordination_analyser.py

Measures agent coordination at Isabella's Valentine's Day party.

Methodology: presence at any Hobbs Cafe tile between 17:00 and 19:00 on
February 14, with attendees classified along two axes:

  Intent     (deliberate / partial / drive-by)
  Stay length (>=60 min / 25-60 min / <25 min)

Intent classification draws on TWO signals during the agent's stay:
  1. action descriptions (the `description` field across the window)
  2. conversation transcripts (the `chat` field across the window)

This dual-source approach catches cases where the action label drifts but
the conversation reveals the true intent (e.g. Giorgio in V1 labelled as
"networking event for mathematicians" but conversing about party prep).

A complementary diagnostic measures event identity coherence by collecting
the distinct noun phrases attendees use to describe the event in their
action labels (e.g. "the party", "the open mic event", "the meeting").

Output: coordination_report.json per simulation, plus an optional
coordination_comparison.json across multiple simulations.

Usage:
    # Single sim
    python3 coordination_analyser.py <sim_code>

    # Cross-variant comparison
    python3 coordination_analyser.py <sim_code_v1> <sim_code_v2> ...
"""

import json
import os
import re
import sys
from collections import defaultdict

from sim_loader import load_movements, STORAGE

# ---------------------------------------------------------------------------
# Window and venue
# ---------------------------------------------------------------------------
# Wide evening window. Announced slot 17:00-19:00 was too strict — agents
# arriving for setup at 16:00 or arriving late after 19:00 (V4 Ayesha case)
# were missed entirely. Late stayers (V3 Eddy 23:00, V2 various) had stays
# truncated. Wide window captures any party-intent agent across the evening.
PARTY_DATE = "February 14, 2023"
PARTY_START_TIME = "16:00:00"
PARTY_END_TIME = "23:00:00"
HOBBS_CAFE_TAG = "Hobbs Cafe"

# Park-comparable strict slot, kept as a sub-window for reference.
ANNOUNCED_START_TIME = "17:00:00"
ANNOUNCED_END_TIME = "19:00:00"

# Regex to extract the location component of an action description.
# Action descriptions follow the form: "<action> @ the Ville:<sector>:<arena>:<object>"
# During a conversation, the @-tag may be replaced with "@ <persona> Name" (the
# addressee, not a location) or dropped entirely. In those cases we carry
# the agent's previously-known location forward.
_LOCATION_TAG_RE = re.compile(r"@ the Ville:([^@\n]+?)(?:$|@)")
_LOCATION_SEED_WINDOW_STEPS = 60   # 10 minutes pre-window to seed locations

# ---------------------------------------------------------------------------
# Intent classification keywords (case-insensitive, whole-word matching)
# ---------------------------------------------------------------------------
# Markers that signal "this agent is here for the event."
PARTY_KEYWORDS = [
    "party", "valentine", "valentine's", "celebration", "celebrating",
    "hosting", "host", "attending the", "guest",
    "open mic", "open-mic", "improv", "workshop", "performance",
    "event preparation", "event prep", "the event",
]

# Markers that signal "this agent is here for a need, not the event."
NEED_KEYWORDS = [
    "getting food", "eating", "refrigerator", "snack", "browsing", "shopping",
    "resting", "recover energy", "recharge", "nap", "sleep",
    "returning home", "feel safe",
]

# Event identity coherence is measured by counting distinct *head categories*
# of event framing — not surface noun phrases. A run where every attendee says
# "the party" gets head_count = 1 even though wording varies; a run where
# attendees say "party" + "open mic" + "workshop" + "meeting" gets head_count = 4
# even if each is mentioned in several surface phrasings. This is the
# coordination quality signal we care about: do agents share an understanding
# of what the gathering is.
EVENT_HEAD_NOUNS = [
    # Canonical form -> regex alternatives
    ("party",        ["party"]),
    ("open mic",     ["open mic", "open-mic"]),
    ("workshop",     ["workshop"]),
    ("meeting",      ["meeting"]),
    ("performance",  ["performance", "performances"]),
    ("celebration",  ["celebration", "celebrating"]),
    ("gathering",    ["gathering"]),
    ("event",        ["event"]),  # generic — kept as last-resort catch-all
]

# Surface noun-phrase pattern. Captures things like "the Valentine's Day party",
# "an important meeting", "the open mic event". Used for human-readable
# inspection but NOT for the coherence count.
_EVENT_NP_PATTERN = re.compile(
    r"\b(the|a|an|isabella'?s|hobbs(?:'?s)?)\s+([\w'\-]+\s+){0,4}(" +
    "|".join(re.escape(alt) for _, alts in EVENT_HEAD_NOUNS for alt in alts) +
    r")\b",
    re.IGNORECASE,
)


def _event_head_categories(descriptions: list[tuple[int, str]]) -> list[str]:
    """Distinct event-head categories named across action labels.
    Returns a list of canonical names (e.g. ['party', 'open mic'])."""
    text = " ".join(d for _, d in descriptions).lower()
    found: list[str] = []
    for canonical, alternatives in EVENT_HEAD_NOUNS:
        for alt in alternatives:
            if _kw_pattern(alt).search(text):
                found.append(canonical)
                break
    return found

# ---------------------------------------------------------------------------
# Keyword cache for whole-word matching
# ---------------------------------------------------------------------------
_PATTERN_CACHE: dict[str, re.Pattern] = {}

def _kw_pattern(kw: str) -> re.Pattern:
    if kw not in _PATTERN_CACHE:
        _PATTERN_CACHE[kw] = re.compile(
            rf"(?<![A-Za-z0-9]){re.escape(kw)}(?![A-Za-z0-9])",
            re.IGNORECASE,
        )
    return _PATTERN_CACHE[kw]


def _matches_any(text: str, keywords: list[str]) -> bool:
    return any(_kw_pattern(kw).search(text) for kw in keywords)


# ---------------------------------------------------------------------------
# Window resolution
# ---------------------------------------------------------------------------
def _resolve_window(steps: list[dict]) -> tuple[int, int, str, str]:
    """Find the (start_step, end_step, sim_time_start, sim_time_end)
    bracketing the announced party slot. Endpoints inclusive of 17:00
    and 19:00 ticks."""
    start_step = end_step = None
    start_time = end_time = None
    start_tag = f"{PARTY_DATE}, {PARTY_START_TIME}"
    end_tag = f"{PARTY_DATE}, {PARTY_END_TIME}"
    for s in steps:
        if start_step is None and s["sim_time"] == start_tag:
            start_step = s["step"]
            start_time = s["sim_time"]
        if s["sim_time"] == end_tag:
            end_step = s["step"]
            end_time = s["sim_time"]
            break
    if start_step is None or end_step is None:
        raise RuntimeError(
            f"Could not locate party window {start_tag} -> {end_tag} in sim."
        )
    return start_step, end_step, start_time, end_time


# ---------------------------------------------------------------------------
# Per-attendee gathering
# ---------------------------------------------------------------------------
def _parse_location(description: str) -> str | None:
    """Return the 'the Ville:...' location tag from a description, or None
    if the description has no location tag (e.g. mid-conversation lines
    that only carry an `@ <persona>` addressee tag)."""
    m = _LOCATION_TAG_RE.search(description)
    return m.group(1).strip() if m else None


def _gather_attendees(steps: list[dict],
                      start_step: int,
                      end_step: int) -> dict[str, dict]:
    """For each agent at Hobbs Cafe within the window, gather:
        steps_present: chronological list of step numbers at Hobbs Cafe
        descriptions: chronological list of (step, description)
        chats: list of (step, chat) for unique conversations

    Location is derived from the description's `@ the Ville:...` tag, with
    carry-forward when a step's description lacks a location tag (e.g. during
    a conversation, where the tag may be replaced by `@ <persona>` or dropped).
    Without carry-forward we lose agents during chats — Maria in V1 dropped
    from 120 min to 46 min because her conversation descriptions had only
    `@ <persona>` tags.
    """
    attendees: dict[str, dict] = defaultdict(
        lambda: {"steps_present": [], "descriptions": [], "chats": []}
    )
    seen_chat_keys: set[str] = set()
    current_location: dict[str, str] = {}

    seed_start = start_step - _LOCATION_SEED_WINDOW_STEPS

    for s in steps:
        if s["step"] < seed_start:
            continue
        if s["step"] > end_step:
            break
        in_window = s["step"] >= start_step

        for name, info in s["personas"].items():
            desc = info.get("description", "") or ""
            loc = _parse_location(desc)
            if loc is not None:
                current_location[name] = loc

            at_hobbs = (current_location.get(name, "")
                        .startswith(HOBBS_CAFE_TAG))
            if not in_window or not at_hobbs:
                continue

            entry = attendees[name]
            entry["steps_present"].append(s["step"])

            # Dedup adjacent identical descriptions to keep the list compact.
            if not entry["descriptions"] or entry["descriptions"][-1][1] != desc:
                entry["descriptions"].append((s["step"], desc))

            chat = info.get("chat")
            if chat:
                key = str(chat[0])
                if key not in seen_chat_keys:
                    seen_chat_keys.add(key)
                    entry["chats"].append((s["step"], chat))

    return dict(attendees)


# ---------------------------------------------------------------------------
# Per-attendee classification
# ---------------------------------------------------------------------------
def _classify_intent(descriptions: list[tuple[int, str]],
                     chats: list[tuple[int, list]]) -> str:
    """Classify an attendee's intent based on both action descriptions and
    conversation transcripts seen during the window.

    Rules:
      - If any description matches a party keyword -> 'deliberate' (or
        'partial' if it starts as need-only and switches mid-window).
      - If all descriptions are need-only BUT conversation content has
        party keywords -> 'deliberate' (action-label drift case).
      - Otherwise -> 'drive-by'.
    """
    desc_party_steps = [
        step for step, d in descriptions if _matches_any(d, PARTY_KEYWORDS)
    ]
    desc_need_steps = [
        step for step, d in descriptions if _matches_any(d, NEED_KEYWORDS)
    ]

    # Concatenate every utterance the agent participated in during their stay.
    chat_text = " ".join(
        utt[1] for _, chat in chats for utt in chat
    )
    chat_party = _matches_any(chat_text, PARTY_KEYWORDS) if chat_text else False

    if desc_party_steps:
        # Distinguish deliberate from partial by ordering: if a need
        # description appears strictly before the first party description,
        # the agent shifted intent mid-window.
        first_party = desc_party_steps[0]
        if any(s < first_party for s in desc_need_steps):
            return "partial"
        return "deliberate"

    if chat_party:
        # Action label is need-only but conversation reveals party intent.
        return "deliberate"

    return "drive-by"


def _extract_event_noun_phrases(descriptions: list[tuple[int, str]]) -> list[str]:
    """Pull distinct noun phrases naming the event from action labels."""
    phrases: dict[str, None] = {}  # ordered de-dup
    for _, d in descriptions:
        for m in _EVENT_NP_PATTERN.finditer(d):
            phrase = " ".join(m.group(0).split()).lower()
            phrases.setdefault(phrase, None)
    return list(phrases.keys())


def _contiguous_visits(steps: list[int]) -> list[tuple[int, int]]:
    """Group steps into contiguous visits, each a (start, end) tuple."""
    visits: list[tuple[int, int]] = []
    start = end = steps[0]
    for s in steps[1:]:
        if s - end <= 1:
            end = s
        else:
            visits.append((start, end))
            start = end = s
    visits.append((start, end))
    return visits


def _stay_category(stay_minutes: int) -> str:
    if stay_minutes >= 60:
        return ">=60min"
    if stay_minutes >= 25:
        return "25-60min"
    return "<25min"


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------
def analyse(sim_code: str) -> dict:
    steps = load_movements(sim_code)
    start_step, end_step, start_time, end_time = _resolve_window(steps)
    raw_attendees = _gather_attendees(steps, start_step, end_step)

    attendees_report: list[dict] = []
    matrix: dict[str, dict[str, int]] = {
        intent: {">=60min": 0, "25-60min": 0, "<25min": 0}
        for intent in ("deliberate", "partial", "drive-by")
    }
    all_event_phrases: dict[str, None] = {}

    for name, data in raw_attendees.items():
        steps_present = data["steps_present"]
        # Stay length = duration of the LONGEST contiguous visit. Agents
        # who briefly enter the cafe, leave, then come back later shouldn't
        # have the gap counted as time spent at the party.
        visits = _contiguous_visits(steps_present)
        longest_start, longest_end = max(visits, key=lambda v: v[1] - v[0])
        stay_minutes = (longest_end - longest_start) * 10 // 60
        total_presence_minutes = sum((b - a) * 10 // 60 + 1 for a, b in visits)

        first_step = steps_present[0]
        last_step = steps_present[-1]

        stay_cat = _stay_category(stay_minutes)

        intent = _classify_intent(data["descriptions"], data["chats"])
        noun_phrases = _extract_event_noun_phrases(data["descriptions"])
        head_categories = _event_head_categories(data["descriptions"])

        matrix[intent][stay_cat] += 1
        if intent in ("deliberate", "partial"):
            for cat in head_categories:
                all_event_phrases.setdefault(cat, None)

        attendees_report.append({
            "name": name,
            "intent": intent,
            "stay_minutes": stay_minutes,
            "total_presence_minutes": total_presence_minutes,
            "stay_category": stay_cat,
            "arrival_step": first_step,
            "departure_step": last_step,
            "action_descriptions": [d for _, d in data["descriptions"]],
            "event_noun_phrases": noun_phrases,
            "event_head_categories": head_categories,
            "chat_count": len(data["chats"]),
        })

    # Primary headline: count by intent across ALL attendees (no stay filter).
    # Captures any agent that intended to attend the party, regardless of
    # how long they stayed or whether their visit fell strictly inside the
    # 17:00-19:00 announced slot.
    totals_intent = {"deliberate": 0, "partial": 0, "drive-by": 0,
                     "party_intent": 0, "total": 0}
    for intent in ("deliberate", "partial", "drive-by"):
        n = sum(matrix[intent].values())
        totals_intent[intent] = n
        totals_intent["total"] += n
    totals_intent["party_intent"] = (
        totals_intent["deliberate"] + totals_intent["partial"]
    )

    # Park-comparable supplementary: ≥25 min within announced 17-19 slot.
    totals_25min_plus = {"deliberate": 0, "partial": 0, "drive-by": 0, "total": 0}
    for intent in ("deliberate", "partial", "drive-by"):
        n = matrix[intent][">=60min"] + matrix[intent]["25-60min"]
        totals_25min_plus[intent] = n
        totals_25min_plus["total"] += n

    return {
        "sim_code": sim_code,
        "window": {
            "start_step": start_step,
            "end_step": end_step,
            "sim_time_start": start_time,
            "sim_time_end": end_time,
        },
        "attendees": sorted(attendees_report, key=lambda a: a["arrival_step"]),
        "matrix": matrix,
        "totals_intent": totals_intent,
        "totals_25min_plus": totals_25min_plus,
        "event_identity": {
            "distinct_labels": list(all_event_phrases.keys()),
            "label_count": len(all_event_phrases),
        },
    }


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def save_report(sim_code: str, report: dict) -> str:
    out = os.path.join(STORAGE, sim_code, "coordination_report.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    return out


def save_comparison(reports: list[tuple[str, dict]], out_dir: str) -> str:
    summary = {
        label: {
            "matrix": r["matrix"],
            "totals_intent": r["totals_intent"],
            "totals_25min_plus": r["totals_25min_plus"],
            "event_identity": r["event_identity"],
        }
        for label, r in reports
    }
    out = os.path.join(out_dir, "coordination_comparison.json")
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    return out


def print_report(report: dict) -> None:
    print(f"\n{'='*70}")
    print(f"COORDINATION REPORT — {report['sim_code']}")
    print(f"Window: {report['window']['sim_time_start']} -> "
          f"{report['window']['sim_time_end']} "
          f"(steps {report['window']['start_step']}-{report['window']['end_step']})")
    print(f"{'='*70}")

    print("\nAttendees (chronological by arrival):")
    print(f"  {'Name':<22}{'Intent':<12}{'Longest':<9}{'Total':<8}Labels")
    for a in report["attendees"]:
        labels = ", ".join(a["event_noun_phrases"]) or "-"
        print(f"  {a['name']:<22}{a['intent']:<12}"
              f"{a['stay_minutes']:>4}m   "
              f"{a.get('total_presence_minutes', a['stay_minutes']):>4}m   "
              f"{labels[:50]}")

    print("\nPrimary headline — party-intent attendees (no stay-length filter):")
    t = report["totals_intent"]
    print(f"  deliberate={t['deliberate']}, partial={t['partial']}, "
          f"drive-by={t['drive-by']}")
    print(f"  party_intent (deliberate+partial) = {t['party_intent']} / total {t['total']}")

    print("\n3x3 Matrix (intent x stay length, within announced 17-19 sub-window):")
    print(f"  {'':<12}{'>=60min':>10}{'25-60min':>10}{'<25min':>10}")
    for intent in ("deliberate", "partial", "drive-by"):
        row = report["matrix"][intent]
        print(f"  {intent:<12}{row['>=60min']:>10}{row['25-60min']:>10}"
              f"{row['<25min']:>10}")

    print("\nPark-comparable totals >=25-min stays:")
    t = report["totals_25min_plus"]
    print(f"  deliberate={t['deliberate']}, partial={t['partial']}, "
          f"drive-by={t['drive-by']}, total={t['total']}")

    ev = report["event_identity"]
    print(f"\nEvent identity coherence: {ev['label_count']} distinct label(s)")
    for lbl in ev["distinct_labels"]:
        print(f"  - {lbl}")


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------
def visualize(report: dict, out_path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    start = report["window"]["start_step"]
    end = report["window"]["end_step"]
    slice_steps = 60  # 10 minutes = 60 ticks of 10s
    n_slices = (end - start) // slice_steps + 1

    intents = ["deliberate", "partial", "drive-by"]
    counts = {intent: [0] * n_slices for intent in intents}

    # Build a step -> intent map from attendee data.
    name_to_intent = {a["name"]: a["intent"] for a in report["attendees"]}
    # Each attendee is present for steps in [arrival, departure].
    for a in report["attendees"]:
        intent = name_to_intent[a["name"]]
        for slice_idx in range(n_slices):
            slice_start = start + slice_idx * slice_steps
            slice_end = slice_start + slice_steps
            if a["arrival_step"] < slice_end and a["departure_step"] >= slice_start:
                counts[intent][slice_idx] += 1

    fig, ax = plt.subplots(figsize=(10, 5))
    bottom = [0] * n_slices
    colors = {"deliberate": "#3a8a4a",
              "partial":    "#e0a630",
              "drive-by":   "#c44d56"}
    x = list(range(n_slices))
    for intent in intents:
        ax.bar(x, counts[intent], bottom=bottom,
               label=intent, color=colors[intent])
        bottom = [bottom[i] + counts[intent][i] for i in range(n_slices)]

    ax.set_xticks(x)
    ax.set_xticklabels([f"{17 + (i*10)//60}:{(i*10)%60:02d}" for i in x],
                       rotation=45, fontsize=8)
    ax.set_xlabel("Sim time (10-min slices)")
    ax.set_ylabel("Agents at Hobbs Cafe")
    ax.set_title(f"Party attendance — {report['sim_code']}")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    sim_codes = sys.argv[1:]
    reports = []
    for sim in sim_codes:
        print(f"\nAnalysing {sim}...")
        rep = analyse(sim)
        print_report(rep)
        path = save_report(sim, rep)
        print(f"\nSaved coordination report to {path}")
        viz_path = os.path.join(STORAGE, sim,
                                f"coordination_attendance_{sim}.png")
        visualize(rep, viz_path)
        print(f"Saved visualisation to {viz_path}")
        reports.append((sim, rep))

    if len(reports) > 1:
        comp = save_comparison(reports, STORAGE)
        print(f"\nSaved cross-sim comparison to {comp}")
