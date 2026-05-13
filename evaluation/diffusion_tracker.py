"""
diffusion_tracker.py

Tracks information diffusion across a simulation run.
Specifically: when does each agent first become aware of the Valentine's Day party?

Methodology: scan conversations.json (the deduplicated conversation log) for
mentions of seeded topic keywords. The first conversation in which an agent
participates that mentions the topic marks their first awareness. The initiator
is treated as aware at conversation start; non-initiators are inferred to have
learned during that conversation.

Requires conversations.json to exist (produced by extract_conversations.py).
If missing, this script will produce it automatically.

Output: diffusion_report.json

Usage:
    python3 diffusion_tracker.py <sim_code>
    python3 diffusion_tracker.py base_the_ville_n25_v1_day2_r4
"""

import json
import os
import sys

from sim_loader import get_persona_names, STORAGE

# Topic detection uses compound matching: a conversation must contain markers
# from AT LEAST TWO of the listed marker categories. This avoids false positives
# from single ambiguous words (e.g. a generic "Happy Valentine's Day" greeting,
# or any community "campaign" being mistaken for the mayoral race).

PARTY_MARKERS = {
    "host_or_venue": ["isabella", "hobbs"],
    "event_type":    ["party"],
}
# A conversation counts as "about Isabella's specific party" only if it mentions
# BOTH (the host or venue) AND the event word. This excludes:
#   - generic "Happy Valentine's Day!" greetings (no party word)
#   - LLM-confabulated parallel Valentine's events ("Valentine's open mic event",
#     "Valentine's AR collaboration") — these don't mention Isabella or Hobbs
#   - mentions of Isabella outside the party context (e.g. coffee orders) —
#     these don't mention "party"
# The "valentine"/"feb 14" markers were removed because the daily-planning
# prompt includes the calendar date "Today is February 14, 2023", causing
# the planner LLM to confabulate Valentine's-themed activities from
# pretraining without any genuine information transmission.

MAYOR_MARKERS = {
    "candidate": ["sam moore", "sam"],
    "office":    ["mayor", "mayoral", "candidacy", "running for"],
}
# A conversation counts as "about Sam's specific candidacy" only if it mentions
# BOTH Sam (the candidate) AND an office/candidacy marker. The five pre-seeded
# "election-curious" agents (Adam, Giorgio, John, Latoya, Yuriko) start with
# "curious about who will be running for the local mayor election" in their
# profile — they know there's an election, not that Sam is running. Requiring
# Sam's name ensures we measure "knows Sam is the candidate", not just "knows
# there's an election".
# Removed broader political words ("election", "candidate", "campaign") because
# they can match the seed phrasing about a generic upcoming election.

# Backwards-compatible flat lists (used elsewhere in the code path).
AWARENESS_KEYWORDS = sum(PARTY_MARKERS.values(), [])
MAYOR_KEYWORDS = sum(MAYOR_MARKERS.values(), [])


import re

# Word-boundary match cache — avoid recompiling the same regex per call.
_PATTERN_CACHE: dict[str, re.Pattern] = {}

def _kw_pattern(kw: str) -> re.Pattern:
    """
    Build a word-boundary regex for a keyword. Multi-word keywords like
    "valentine's day" or "running for" are matched as phrases. Single-word
    keywords use \\b on both sides so 'sam' won't match 'sample' and
    'election' won't match 'selection'.
    """
    if kw not in _PATTERN_CACHE:
        # Treat apostrophes and spaces as literal; anchor with word boundaries.
        # \b doesn't work cleanly around apostrophes, so use lookarounds.
        escaped = re.escape(kw)
        pattern = rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])"
        _PATTERN_CACHE[kw] = re.compile(pattern, re.IGNORECASE)
    return _PATTERN_CACHE[kw]


def _mentions_compound(text: str, markers: dict, min_categories: int = 2) -> bool:
    """
    Returns True iff `text` matches at least `min_categories` distinct marker
    categories. Each keyword is matched as a whole word/phrase (no substring
    matches: 'sam' will not match 'sample').
    """
    matched_categories = sum(
        1 for kws in markers.values()
        if any(_kw_pattern(kw).search(text) for kw in kws)
    )
    return matched_categories >= min_categories


def _mentions(text: str, keywords) -> bool:
    """
    Dispatch helper. If `keywords` is a dict, treat it as compound markers.
    If it's a list, require at least one keyword (with word-boundary match).
    """
    if isinstance(keywords, dict):
        return _mentions_compound(text, keywords)
    return any(_kw_pattern(kw).search(text) for kw in keywords)


def _mentions_party(text: str) -> bool:
    return _mentions_compound(text, PARTY_MARKERS)


def _mentions_mayor(text: str) -> bool:
    return _mentions_compound(text, MAYOR_MARKERS)


def _load_conversations(sim_code: str) -> list[dict]:
    """
    Load conversations.json. If it doesn't exist, build it via
    extract_conversations.py.
    """
    conv_path = os.path.join(STORAGE, sim_code, "conversations.json")
    if not os.path.exists(conv_path):
        print(f"conversations.json missing for {sim_code}, extracting now...")
        from extract_conversations import extract_conversations, save_conversations
        convos = extract_conversations(sim_code)
        save_conversations(sim_code, convos)
    with open(conv_path) as f:
        return json.load(f)


def track_diffusion(final_sim_code: str,
                    keywords: list[str] = None,
                    topic_label: str = "party") -> dict:
    """
    Returns:
    {
        "n_agents": int,
        "topic": str,
        "first_awareness": {
            "Isabella Rodriguez": {"step": int, "sim_time": str, "method": "initiator"},
            "Klaus Mueller":      {"step": int, "sim_time": str, "method": "chat"},
            ...
        },
        "diffusion_timeline": [
            {"step": int, "sim_time": str, "newly_aware": [str], "total_aware": int,
             "pct_aware": float},
            ...
        ],
        "transmission_graph": [
            {"from": str, "to": str, "step": int, "sim_time": str}
        ],
        "checkpoints": {
            "24h": {"aware_agents": [...], "count": int, "pct": float, "available": bool},
            "48h": {...}, "72h": {...}
        }
    }
    """
    if keywords is None:
        keywords = AWARENESS_KEYWORDS

    conversations = _load_conversations(final_sim_code)
    persona_names = get_persona_names(final_sim_code)
    n_agents = len(persona_names)

    # Sort chronologically (extract_conversations preserves step order, but be safe)
    conversations = sorted(conversations, key=lambda c: c["step"])

    first_awareness: dict = {}
    transmission_graph: list = []
    diffusion_timeline: list = []
    prev_aware_count = 0

    for convo in conversations:
        full_text = " ".join(u["text"] for u in convo["utterances"])
        if not _mentions(full_text, keywords):
            continue

        step = convo["step"]
        sim_time = convo["sim_time"]
        initiator = convo["initiator"]
        participants = convo["participants"]
        newly_aware = []

        # If anyone in this conversation already knew, treat them as the teller
        # and EVERYONE else (including the conversation initiator) as a learner
        # via "chat". The conversation initiator is the speaker order, not the
        # information source.
        prior_aware = [p for p in participants if p in first_awareness]

        if prior_aware:
            teller = prior_aware[0]
            for participant in participants:
                if participant in first_awareness:
                    continue
                first_awareness[participant] = {
                    "step": step, "sim_time": sim_time, "method": "chat"
                }
                newly_aware.append(participant)
                transmission_graph.append({
                    "from": teller, "to": participant,
                    "step": step, "sim_time": sim_time,
                })
        else:
            # Nobody in this conversation was previously known to be aware.
            # The initiator is our best-guess source — this typically indicates
            # awareness leaked in via an untracked path (e.g., the agent's
            # planner/reflection accessed a memory we didn't catch in a prior
            # conversation, or a conversation phrasing slipped past the keyword
            # filter). The initiator gets method="initiator" and others get
            # method="chat" with an edge from the initiator.
            if initiator not in first_awareness:
                first_awareness[initiator] = {
                    "step": step, "sim_time": sim_time, "method": "initiator"
                }
                newly_aware.append(initiator)
            for participant in participants:
                if participant == initiator or participant in first_awareness:
                    continue
                first_awareness[participant] = {
                    "step": step, "sim_time": sim_time, "method": "chat"
                }
                newly_aware.append(participant)
                transmission_graph.append({
                    "from": initiator, "to": participant,
                    "step": step, "sim_time": sim_time,
                })

        if newly_aware:
            diffusion_timeline.append({
                "step": step,
                "sim_time": sim_time,
                "newly_aware": newly_aware,
                "total_aware": len(first_awareness),
                "pct_aware": round(len(first_awareness) / n_agents * 100, 1),
            })
            prev_aware_count = len(first_awareness)

    # Snapshot at 24h/48h/72h for comparison with Park et al.
    # Use the simulation's actual final step (from meta.json), not the last
    # conversation step — agents may stop talking before the sim ends.
    meta_path = os.path.join(STORAGE, final_sim_code, "reverie", "meta.json")
    with open(meta_path) as f:
        sim_max_step = json.load(f)["step"]
    checkpoint_steps = {"24h": 8640, "48h": 17280, "72h": 25920}
    checkpoints = {}
    for label, target_step in checkpoint_steps.items():
        aware_at = [p for p, v in first_awareness.items() if v["step"] <= target_step]
        checkpoints[label] = {
            "aware_agents": aware_at,
            "count": len(aware_at),
            "pct": round(len(aware_at) / n_agents * 100, 1),
            "available": target_step <= sim_max_step,
        }

    return {
        "n_agents": n_agents,
        "topic": topic_label,
        "first_awareness": first_awareness,
        "diffusion_timeline": diffusion_timeline,
        "transmission_graph": transmission_graph,
        "checkpoints": checkpoints,
    }


def print_report(report: dict):
    print(f"\n{'='*60}")
    print(f"INFORMATION DIFFUSION REPORT — topic: {report.get('topic', 'party')}")
    print(f"{'='*60}")
    print(f"Total agents: {report['n_agents']}")
    print(f"\nFirst awareness per agent:")
    for persona, info in sorted(report["first_awareness"].items(),
                                key=lambda x: x[1]["step"]):
        print(f"  {persona:25s} step {info['step']:5d} | {info['sim_time']} | via {info['method']}")

    print(f"\nDiffusion timeline:")
    for event in report["diffusion_timeline"]:
        print(f"  {event['sim_time']} — {event['newly_aware']} "
              f"({event['total_aware']}/{report['n_agents']} = {event['pct_aware']}%)")

    print(f"\nCheckpoint awareness:")
    for label, data in report["checkpoints"].items():
        if data["available"]:
            print(f"  {label}: {data['count']}/{report['n_agents']} agents "
                  f"({data['pct']}%) aware")
        else:
            print(f"  {label}: simulation did not reach this point")

    if report["transmission_graph"]:
        print(f"\nTransmission graph:")
        for t in report["transmission_graph"]:
            print(f"  {t['from']} → {t['to']} at {t['sim_time']}")


def save_report(final_sim_code: str, report: dict, suffix: str = ""):
    fname = f"diffusion_report{('_' + suffix) if suffix else ''}.json"
    out_path = os.path.join(STORAGE, final_sim_code, fname)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved diffusion report to {out_path}")


def visualize_diffusion(report: dict, out_path: str = None):
    """
    Produces two figures:
      1. S-curve: % agents aware over simulation steps
      2. Transmission graph: directed arrows showing who told whom
    """
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        import networkx as nx
    except ImportError:
        print("visualize_diffusion: matplotlib/networkx not installed, skipping.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax1 = axes[0]
    timeline = report["diffusion_timeline"]
    n = report["n_agents"]

    if timeline:
        steps = [0] + [e["step"] for e in timeline]
        pcts  = [0.0] + [e["pct_aware"] for e in timeline]
        # Extend the flat tail all the way to the last sim step so the plot
        # makes clear that awareness plateaued rather than the data ending.
        sim_end_step = max(
            (cp_step for cp_step, cp in zip(
                {"24h": 8640, "48h": 17280, "72h": 25920}.values(),
                report["checkpoints"].values()
            ) if cp["available"]),
            default=timeline[-1]["step"] + 1
        )
        steps.append(sim_end_step)
        pcts.append(pcts[-1])

        ax1.step(steps, pcts, where="post", color="#e05c4b", linewidth=2)
        ax1.fill_between(steps, pcts, step="post", alpha=0.15, color="#e05c4b")

        for e in timeline:
            label = ", ".join(a.split()[0] for a in e["newly_aware"])
            ax1.annotate(label, xy=(e["step"], e["pct_aware"]),
                         fontsize=7, ha="left", va="bottom",
                         xytext=(4, 2), textcoords="offset points")

        for label, cp in report["checkpoints"].items():
            target = {"24h": 8640, "48h": 17280, "72h": 25920}[label]
            if cp["available"]:
                ax1.axvline(target, linestyle="--", linewidth=0.8, color="grey")
                ax1.text(target + 50, 5, label, fontsize=8, color="grey")

    ax1.set_xlabel("Simulation step")
    ax1.set_ylabel(f"% agents aware of {report.get('topic', 'topic')}")
    ax1.set_ylim(0, 105)
    ax1.set_title(f"Information Diffusion — {report.get('topic', 'topic')}")
    ax1.grid(True, alpha=0.3)

    ax2 = axes[1]
    G = nx.DiGraph()
    tx = report.get("transmission_graph", [])

    method_color = {
        "initiator": "#e05c4b",
        "chat": "#4b9cd3",
        "unknown": "#aaaaaa",
    }
    for persona, info in report["first_awareness"].items():
        G.add_node(persona, method=info["method"])
    for t in tx:
        G.add_edge(t["from"], t["to"], step=t["step"])

    node_colors = [method_color.get(G.nodes[n].get("method", "unknown"), "#aaaaaa")
                   for n in G.nodes]

    if len(G.nodes) > 0:
        pos = nx.spring_layout(G, seed=42, k=2.5)
        nx.draw_networkx_nodes(G, pos, ax=ax2, node_color=node_colors,
                               node_size=600, alpha=0.9)
        nx.draw_networkx_labels(G, pos, ax=ax2, font_size=6,
                                labels={n: n.split()[0] for n in G.nodes})
        if G.edges:
            nx.draw_networkx_edges(G, pos, ax=ax2, arrows=True,
                                   arrowsize=15, edge_color="#555",
                                   connectionstyle="arc3,rad=0.1")
    else:
        ax2.text(0.5, 0.5, "No transmission data", ha="center", va="center",
                 transform=ax2.transAxes)

    patches = [mpatches.Patch(color=c, label=m) for m, c in method_color.items()
               if m != "unknown"]
    ax2.legend(handles=patches, fontsize=8, loc="upper left")
    ax2.set_title("Transmission Graph")
    ax2.axis("off")

    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"Saved diffusion visualization to {out_path}")
    else:
        plt.show()
    plt.close()


if __name__ == "__main__":
    sim = sys.argv[1] if len(sys.argv) > 1 else "base_the_ville_n25_v1_day2_r4"
    topic = sys.argv[2] if len(sys.argv) > 2 else "party"

    if topic == "party":
        keywords, label = PARTY_MARKERS, "valentine_party"
    elif topic == "mayor":
        keywords, label = MAYOR_MARKERS, "mayor_candidacy"
    else:
        raise ValueError(f"Unknown topic '{topic}'. Use 'party' or 'mayor'.")

    print(f"Tracking diffusion in: {sim} (topic={label})")
    report = track_diffusion(sim, keywords=keywords, topic_label=label)
    print_report(report)
    save_report(sim, report, suffix=label)
    viz_path = os.path.join(STORAGE, sim, f"diffusion_visualization_{label}.png")
    visualize_diffusion(report, out_path=viz_path)
