"""
provenance_tracker.py

Traces information transmission across the simulation by walking each agent's
ConceptNode provenance chain backward to the source conversation that informed
them. Builds a directed transmission graph and an awareness S-curve from
ground-truth memory data — no log heuristics, no guessing direction from
speaker order.

Algorithm
---------
For each agent A:
  1. Find A's earliest topic-relevant ConceptNode (by `created` timestamp).
     Topic-relevance is determined by either:
       (a) compound keyword match on node `description` (fast, deterministic
           but noisy — falls back to this if no hallucination_report.json
           is available), OR
       (b) the LLM-tagged `matching_nodes` list from hallucination_report.json
           (rigorous; piggybacks on the hallucination check that's already
           part of Park's protocol).

  2. Branch on node type:
     - chat node:    `filling` is the full dialogue. Other speakers in
                     the dialogue are the candidate tellers.
     - thought node: `filling` is a list of source node IDs. Walk the DAG
                     backward, depth-first, until we hit a chat node.
                     Use that chat node as the source.
     - event node:   No conversational source — flag as "observed" /
                     "non-conversational awareness".

  3. Among the candidate tellers from the source chat, pick the one whose
     own earliest topic-relevant node is older than A's. That's the teller.
     If no candidate has an earlier node (and A is not the seeded source),
     flag as "spontaneous emergence" — A learned via an untraceable path
     (planner leakage, etc.).

Outputs
-------
- transmission graph: list of {from, to, source_node, sim_time}
- first_awareness:    {persona: {step_or_time, method, source_node}}
- s-curve:            list of {sim_time, total_aware, pct_aware}

Usage
-----
  python3 provenance_tracker.py <sim_code> [topic]
  python3 provenance_tracker.py base_the_ville_n25_v1_4.1mini_r5 party
  python3 provenance_tracker.py base_the_ville_n25_v2_4.1mini mayor
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import sys

from sim_loader import get_persona_names, STORAGE
from diffusion_tracker import (
    PARTY_MARKERS, MAYOR_MARKERS, _mentions_compound,
)

# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------

def _load_agent_nodes(sim_code: str, persona: str) -> dict:
    """Load nodes.json for a single persona. Returns {node_id: node_dict}."""
    path = os.path.join(
        STORAGE, sim_code, "personas", persona,
        "bootstrap_memory", "associative_memory", "nodes.json"
    )
    with open(path) as f:
        return json.load(f)


_BASE_SIM_CACHE: dict[str, str] = {}

def _find_base_sim(sim_code: str) -> str:
    """
    Walk back through fork_sim_code links to find the original (base) sim.
    Cycle-safe — stops if a sim points to itself or to a sim already seen.

    If the chain breaks because an intermediate fork folder was cleaned up
    (parent meta.json missing), fall back to a TRUE base sim (one whose
    fork_sim_code == self) whose persona set matches sim_code's. This
    handles the common case where intermediate continuation forks were
    deleted but the original base seed is still on disk.
    """
    if sim_code in _BASE_SIM_CACHE:
        return _BASE_SIM_CACHE[sim_code]
    curr = sim_code
    visited = set()
    reached_self_fork = False
    while curr and curr not in visited:
        visited.add(curr)
        meta_path = os.path.join(STORAGE, curr, "reverie", "meta.json")
        if not os.path.exists(meta_path):
            break
        with open(meta_path) as f:
            meta = json.load(f)
        parent = meta.get("fork_sim_code", "")
        if not parent or parent == curr or parent in visited:
            reached_self_fork = True
            break
        if not os.path.exists(os.path.join(STORAGE, parent, "reverie", "meta.json")):
            # Intermediate fork missing. Try fallback below.
            break
        curr = parent

    if not reached_self_fork:
        # Try to find a true base sim with matching persona set.
        try:
            with open(os.path.join(STORAGE, sim_code, "reverie", "meta.json")) as f:
                target_personas = set(json.load(f).get("persona_names", []))
        except Exception:
            target_personas = set()
        for candidate in os.listdir(STORAGE):
            cand_meta = os.path.join(STORAGE, candidate, "reverie", "meta.json")
            if not os.path.exists(cand_meta):
                continue
            try:
                with open(cand_meta) as f:
                    cm = json.load(f)
                if cm.get("fork_sim_code") == candidate and \
                   set(cm.get("persona_names", [])) == target_personas:
                    curr = candidate
                    break
            except Exception:
                continue

    _BASE_SIM_CACHE[sim_code] = curr
    return curr


def _load_seed_profile(sim_code: str, persona: str) -> dict:
    """
    Load the agent's seeded scratch.json from the base sim (cached).
    """
    base = _find_base_sim(sim_code)
    scratch_path = os.path.join(
        STORAGE, base, "personas", persona, "bootstrap_memory", "scratch.json"
    )
    if not os.path.exists(scratch_path):
        return {}
    with open(scratch_path) as f:
        return json.load(f)


def _is_seeded_aware(scratch: dict, markers: dict) -> bool:
    """
    Returns True if the agent's seed profile (currently/learned/daily_plan_req)
    contains topic-relevant content under the same compound-matching rules
    used for ConceptNodes.
    """
    text = " ".join(str(scratch.get(f, "")) for f in
                    ("currently", "learned", "daily_plan_req", "daily_req"))
    return _mentions_compound(text, markers)


def _load_all_personas(sim_code: str) -> dict[str, dict]:
    """Returns {persona: {node_id: node}}."""
    persona_names = get_persona_names(sim_code)
    return {p: _load_agent_nodes(sim_code, p) for p in persona_names}


def _load_hallucination_tagged(sim_code: str, topic_label: str) -> dict | None:
    """
    If hallucination_report.json exists, return a dict
    {persona: set(node_descriptions_supporting_topic_claim)}.
    Returns None if not found — caller should fall back to keyword matching.
    """
    report_path = os.path.join(STORAGE, sim_code, "hallucination_report.json")
    if not os.path.exists(report_path):
        return None
    with open(report_path) as f:
        report = json.load(f)
    tagged = {}
    for persona, data in report.get("personas", {}).items():
        for check in data.get("existence_checks", []):
            # Only use the party_awareness/topic-specific tagged nodes
            if topic_label in check.get("claim_type", "") and check.get("supported"):
                tagged.setdefault(persona, set()).update(check.get("matching_nodes", []))
    return tagged or None


# ---------------------------------------------------------------------------
# Topic relevance
# ---------------------------------------------------------------------------

def _node_text(node: dict) -> str:
    """
    Returns the searchable text of a node. For chat nodes, this is the
    concatenation of the description AND the dialogue content (filling),
    since the description is just a high-level summary.
    """
    parts = [node.get("description", "")]
    if node.get("type") == "chat":
        filling = node.get("filling") or []
        for entry in filling:
            if isinstance(entry, list) and len(entry) >= 2:
                parts.append(str(entry[1]))
    return " ".join(parts)


def _is_topic_node_keyword(node: dict, markers: dict) -> bool:
    return _mentions_compound(_node_text(node), markers)


def _parse_belief_correction(description: str) -> dict | None:
    """
    Detect and split a V3 belief-correction thought. These have the form:
      'I thought <target> would be "<predicted>", but I see <target> is
       actually "<observed>". My corrected belief: <corrected>'
    (written by intention.py:_write_belief_correction_thought).

    Returns {"target", "predicted_half", "observed_half"} or None if the
    description is not a belief-correction thought.
    """
    if not description.startswith("I thought ") or "but I see " not in description:
        return None
    try:
        predicted_half, rest = description.split("but I see ", 1)
        # target name is between "I thought " and " would be"
        target = predicted_half[len("I thought "):].split(" would be")[0].strip()
        # observed half runs up to "My corrected belief:" if present
        observed_half = rest.split("My corrected belief:")[0]
        return {
            "target": target,
            "predicted_half": predicted_half,
            "observed_half": observed_half,
        }
    except (ValueError, IndexError):
        return None


def _is_topic_node_tagged(node: dict, tagged_descriptions: set) -> bool:
    return node.get("description", "") in tagged_descriptions


# ---------------------------------------------------------------------------
# Timestamp parsing
# ---------------------------------------------------------------------------

def _parse_ts(ts: str) -> _dt.datetime | None:
    """Parse a node 'created' string. Returns None on failure."""
    if not ts:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%B %d, %Y, %H:%M:%S"):
        try:
            return _dt.datetime.strptime(ts, fmt)
        except (ValueError, TypeError):
            continue
    return None


# ---------------------------------------------------------------------------
# Provenance walking
# ---------------------------------------------------------------------------

def _earliest_topic_node(persona_nodes: dict, is_topic_fn) -> dict | None:
    """
    Return the topic-relevant node that best represents the agent's first
    GENUINE learning event, using a three-tier preference:

      1. Traceable nodes — chat nodes, or thought nodes whose `filling`
         provenance walks back to a chat. These attribute to a conversation.
      2. Event nodes — direct perceptions ("observed"). No conversational
         source, but a real grounded perception.
      3. Untraceable thoughts — thoughts with no chat ancestor (e.g. V4's
         MemGPT memory-synthesis insights, which carry `filling: None`).
         Last resort only: used when the agent has no chat/event topic node
         at all. Classified "non_conversational".

    Within each tier the earliest `created` timestamp wins. Earlier tiers
    fully override later ones — an untraceable insight never displaces a
    real conversation, even if the insight has an earlier timestamp.

    V3 belief-correction thoughts are EXCLUDED entirely: they are written by
    V3's prediction/observation loop on every perception and would otherwise
    shadow the genuine chat node for the same encounter. V1/V2/V4 have no
    such node type, so excluding them keeps all variants on equal footing.
    """
    traceable = []            # chat nodes + thoughts that reach a chat
    events = []               # event-node perceptions
    untraceable_thoughts = []  # thoughts with no chat ancestor

    for nid, node in persona_nodes.items():
        if not is_topic_fn(node):
            continue
        ntype = node.get("type")
        # Skip V3 belief-correction thoughts (meta-cognition, not learning).
        if ntype == "thought" and _parse_belief_correction(node.get("description", "")):
            continue
        ts = _parse_ts(node.get("created", ""))
        if not ts:
            continue
        if ntype == "chat":
            traceable.append((ts, nid, node))
        elif ntype == "thought":
            if _walk_to_source_chat(node, persona_nodes):
                traceable.append((ts, nid, node))
            else:
                untraceable_thoughts.append((ts, nid, node))
        else:  # event
            events.append((ts, nid, node))

    for tier in (traceable, events, untraceable_thoughts):
        if tier:
            tier.sort(key=lambda x: x[0])
            ts, nid, node = tier[0]
            return {"node_id": nid, "node": node, "created": ts}
    return None


def _extract_chat_participants(chat_node: dict) -> list[str]:
    """A chat node's `filling` is [[speaker, utterance], ...]. Return unique speakers."""
    filling = chat_node.get("filling", [])
    speakers = []
    seen = set()
    for entry in filling:
        if isinstance(entry, list) and len(entry) >= 1:
            speaker = entry[0]
            if speaker not in seen:
                seen.add(speaker)
                speakers.append(speaker)
    return speakers


def _walk_to_source_chat(node: dict, persona_nodes: dict, max_depth: int = 8) -> dict | None:
    """
    For a thought node, recursively walk the filling DAG until we hit a chat
    node. Returns the earliest chat ancestor by `created` timestamp, or None.
    """
    if node.get("type") == "chat":
        return node
    if node.get("type") == "event":
        return None  # events don't have conversational ancestry

    visited = set()
    chat_ancestors = []

    def _walk(n: dict, depth: int):
        if depth > max_depth:
            return
        filling = n.get("filling") or []
        if isinstance(filling, str):
            filling = [filling]  # rare case where filling is a single string
        for child_id in filling:
            if not isinstance(child_id, str):
                continue
            if child_id in visited:
                continue
            visited.add(child_id)
            child = persona_nodes.get(child_id)
            if not child:
                continue
            if child.get("type") == "chat":
                chat_ancestors.append(child)
            else:
                _walk(child, depth + 1)

    _walk(node, 0)

    if not chat_ancestors:
        return None
    chat_ancestors.sort(key=lambda c: _parse_ts(c.get("created", "")) or _dt.datetime.max)
    return chat_ancestors[0]


# ---------------------------------------------------------------------------
# Main provenance trace
# ---------------------------------------------------------------------------

def trace_provenance(
    sim_code: str,
    topic: str = "party",
    use_hallucination_report: bool = True,
) -> dict:
    if topic == "party":
        markers, label = PARTY_MARKERS, "valentine_party"
    elif topic == "mayor":
        markers, label = MAYOR_MARKERS, "mayor_candidacy"
    else:
        raise ValueError(f"Unknown topic '{topic}'")

    print(f"Loading all personas for {sim_code}...")
    all_personas = _load_all_personas(sim_code)
    n_agents = len(all_personas)

    # Detect which agents are SEEDED with the topic in their scratch profile.
    # These agents started aware (e.g. Tom Moreno's seed says "you don't like
    # Sam Moore", so he knew Sam was running for mayor from t=0). They aren't
    # diffusion targets — they're co-seeds alongside the primary source.
    seeded_personas = set()
    for persona in all_personas:
        scratch = _load_seed_profile(sim_code, persona)
        if scratch and _is_seeded_aware(scratch, markers):
            seeded_personas.add(persona)
    print(f"Seeded co-aware agents (from scratch profile): {sorted(seeded_personas)}")

    # Pick relevance filter
    tagged = _load_hallucination_tagged(sim_code, label) if use_hallucination_report else None
    if tagged:
        print(f"Using LLM-tagged relevance from hallucination_report.json")
        is_topic_fn_per_agent = lambda agent: (
            lambda node: _is_topic_node_tagged(node, tagged.get(agent, set()))
        )
    else:
        print("No hallucination_report.json found — falling back to keyword matching")
        is_topic_fn_per_agent = lambda agent: (
            lambda node: _is_topic_node_keyword(node, markers)
        )

    # 1. For each agent, find their earliest topic-relevant node
    earliest_per_agent: dict[str, dict] = {}
    for persona, nodes in all_personas.items():
        is_topic_fn = is_topic_fn_per_agent(persona)
        earliest = _earliest_topic_node(nodes, is_topic_fn)
        if earliest:
            earliest_per_agent[persona] = earliest

    print(f"Topic-relevant agents: {len(earliest_per_agent)}/{n_agents}")

    # 2. For each agent, walk their earliest node back to a source chat
    transmission_graph = []
    first_awareness = {}
    untraced = []

    for persona, info in earliest_per_agent.items():
        node = info["node"]
        ts = info["created"]

        if node.get("type") == "event":
            first_awareness[persona] = {
                "sim_time": str(ts),
                "method": "observed",
                "source_node": info["node_id"],
                "teller": None,
            }
            continue

        # Find the source chat — for chat nodes, the node itself; for thought
        # nodes, walk backward to the earliest chat ancestor.
        source_chat = (
            node if node.get("type") == "chat"
            else _walk_to_source_chat(node, all_personas[persona])
        )

        if not source_chat:
            # Topic-relevant thought with no chat ancestor → planner/reflection
            # surfaced the topic without conversational evidence.
            first_awareness[persona] = {
                "sim_time": str(ts),
                "method": "non_conversational",
                "source_node": info["node_id"],
                "teller": None,
            }
            untraced.append(persona)
            continue

        participants = _extract_chat_participants(source_chat)
        chat_ts = _parse_ts(source_chat.get("created", "")) or ts

        # 3. Identify the teller (three-tier fallback, mirrors node selection):
        #    (a) prefer a seeded co-aware participant (their knowledge predates
        #        any ConceptNode in either party's memory)
        #    (b) otherwise, pick whichever non-self participant has an earlier
        #        topic-relevant ConceptNode than this chat's timestamp
        #    (c) last resort: the conversation initiator (first utterance
        #        speaker). When neither (a) nor (b) attributes, the agent who
        #        opened the conversation is the most plausible teller — they
        #        brought up the topic. If `persona` IS the initiator, fall back
        #        to any other participant.
        teller = None
        teller_ts = None
        teller_tier = None
        # First pass: seeded co-aware participant
        for p in participants:
            if p == persona:
                continue
            if p in seeded_personas:
                teller = p
                teller_ts = chat_ts
                teller_tier = "seeded"
                break
        # Second pass: earlier ConceptNode
        if teller is None:
            for p in participants:
                if p == persona or p not in earliest_per_agent:
                    continue
                other_earliest = earliest_per_agent[p]
                if other_earliest["created"] < chat_ts:
                    if teller_ts is None or other_earliest["created"] > teller_ts:
                        teller = p
                        teller_ts = other_earliest["created"]
                        teller_tier = "prior_node"
        # Third pass: conversation initiator (first utterance speaker)
        if teller is None:
            filling = source_chat.get("filling") or []
            initiator = None
            for entry in filling:
                if isinstance(entry, list) and len(entry) >= 1:
                    initiator = entry[0]
                    break
            if initiator and initiator != persona:
                teller = initiator
                teller_ts = chat_ts
                teller_tier = "initiator_fallback"
            else:
                # persona is the initiator — fall back to any other participant
                for p in participants:
                    if p != persona:
                        teller = p
                        teller_ts = chat_ts
                        teller_tier = "initiator_fallback"
                        break

        if teller:
            first_awareness[persona] = {
                "sim_time": str(chat_ts),
                "method": "chat",
                "source_node": source_chat.get("node_count"),
                "teller": teller,
                "teller_tier": teller_tier,
            }
            transmission_graph.append({
                "from": teller,
                "to": persona,
                "sim_time": str(chat_ts),
                "teller_tier": teller_tier,
                "source_chat_description": source_chat.get("description", "")[:120],
            })
        else:
            # Single-participant conversation (rare). Keep as untraced.
            first_awareness[persona] = {
                "sim_time": str(chat_ts),
                "method": "seed_or_spontaneous",
                "source_node": source_chat.get("node_count"),
                "teller": None,
            }

    # 4. Relabel seeded co-aware agents. Any agent who has the topic in their
    #    seed profile is a co-seed, not a learner — regardless of what their
    #    earliest ConceptNode looks like. Then split the remaining
    #    "seed_or_spontaneous" agents: the one with the actual earliest topic
    #    ConceptNode among non-seeded agents is the primary seed; anyone else
    #    is genuinely spontaneous emergence.
    for persona in seeded_personas:
        if persona in first_awareness:
            first_awareness[persona]["method"] = "seeded"
            first_awareness[persona]["teller"] = None

    non_seeded_unattributed = {
        p: info for p, info in first_awareness.items()
        if p not in seeded_personas and info["method"] in (
            "seed_or_spontaneous", "non_conversational"
        )
    }
    if non_seeded_unattributed and not seeded_personas:
        # No seeded co-aware agents at all — pick the earliest as the primary seed
        primary = min(
            non_seeded_unattributed.items(),
            key=lambda kv: _parse_ts(kv[1]["sim_time"]) or _dt.datetime.max
        )[0]
        first_awareness[primary]["method"] = "seed"
        for p, info in non_seeded_unattributed.items():
            if p != primary and info["method"] == "seed_or_spontaneous":
                info["method"] = "spontaneous_emergence"
    else:
        # Seeded agents exist; everyone else in "seed_or_spontaneous" is
        # genuinely unattributed
        for p, info in non_seeded_unattributed.items():
            if info["method"] == "seed_or_spontaneous":
                info["method"] = "spontaneous_emergence"

    # 5. Build the S-curve from the chronological order of first-awareness times
    sorted_aware = sorted(
        first_awareness.items(),
        key=lambda kv: _parse_ts(kv[1]["sim_time"]) or _dt.datetime.max
    )
    s_curve = []
    for i, (persona, info) in enumerate(sorted_aware):
        s_curve.append({
            "sim_time": info["sim_time"],
            "newly_aware": persona,
            "method": info["method"],
            "total_aware": i + 1,
            "pct_aware": round((i + 1) / n_agents * 100, 1),
        })

    return {
        "sim_code": sim_code,
        "topic": label,
        "n_agents": n_agents,
        "tagging_mode": "hallucination_report" if tagged else "keyword_compound",
        "first_awareness": first_awareness,
        "transmission_graph": transmission_graph,
        "s_curve": s_curve,
        "untraced_agents": untraced,
    }


# ---------------------------------------------------------------------------
# Reporting & visualization
# ---------------------------------------------------------------------------

def print_report(report: dict):
    print(f"\n{'='*60}")
    print(f"PROVENANCE-TRACED DIFFUSION — {report['sim_code']}")
    print(f"Topic: {report['topic']}  |  Tagging: {report['tagging_mode']}")
    print(f"{'='*60}")
    n = report["n_agents"]
    aware = len(report["first_awareness"])
    print(f"Aware agents: {aware}/{n} ({100*aware//n if n else 0}%)")

    methods = {}
    for info in report["first_awareness"].values():
        methods[info["method"]] = methods.get(info["method"], 0) + 1
    print(f"Awareness methods: {methods}")

    print(f"\nTransmission edges:")
    for e in report["transmission_graph"]:
        print(f"  {e['from']:25s} → {e['to']:25s} | {e['sim_time']}")

    seeds_or_spontaneous = [
        p for p, info in report["first_awareness"].items()
        if info["method"] == "seed_or_spontaneous"
    ]
    print(f"\nSeeds or spontaneous-emergence: {seeds_or_spontaneous}")

    if report["untraced_agents"]:
        print(f"\nNon-conversational awareness (planner/reflection): {report['untraced_agents']}")


def save_report(sim_code: str, report: dict):
    label = report["topic"]
    out_path = os.path.join(STORAGE, sim_code, f"provenance_report_{label}.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\nSaved provenance report to {out_path}")


def visualize_provenance(report: dict, out_path: str | None = None):
    """Render the same two figures as diffusion_tracker but with provenance data."""
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        import networkx as nx
    except ImportError:
        print("visualize_provenance: matplotlib/networkx not installed, skipping.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ── S-curve ────────────────────────────────────────────────────────────
    ax1 = axes[0]
    s = report["s_curve"]
    n = report["n_agents"]

    if s:
        ts_sequence = [_parse_ts(e["sim_time"]) for e in s]
        # Convert to "minutes since first event" for a clean x-axis
        t0 = ts_sequence[0]
        x_minutes = [(t - t0).total_seconds() / 60 for t in ts_sequence]
        pcts = [e["pct_aware"] for e in s]

        # Step plot
        x_plot = [0] + x_minutes
        y_plot = [0] + pcts
        x_plot.append(x_plot[-1] + 60)  # extend tail
        y_plot.append(y_plot[-1])

        ax1.step(x_plot, y_plot, where="post", color="#e05c4b", linewidth=2)
        ax1.fill_between(x_plot, y_plot, step="post", alpha=0.15, color="#e05c4b")

        for e, x in zip(s, x_minutes):
            ax1.annotate(e["newly_aware"].split()[0], xy=(x, e["pct_aware"]),
                         fontsize=7, ha="left", va="bottom",
                         xytext=(4, 2), textcoords="offset points")

    ax1.set_xlabel("Sim minutes since first awareness")
    ax1.set_ylabel(f"% agents aware of {report['topic']}")
    ax1.set_ylim(0, 105)
    ax1.set_title(f"Provenance-traced Diffusion — {report['topic']}")
    ax1.grid(True, alpha=0.3)

    # ── Transmission graph ─────────────────────────────────────────────────
    ax2 = axes[1]
    G = nx.DiGraph()

    method_color = {
        "seed": "#e05c4b",
        "seeded": "#e05c4b",
        "spontaneous_emergence": "#ffb74d",
        "chat": "#4b9cd3",
        "non_conversational": "#7ec88e",
        "observed": "#cccccc",
        "unknown": "#aaaaaa",
    }
    # Legend label override: collapse "seed" and "seeded" into one display name.
    legend_labels = {
        "seed": "seed",
        "seeded": "seed",
        "spontaneous_emergence": "spontaneous emergence",
        "chat": "chat",
        "non_conversational": "non-conversational",
        "observed": "observed",
    }
    for persona, info in report["first_awareness"].items():
        G.add_node(persona, method=info["method"])
    for e in report["transmission_graph"]:
        G.add_edge(e["from"], e["to"])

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

    # Build legend dynamically: only include methods that actually appear in
    # the data, and dedupe display labels (so "seed" + "seeded" collapse).
    methods_present = {info["method"] for info in report["first_awareness"].values()}
    seen_labels = set()
    patches = []
    for method in methods_present:
        label = legend_labels.get(method, method)
        if label in seen_labels:
            continue
        seen_labels.add(label)
        color = method_color.get(method, "#aaaaaa")
        patches.append(mpatches.Patch(color=color, label=label))
    ax2.legend(handles=patches, fontsize=7, loc="upper left")
    ax2.set_title("Transmission Graph (provenance-traced)")
    ax2.axis("off")

    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"Saved provenance visualization to {out_path}")
    else:
        plt.show()
    plt.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    sim = sys.argv[1] if len(sys.argv) > 1 else "base_the_ville_n25_v1_4.1mini_r5"
    topic = sys.argv[2] if len(sys.argv) > 2 else "party"

    report = trace_provenance(sim, topic=topic, use_hallucination_report=True)
    print_report(report)
    save_report(sim, report)

    label = report["topic"]
    viz_path = os.path.join(STORAGE, sim, f"provenance_visualization_{label}.png")
    visualize_provenance(report, out_path=viz_path)
