"""
relationship_density.py

Passive node-based relationship density.

An agent A is said to "know" agent B iff A's associative memory contains at
least one node whose description references B's name. An edge in the
relationship graph is mutual: present iff both A knows B AND B knows A.

This captures BOTH direct interactions and transitive knowledge — if C
mentioned B in a chat with A, A's chat-with-C node carries B's name,
which is exactly how third-party recognition gets stored. A strict
chat-based check would miss those cases; an interview-based check would
catch them only if retrieval surfaces the relevant memory. Reading the
nodes directly skips both failure modes.

A complementary chat-based density (network_density.py) measures only
direct interactions and serves as a lower bound: a pair without any
direct contact may still recognise each other via gossip, but a pair
with direct chats must show up in both graphs.

Network density follows Park et al.:
    density = 2|E| / |V|(|V|-1)

Output: relationship_density_report.json

Usage:
    python3 relationship_density.py <sim_code>
    python3 relationship_density.py <sim_code_v1> <sim_code_v2> ...
"""

import json
import os
import re
import sys

from sim_loader import get_persona_names, STORAGE


# ---------------------------------------------------------------------------
# Memory lookup
# ---------------------------------------------------------------------------

_NAME_PATTERN_CACHE: dict[tuple, list[re.Pattern]] = {}


def _name_patterns(persona_name: str,
                   all_personas: list[str]) -> list[re.Pattern]:
    """Build whole-word regex patterns for a persona's name(s).

    Matches:
      - full name ("Isabella Rodriguez")
      - first name ("Isabella") — assumed unique in the population
      - last name ("Rodriguez") — only included if unique in the population

    Surname-only matching is dangerous when multiple personas share a
    surname: 'Lopez' alone can't tell Maria Lopez from Francisco Lopez,
    so a description mentioning Francisco would falsely credit Maria with
    recognition. The shared-surname cases in `the_ville` are Lin (3),
    Moore (2), Lopez (2), and Moreno (2). For these personas we require
    either the full name or the first name to appear; for personas with
    a unique surname (Rodriguez, Mueller, ...), surname-only references
    still count.
    """
    key = (persona_name, tuple(sorted(all_personas)))
    if key in _NAME_PATTERN_CACHE:
        return _NAME_PATTERN_CACHE[key]

    parts = persona_name.split()
    first = parts[0]
    last = parts[-1] if len(parts) > 1 else None

    candidates = {persona_name, first}
    if last and last != first:
        surname_count = sum(1 for p in all_personas if p.split()[-1] == last)
        if surname_count == 1:
            candidates.add(last)

    patterns = [
        re.compile(rf"(?<![A-Za-z0-9]){re.escape(c)}(?![A-Za-z0-9])",
                   re.IGNORECASE)
        for c in candidates
    ]
    _NAME_PATTERN_CACHE[key] = patterns
    return patterns


def _load_nodes(sim_code: str, persona_name: str) -> list[dict]:
    """Load associative memory nodes for one persona."""
    nodes_path = os.path.join(
        STORAGE, sim_code, "personas", persona_name,
        "bootstrap_memory", "associative_memory", "nodes.json"
    )
    if not os.path.exists(nodes_path):
        return []
    with open(nodes_path) as f:
        nodes_dict = json.load(f)
    return list(nodes_dict.values())


def _has_node_referencing(nodes: list[dict],
                          other_name: str,
                          all_personas: list[str]) -> int:
    """Count nodes in `nodes` whose description references `other_name`."""
    patterns = _name_patterns(other_name, all_personas)
    count = 0
    for n in nodes:
        desc = n.get("description", "") or ""
        if any(p.search(desc) for p in patterns):
            count += 1
    return count


# ---------------------------------------------------------------------------
# Network construction
# ---------------------------------------------------------------------------

def build_network(sim_code: str) -> dict:
    """Construct the node-based mutual-recognition graph.

    Returns a report dict with mutual/directed edges and densities.
    """
    persona_names = get_persona_names(sim_code)
    n = len(persona_names)

    # knows[a][b] = number of nodes in a's memory mentioning b (>0 means knows)
    knows_count: dict[str, dict[str, int]] = {}
    for a in persona_names:
        nodes = _load_nodes(sim_code, a)
        knows_count[a] = {
            b: _has_node_referencing(nodes, b, persona_names)
            for b in persona_names if b != a
        }

    mutual_edges: list[list[str]] = []
    directed_edges: list[list[str]] = []
    seen: set[frozenset] = set()

    for a in persona_names:
        for b in persona_names:
            if a == b:
                continue
            pair = frozenset([a, b])
            if pair in seen:
                continue
            seen.add(pair)

            a_to_b = knows_count.get(a, {}).get(b, 0) > 0
            b_to_a = knows_count.get(b, {}).get(a, 0) > 0

            if a_to_b and b_to_a:
                mutual_edges.append(sorted([a, b]))
            elif a_to_b:
                directed_edges.append([a, b])
            elif b_to_a:
                directed_edges.append([b, a])

    max_possible = n * (n - 1) // 2
    mutual_density = round(len(mutual_edges) / max_possible, 4) if max_possible else 0
    effective = len(mutual_edges) + 0.5 * len(directed_edges)
    directed_density = round(effective / max_possible, 4) if max_possible else 0

    return {
        "sim_code": sim_code,
        "n_agents": n,
        "max_possible_edges": max_possible,
        "mutual_edge_count": len(mutual_edges),
        "directed_edge_count": len(directed_edges),
        "mutual_density": mutual_density,
        "directed_density": directed_density,
        "mutual_edges": mutual_edges,
        "directed_edges": directed_edges,
        "knows_count": knows_count,
    }


# ---------------------------------------------------------------------------
# Cross-check against chat-based density
# ---------------------------------------------------------------------------

def _load_chat_density(sim_code: str) -> dict | None:
    """Read chat-based density from network_report.json if it exists.
    Returns None if the file hasn't been produced yet."""
    path = os.path.join(STORAGE, sim_code, "network_report.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _sanity_check(report: dict, chat_report: dict | None) -> dict:
    """Compare node-based density to chat-based as a sanity bound.

    Expected ordering: chat_density <= node_density. A pair that chatted
    must have memory of each other (assuming chat events persist as
    chat-type nodes), so chat is the floor. A pair without direct chat
    can still know each other via gossip, so node-based should be >= chat-based.
    """
    if chat_report is None:
        return {"performed": False,
                "note": "network_report.json missing; run network_density.py first."}
    chat_density = chat_report.get("final_density")
    node_density = report["mutual_density"]
    return {
        "performed": True,
        "chat_density": chat_density,
        "node_density_mutual": node_density,
        "node_minus_chat": round(node_density - chat_density, 4),
        "expected_ordering": "node_density >= chat_density",
        "bound_holds": node_density >= chat_density,
    }


# ---------------------------------------------------------------------------
# Extended metrics: transitive gap, degree stats, hubs, reciprocity
# ---------------------------------------------------------------------------

def _gini(values: list[float]) -> float:
    """Gini coefficient on a non-negative list of values.

    Returns 0 for a fully equal distribution, approaching 1 for maximally
    unequal. Implementation uses the standard sorted-cumulative formula.
    """
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    total = sum(sorted_vals)
    if total == 0:
        return 0.0
    cumulative = sum((i + 1) * v for i, v in enumerate(sorted_vals))
    return round((2 * cumulative) / (n * total) - (n + 1) / n, 4)


def _compute_extended_metrics(report: dict,
                              chat_report: dict | None) -> dict:
    """Compute transitive gap, per-agent degree stats, hubs, reciprocity."""
    knows_count = report["knows_count"]
    persona_names = list(knows_count.keys())

    # ── Per-agent degrees ─────────────────────────────────────────────
    out_degree: dict[str, int] = {}
    in_degree: dict[str, int] = {}
    mutual_degree: dict[str, int] = {p: 0 for p in persona_names}

    for a in persona_names:
        out_degree[a] = sum(1 for b, c in knows_count[a].items() if c > 0)

    for a in persona_names:
        in_degree[a] = sum(1 for b in persona_names
                           if b != a and knows_count[b].get(a, 0) > 0)

    for a, b in report["mutual_edges"]:
        mutual_degree[a] += 1
        mutual_degree[b] += 1

    mutual_vals = list(mutual_degree.values())
    degree_distribution = {
        "mean":  round(sum(mutual_vals) / len(mutual_vals), 4) if mutual_vals else 0,
        "std":   round(_std(mutual_vals), 4),
        "max":   max(mutual_vals) if mutual_vals else 0,
        "min":   min(mutual_vals) if mutual_vals else 0,
        "gini":  _gini(mutual_vals),
        "per_agent": {
            p: {"out": out_degree[p], "in": in_degree[p],
                "mutual": mutual_degree[p]}
            for p in persona_names
        },
    }

    # ── Hubs and isolates ─────────────────────────────────────────────
    by_mutual = sorted(mutual_degree.items(), key=lambda x: -x[1])
    by_in = sorted(in_degree.items(), key=lambda x: -x[1])
    hubs = {
        "by_mutual_degree": [[n, d] for n, d in by_mutual[:3]],
        "by_in_degree":     [[n, d] for n, d in by_in[:3]],
        "isolates_by_mutual_degree": [[n, d] for n, d in by_mutual[-3:][::-1]],
    }

    # ── Reciprocity ───────────────────────────────────────────────────
    n_mutual = report["mutual_edge_count"]
    n_directed = report["directed_edge_count"]
    denom = n_mutual + n_directed
    rate = round(n_mutual / denom, 4) if denom else 0.0
    reciprocity = {
        "rate": rate,
        "percentage": f"{rate * 100:.1f}%",
    }

    # ── Transitive gap (requires chat graph) ──────────────────────────
    if chat_report is None:
        transitive = {
            "transitive_gap": None,
            "transitive_pair_count": None,
            "note": "chat_data_unavailable — run network_density.py first",
        }
    else:
        chat_density = chat_report.get("final_density", 0)
        chat_edges = {frozenset(e) for e in chat_report.get("final_edges", [])}
        transitive_pairs = sum(
            1 for a, b in report["mutual_edges"]
            if frozenset([a, b]) not in chat_edges
        )
        transitive = {
            "transitive_gap": round(report["mutual_density"] - chat_density, 4),
            "transitive_pair_count": transitive_pairs,
        }

    return {
        **transitive,
        "degree_distribution": degree_distribution,
        "hubs": hubs,
        "reciprocity": reciprocity,
    }


def _std(values: list[float]) -> float:
    if not values:
        return 0.0
    mean = sum(values) / len(values)
    return (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def print_report(report: dict, sanity: dict, extended: dict) -> None:
    print(f"\n{'='*64}")
    print(f"RELATIONSHIP DENSITY (node-based) — {report['sim_code']}")
    print(f"{'='*64}")
    print(f"Agents:               {report['n_agents']}")
    print(f"Max possible edges:   {report['max_possible_edges']}")
    print(f"Mutual edges:         {report['mutual_edge_count']}")
    print(f"Directed edges:       {report['directed_edge_count']}  (one-sided)")
    print(f"Mutual density:       {report['mutual_density']:.4f}")
    print(f"Effective density:    {report['directed_density']:.4f}  "
          f"(mutual + 0.5*directed)")

    if sanity.get("performed"):
        print(f"\nSanity bound vs chat-based density:")
        print(f"  chat density:       {sanity['chat_density']:.4f}")
        print(f"  node density:       {sanity['node_density_mutual']:.4f}")
        print(f"  delta (node-chat):  {sanity['node_minus_chat']:+.4f}")
        print(f"  bound holds:        {sanity['bound_holds']}")
    else:
        print(f"\nSanity check skipped: {sanity['note']}")

    # Extended metrics
    print(f"\nExtended metrics:")
    if extended.get("transitive_gap") is not None:
        print(f"  Transitive gap:       {extended['transitive_gap']:+.4f}")
        print(f"  Transitive pairs:     {extended['transitive_pair_count']}  "
              f"(mutual edges with no direct chat)")
    else:
        print(f"  Transitive gap:       n/a ({extended.get('note', '')})")

    d = extended["degree_distribution"]
    print(f"  Mutual-degree:        mean={d['mean']:.2f}, std={d['std']:.2f}, "
          f"min={d['min']}, max={d['max']}, gini={d['gini']:.3f}")

    r = extended["reciprocity"]
    print(f"  Reciprocity:          {r['percentage']} (rate={r['rate']:.4f})")

    h = extended["hubs"]
    print(f"  Top 3 hubs (mutual):  "
          + ", ".join(f"{n} ({d})" for n, d in h["by_mutual_degree"]))
    print(f"  Top 3 in-degree:      "
          + ", ".join(f"{n} ({d})" for n, d in h["by_in_degree"]))
    print(f"  Bottom 3 (mutual):    "
          + ", ".join(f"{n} ({d})" for n, d in h["isolates_by_mutual_degree"]))

    print(f"\nMutual edges (first 30):")
    for a, b in report["mutual_edges"][:30]:
        print(f"  {a}  <->  {b}")
    if len(report["mutual_edges"]) > 30:
        print(f"  ... ({len(report['mutual_edges']) - 30} more)")


def save_report(sim_code: str, report: dict, sanity: dict,
                extended: dict) -> str:
    report["sanity_check"] = sanity
    report["extended_metrics"] = extended
    out = os.path.join(STORAGE, sim_code, "relationship_density_report.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    return out


def save_comparison(reports: list[tuple[str, dict]]) -> str:
    """Backwards-compatible flat-density comparison (existing consumers)."""
    summary = {
        label: {
            "mutual_density": r["mutual_density"],
            "directed_density": r["directed_density"],
            "mutual_edge_count": r["mutual_edge_count"],
            "directed_edge_count": r["directed_edge_count"],
        }
        for label, r in reports
    }
    out = os.path.join(STORAGE, "relationship_density_comparison.json")
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    return out


# ---------------------------------------------------------------------------
# Cross-variant comparison
# ---------------------------------------------------------------------------

_VARIANT_RE = re.compile(r"(?<![A-Za-z0-9])v([1-9])(?![0-9])", re.IGNORECASE)


def _variant_label_from_sim_code(sim_code: str) -> str:
    """Derive a 'V1'/'V2'/.../variant label from the sim_code string.
    Falls back to the raw sim_code if no match found."""
    m = _VARIANT_RE.search(sim_code)
    if m:
        return f"V{m.group(1)}"
    return sim_code


def save_cross_variant_comparison(reports: list[tuple[str, dict, dict, dict]],
                                  out_dir: str = STORAGE) -> str:
    """Write a cross-variant relationship summary.

    `reports` is a list of (sim_code, base_report, sanity, extended_metrics).
    Variant labels are derived from sim_codes via _variant_label_from_sim_code.
    """
    summary: dict[str, dict] = {}
    for sim_code, base, sanity, ext in reports:
        label = _variant_label_from_sim_code(sim_code)
        chat_density = sanity.get("chat_density") if sanity.get("performed") else None
        top_hubs = [n for n, _ in ext["hubs"]["by_mutual_degree"]]
        summary[label] = {
            "sim_code": sim_code,
            "memory_density": base["mutual_density"],
            "chat_density": chat_density,
            "transitive_gap": ext.get("transitive_gap"),
            "transitive_pairs": ext.get("transitive_pair_count"),
            "degree_std": ext["degree_distribution"]["std"],
            "gini": ext["degree_distribution"]["gini"],
            "top_hubs": top_hubs,
            "reciprocity_rate": ext["reciprocity"]["rate"],
        }
    out = os.path.join(out_dir, "cross_variant_relationship_summary.json")
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    return out


# ---------------------------------------------------------------------------
# Visualisation: degree distributions across variants
# ---------------------------------------------------------------------------

def plot_degree_distributions(reports: list[tuple[str, dict, dict, dict]],
                              out_path: str) -> None:
    """One histogram per variant of mutual-degree across agents."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("plot_degree_distributions: matplotlib not available, skipping.")
        return

    k = len(reports)
    fig, axes = plt.subplots(k, 1, figsize=(8, 2.5 * k), sharex=True)
    if k == 1:
        axes = [axes]

    all_degrees = [
        list(ext["degree_distribution"]["per_agent"].values())
        for _, _, _, ext in reports
    ]
    # Each per_agent dict value is {out, in, mutual}, we want mutual
    all_mutual = [
        [d["mutual"] for d in degrees]
        for degrees in all_degrees
    ]
    x_max = max(max(m) for m in all_mutual) if all_mutual else 24

    for ax, (sim_code, base, sanity, ext), mutual in zip(axes, reports, all_mutual):
        label = _variant_label_from_sim_code(sim_code)
        ax.hist(mutual, bins=range(0, x_max + 2),
                edgecolor="black", alpha=0.8)
        mean = ext["degree_distribution"]["mean"]
        ax.axvline(mean, linestyle="--", linewidth=1,
                   label=f"mean={mean:.1f}")
        ax.set_ylabel("agents")
        ax.set_title(f"{label} — mutual-degree distribution "
                     f"(std={ext['degree_distribution']['std']:.2f}, "
                     f"gini={ext['degree_distribution']['gini']:.3f})")
        ax.legend(loc="upper left", fontsize=8)
    axes[-1].set_xlabel("mutual degree (# agents recognised mutually)")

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

    reports = []
    for sim in sys.argv[1:]:
        print(f"\nAnalysing {sim}...")
        report = build_network(sim)
        chat = _load_chat_density(sim)
        sanity = _sanity_check(report, chat)
        extended = _compute_extended_metrics(report, chat)
        print_report(report, sanity, extended)
        path = save_report(sim, report, sanity, extended)
        print(f"\nSaved relationship density report to {path}")
        reports.append((sim, report, sanity, extended))

    if len(reports) > 1:
        # Existing flat-density comparison (unchanged for backward compat)
        comp = save_comparison([(s, r) for s, r, _, _ in reports])
        print(f"\nSaved cross-sim density comparison to {comp}")

        # New cross-variant summary with extended metrics
        cv = save_cross_variant_comparison(reports)
        print(f"Saved cross-variant relationship summary to {cv}")

        # Degree-distribution figure
        fig_path = os.path.join(STORAGE, "cross_variant_degree_distributions.png")
        plot_degree_distributions(reports, fig_path)
        print(f"Saved degree distribution figure to {fig_path}")
