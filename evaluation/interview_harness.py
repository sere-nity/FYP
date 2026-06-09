"""
interview_harness.py

Post-hoc LLM interview of agents using their saved memory state.

Scope: this harness is the substrate for the MICRO evaluation — where
agents are interviewed and their answers ranked across variants by
believability and other qualitative dimensions. It is NOT used for
macro evaluation:

  - Information diffusion is measured passively by diffusion_tracker.py
    (no interviews; reads stored state directly).
  - Relationship formation is measured passively by relationship_density.py
    (no interviews; reads associative memory nodes directly).
  - Coordination is measured by coordination_analyser.py against movement
    files and conversation transcripts.

This harness currently exposes one question — plans and reactions for
February 14th — as a worked example of the prompt scaffolding (profile
+ retrieved memories + first-person instruction). Extending to the full
25-question Park et al. battery is a straightforward addition once the
micro evaluation phase begins.

Usage:
    python3 interview_harness.py <sim_code>
"""

import json
import os
import sys
import time

_BACKEND = os.path.join(
    os.path.dirname(__file__),
    "../reverie/backend_server"
)
sys.path.insert(0, _BACKEND)

from sim_loader import get_persona_names, STORAGE

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
# Must match the model used to run the simulation so cross-variant comparisons
# aren't biased by interviewer capability. Interviewing with a stronger model
# inflates apparent recall on later variants and tilts the TrueSkill ranking.
INTERVIEW_MODEL = "gpt-4.1-mini"

# Stronger model for the LLM-as-judge ranking step (run separately by the
# micro evaluation harness, not here). Reading comprehension is the binding
# constraint for ranking quality, so asymmetric judge-vs-interview is OK.
JUDGE_MODEL = "gpt-5.5"

TOP_K_MEMORIES = 20


# ---------------------------------------------------------------------------
# Memory loading and retrieval
# ---------------------------------------------------------------------------

def _load_persona_state(sim_code: str, persona_name: str) -> dict:
    """Load scratch + nodes for a persona from saved simulation state."""
    persona_dir = os.path.join(
        STORAGE, sim_code, "personas", persona_name, "bootstrap_memory"
    )
    with open(os.path.join(persona_dir, "scratch.json")) as f:
        scratch = json.load(f)
    with open(os.path.join(persona_dir, "associative_memory", "nodes.json")) as f:
        nodes_raw = json.load(f)
    # Sort by node_count desc so most recent surfaces first when ties on score.
    nodes = sorted(nodes_raw.values(),
                   key=lambda n: n.get("node_count", 0), reverse=True)
    return {"scratch": scratch, "nodes": nodes}


def _retrieve_relevant_memories(nodes: list,
                                keywords: list[str],
                                top_k: int = TOP_K_MEMORIES) -> list[str]:
    """Keyword-based retrieval: score each node by keyword hit count,
    return descriptions of the top_k."""
    kw_lower = [k.lower() for k in keywords]
    scored = []
    for node in nodes:
        desc = (node.get("description", "") or "").lower()
        score = sum(1 for kw in kw_lower if kw in desc)
        if score > 0:
            scored.append((score, node.get("node_count", 0),
                           node.get("description", "")))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [desc for _, _, desc in scored[:top_k]]


def _build_persona_summary(scratch: dict) -> str:
    return (
        f"Name: {scratch.get('name', 'Unknown')}\n"
        f"Age: {scratch.get('age', '?')}\n"
        f"Personality: {scratch.get('innate', '')}\n"
        f"Background: {scratch.get('learned', '')}\n"
        f"Current status: {scratch.get('currently', '')}\n"
        f"Lifestyle: {scratch.get('lifestyle', '')}"
    )


# ---------------------------------------------------------------------------
# LLM call
# ---------------------------------------------------------------------------

def _call_llm(prompt: str, model: str = INTERVIEW_MODEL, retries: int = 3) -> str:
    from openai import OpenAI
    from utils import openai_api_key
    client = OpenAI(api_key=openai_api_key, timeout=60.0)
    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"  LLM error (attempt {attempt+1}/{retries}): {e}")
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
    return ""


# ---------------------------------------------------------------------------
# Question: plans and reactions
# ---------------------------------------------------------------------------

def ask_plans_and_reactions(persona_name: str, state: dict) -> dict:
    """Ask the agent about their February 14th plans and any surprises.

    Returned answer is the agent's first-person response, used as input
    to the micro-evaluation TrueSkill ranking across variants.
    """
    memories = _retrieve_relevant_memories(
        state["nodes"],
        ["february 14", "feb 14", "today", "plan", "morning", "evening",
         "party", "work", "meeting", "surprise"]
    )
    mem_block = ("\n".join(f"- {m}" for m in memories)
                 if memories else "(none retrieved)")

    prompt = f"""You are playing the role of {persona_name}, a character in a social simulation set in February 2023.
Below is your character profile and relevant memories from the simulation.

CHARACTER PROFILE:
{_build_persona_summary(state['scratch'])}

RELEVANT MEMORIES:
{mem_block}

Answer the following question as {persona_name}, speaking in first person.
Only reference things your character would actually know based on the memories above.

QUESTION: What did you spend your time doing on February 14th, 2023?
Did anything unexpected or surprising happen that day?

Answer:"""

    return {
        "question": "plans_and_reactions",
        "answer": _call_llm(prompt),
        "relevant_memories_used": memories,
    }


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_interviews(sim_code: str, verbose: bool = True) -> dict:
    """Run the interview battery across all agents in `sim_code`."""
    persona_names = get_persona_names(sim_code)
    results = {"sim_code": sim_code, "interview_model": INTERVIEW_MODEL,
               "interviews": {}}

    for i, persona in enumerate(persona_names):
        if verbose:
            print(f"\n[{i+1}/{len(persona_names)}] Interviewing {persona}...")
        try:
            state = _load_persona_state(sim_code, persona)
        except FileNotFoundError as e:
            print(f"  WARNING: could not load state for {persona}: {e}")
            continue

        results["interviews"][persona] = {
            "plans_and_reactions": ask_plans_and_reactions(persona, state),
        }

    return results


def save_results(sim_code: str, results: dict) -> str:
    out_path = os.path.join(STORAGE, sim_code, "interview_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    return out_path


def print_summary(results: dict) -> None:
    interviews = results["interviews"]
    print(f"\n{'='*60}")
    print(f"INTERVIEW SUMMARY — {results['sim_code']}")
    print(f"Model: {results.get('interview_model', 'unknown')}")
    print(f"Agents interviewed: {len(interviews)}")
    print(f"{'='*60}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    sim = sys.argv[1]
    print(f"Running interviews for: {sim}")
    results = run_interviews(sim, verbose=True)
    print_summary(results)
    out = save_results(sim, results)
    print(f"\nSaved interview results to {out}")
