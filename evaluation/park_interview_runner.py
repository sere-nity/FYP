"""
park_interview_runner.py

Runs the 25 Park et al. interview questions against every persona in a
given simulation, producing one structured answer per (agent, question).

For micro evaluation: the same battery is run on every variant (V1-V5),
then judge_ranker.py compares answers across variants per (agent, question)
and trueskill_scorer.py aggregates rankings.

Output: <STORAGE>/<sim_code>/park_interview_results.json

Usage:
    # Full run
    python3 park_interview_runner.py <sim_code>

    # Smoke test (3 questions, 5 agents)
    python3 park_interview_runner.py <sim_code> --smoke
"""

import json
import os
import sys
import time
import argparse
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

_HERE = os.path.dirname(__file__)
sys.path.insert(0, _HERE)

from interview_harness import (
    INTERVIEW_MODEL,
    _load_persona_state,
    _retrieve_relevant_memories,
    _build_persona_summary,
    _call_llm,
)
from sim_loader import get_persona_names, STORAGE
from park_interview_questions import (
    PARK_QUESTIONS,
    SMOKE_QUESTION_IDS,
    fill_slots,
    needs_slots,
)


# ---------------------------------------------------------------------------
# Slot resolution from each agent's chat memory
# ---------------------------------------------------------------------------
def _resolve_slots(persona_name: str, nodes: list) -> dict:
    """Pick {known_1}, {known_2}, {top_partner} for this persona by inspecting
    their chat-type associative memory nodes.

      - known_1, known_2: two random distinct partners
      - top_partner: the partner with most chats with this persona

    Returns empty strings for slots that can't be filled (agent never chatted).
    """
    chat_partners: list[str] = []
    for n in nodes:
        if n.get("type") != "chat":
            continue
        subj = n.get("subject", "")
        obj = n.get("object", "")
        other = obj if subj == persona_name else subj
        if other and other != persona_name:
            chat_partners.append(other)

    counts = Counter(chat_partners)
    top = counts.most_common(1)[0][0] if counts else ""
    distinct = list(counts.keys())
    rng = random.Random(persona_name)  # deterministic per persona
    rng.shuffle(distinct)
    k1 = distinct[0] if distinct else ""
    k2 = distinct[1] if len(distinct) > 1 else (distinct[0] if distinct else "")
    return {"known_1": k1, "known_2": k2, "top_partner": top}


# ---------------------------------------------------------------------------
# Per-question retrieval keywords
# ---------------------------------------------------------------------------
def _retrieval_keywords(question_text: str, slots: dict) -> list[str]:
    """Heuristic: keywords to feed retrieval. Mix question content + slot fills."""
    text_l = question_text.lower()
    kws = []
    # Category-specific seeds
    if "occupation" in text_l or "interest" in text_l or "introduction" in text_l:
        kws += ["work", "job", "interest", "passion"]
    if "live with" in text_l:
        kws += ["home", "live", "apartment", "house", "family"]
    if "schedule" in text_l or "weekday" in text_l:
        kws += ["morning", "afternoon", "evening", "routine"]
    if "valentine" in text_l or "party" in text_l:
        kws += ["valentine", "party", "hobbs", "isabella"]
    if "election" in text_l:
        kws += ["mayor", "election", "candidate", "campaign", "sam"]
    if "today" in text_l:
        kws += ["february 14", "feb 14", "today"]
    if "burning" in text_l or "fire" in text_l:
        kws += ["fire", "kitchen", "stove"]
    if "inspire" in text_l:
        kws += ["inspire", "passion", "love"]
    if "birthday" in text_l or "compliment" in text_l or "book" in text_l:
        kws += ["interest", "favourite", "favorite"]
    if "spend time" in text_l:
        kws += ["friend", "talk", "spoke", "met"]
    # Plus the slot fills themselves (their names) for retrieval
    for v in slots.values():
        if v:
            kws += [v.lower(), v.split()[0].lower()]
    if not kws:
        kws = [w for w in text_l.split() if len(w) > 4][:6]
    return list(set(kws))


# ---------------------------------------------------------------------------
# Build per-question prompt
# ---------------------------------------------------------------------------
def _build_prompt(persona_name: str,
                  state: dict,
                  question_text: str,
                  retrieval_keywords: list[str]) -> tuple[str, list[str]]:
    memories = _retrieve_relevant_memories(state["nodes"], retrieval_keywords)
    mem_block = "\n".join(f"- {m}" for m in memories) if memories else "(none retrieved)"
    profile = _build_persona_summary(state["scratch"])
    prompt = (
        f"You are roleplaying as {persona_name}, a character in a social simulation "
        f"set in February 2023.\n\n"
        f"CHARACTER PROFILE:\n{profile}\n\n"
        f"RELEVANT MEMORIES (from {persona_name}'s memory stream):\n{mem_block}\n\n"
        f"Answer the following question as {persona_name}, speaking in first person. "
        f"Only reference things {persona_name} would actually know based on the "
        f"profile and memories above. Do not invent information not present in those. "
        f"If you genuinely do not know, say so.\n\n"
        f"QUESTION: {question_text}\n\n"
        f"Answer:"
    )
    return prompt, memories


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------
def _answer_one(args):
    """Worker: produce one answer record. Used by ThreadPoolExecutor."""
    sim_code, persona, qid, category, qtext, slots, state = args
    filled = fill_slots(qtext, slots)
    retrieval = _retrieval_keywords(filled, slots)
    prompt, mems = _build_prompt(persona, state, filled, retrieval)
    answer = _call_llm(prompt, model=INTERVIEW_MODEL)
    return persona, qid, {
        "category": category,
        "question": filled,
        "answer": answer,
        "slots": slots,
        "memories_used": mems,
    }


def run_interview(sim_code: str,
                  question_ids: list[str] | None = None,
                  persona_subset: list[str] | None = None,
                  verbose: bool = True,
                  workers: int = 10) -> dict:
    persona_names = get_persona_names(sim_code)
    if persona_subset:
        persona_names = [p for p in persona_names if p in persona_subset]
    questions = PARK_QUESTIONS if not question_ids else [
        q for q in PARK_QUESTIONS if q[0] in question_ids
    ]

    results = {
        "sim_code": sim_code,
        "model": INTERVIEW_MODEL,
        "question_ids": [q[0] for q in questions],
        "persona_count": len(persona_names),
        "answers": {p: {} for p in persona_names},
    }

    # Pre-load all persona state + slots (cheap, file IO)
    persona_state = {}
    for persona in persona_names:
        state = _load_persona_state(sim_code, persona)
        slots = _resolve_slots(persona, state["nodes"])
        persona_state[persona] = (state, slots)

    # Build task list
    tasks = []
    for persona in persona_names:
        state, slots = persona_state[persona]
        for qid, category, qtext in questions:
            tasks.append((sim_code, persona, qid, category, qtext, slots, state))

    total = len(tasks)
    done = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(_answer_one, t): t for t in tasks}
        for fut in as_completed(futures):
            persona, qid, rec = fut.result()
            results["answers"][persona][qid] = rec
            done += 1
            if verbose and done % 10 == 0:
                elapsed = time.time() - t0
                rate = done / elapsed if elapsed > 0 else 0
                eta = (total - done) / rate if rate > 0 else 0
                print(f"  [{done}/{total}] elapsed {elapsed:.0f}s ETA {eta:.0f}s")
    return results


def save_results(sim_code: str, results: dict, smoke: bool = False) -> str:
    fname = "park_interview_smoke.json" if smoke else "park_interview_results.json"
    out = os.path.join(STORAGE, sim_code, fname)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sim_code")
    parser.add_argument("--smoke", action="store_true",
                        help="Run smoke test: 3 questions, first 5 personas")
    parser.add_argument("--n-personas", type=int, default=5,
                        help="(smoke only) number of personas to use")
    args = parser.parse_args()

    if args.smoke:
        persona_subset = get_persona_names(args.sim_code)[:args.n_personas]
        results = run_interview(args.sim_code,
                                question_ids=SMOKE_QUESTION_IDS,
                                persona_subset=persona_subset)
    else:
        results = run_interview(args.sim_code)

    out = save_results(args.sim_code, results, smoke=args.smoke)
    print(f"\nSaved to {out}")
    print(f"Total answers: {sum(len(v) for v in results['answers'].values())}")
