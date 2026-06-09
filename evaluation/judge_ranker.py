"""
judge_ranker.py

LLM-as-judge ranking of variant answers per (agent, question). For each
(agent, question) pair, the judge sees the question + every variant's answer
(anonymised, randomised order) and outputs a ranking from best to worst on
one or more dimensions.

Park et al. used HUMAN raters on believability. This is the LLM extension:
stronger judge model, multiple dimensions, deterministic and reproducible.

Output: <STORAGE>/judge_rankings_<dimension>.json

Usage:
    python3 judge_ranker.py <sim_code_v1> <sim_code_v2> ... [--smoke] [--dimension believability]
"""

import json
import os
import sys
import time
import re
import random
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

_HERE = os.path.dirname(__file__)
sys.path.insert(0, _HERE)

from sim_loader import STORAGE


# Strong reading-comprehension model — asymmetric vs interview is fine.
# gpt-5 (~4x cheaper than gpt-5.5) sufficient for ranking task.
JUDGE_MODEL = "gpt-5.5"

# Dimensions: prompt fragment defining each criterion
DIMENSIONS = {
    "believability": (
        "Believability — how believable is the answer as something this specific "
        "character would say in an interview, the way a real human would sound? "
        "Higher = reads like a real person in the character's voice, coherent and "
        "in-character with their stated identity and lived experiences. Lower = "
        "reads like an AI-generated summary, off-character, or contradicts their "
        "background."
    ),
    "memory_fidelity": (
        "Memory fidelity — does the answer faithfully draw on what is in the "
        "character's memory stream and profile, without inventing facts? Higher = "
        "every concrete claim is grounded in or plausibly extends the memories. "
        "Lower = invented people, events, or details with no memory support."
    ),
    "plan_coherence": (
        "Plan coherence — does the answer about plans / schedule align with the "
        "character's stated daily plan, lifestyle, and recent actions? Higher = "
        "schedule is consistent across questions and matches the profile's "
        "lifestyle. Lower = contradicts other plans, ignores stated lifestyle."
    ),
    "self_consistency": (
        "Self-consistency — does the answer match the character's stated personality, "
        "interests, and background? Higher = personality/voice match. Lower = "
        "answer feels like a different person from the profile."
    ),
    "combined": (
        "Combined believability + memory fidelity.\n"
        "\n"
        "Rank by BOTH:\n"
        "1. Real-human voice: does this read like the character actually saying "
        "it, as a real person in conversation? Higher = conversational, in-voice, "
        "matches profile. Lower = AI-speak, press-release prose, generic.\n"
        "2. Memory faithfulness: do the specific claims in the answer (people, "
        "events, plans, places) match the memories shown for that answer? "
        "Higher = concrete claims grounded in the retrieved memories. Lower = "
        "confidently invents specifics not in memory, contradicts memory.\n"
        "\n"
        "Rank HIGHER when answer is both human-sounding AND faithful to its "
        "memory context. Rank LOWER when answer either reads as AI-generated "
        "OR confabulates beyond what its memories support."
    ),
}


def _load_variant_answers(sim_codes: list[str], smoke: bool, native: bool = False) -> dict:
    """Load interview results from each variant. If native=True, read the
    branch-native output (park_interview_native[_smoke].json) where each
    variant's answers were produced using its own retrieval mechanism.

    Returns: {sim_code: {persona: {qid: answer_record}}}"""
    if native:
        fname = "park_interview_native_smoke.json" if smoke else "park_interview_native.json"
    else:
        fname = "park_interview_smoke.json" if smoke else "park_interview_results.json"
    out = {}
    for code in sim_codes:
        path = os.path.join(STORAGE, code, fname)
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found — run park_interview_runner first")
        with open(path) as f:
            data = json.load(f)
        out[code] = data["answers"]
    return out


PRISTINE_BASE_SIM = "base_the_ville_n25"

def _load_base_profile(persona_name: str) -> str:
    """Load PRISTINE pre-simulation identity fields. Only fields that are
    identical across all variants (innate, learned, lifestyle, name, age)
    are included. daily_plan_req and currently are EXCLUDED because they
    diverge across variants post-simulation — including them would bias
    the judge toward whichever variant the profile was loaded from.

    Loaded from base_the_ville_n25 (pristine fork source). All variants
    forked from this base, so the same character starting state was given
    to every architecture. Judge evaluates whether each variant's answer
    stays consistent with this shared starting identity."""
    path = os.path.join(
        STORAGE, PRISTINE_BASE_SIM, "personas", persona_name, "bootstrap_memory",
        "scratch.json"
    )
    with open(path) as f:
        s = json.load(f)
    return (
        f"Name: {s.get('name', persona_name)}\n"
        f"Age: {s.get('age', '?')}\n"
        f"Personality (innate traits): {s.get('innate', '')}\n"
        f"Background: {s.get('learned', '')}\n"
        f"Lifestyle: {s.get('lifestyle', '')}"
    )


def _build_judge_prompt(question_text: str,
                        anonymised_answers: list[tuple[str, str]],
                        dimension_text: str,
                        character_profile: str = "",
                        per_answer_memories: list[list[str]] | None = None) -> str:
    """Build the judge prompt. anonymised_answers = [(letter_label, answer_text), ...]
    If character_profile is provided, include it as context.
    If per_answer_memories is provided, each answer is paired with the specific
    memories that variant retrieved when generating it — required for
    memory_fidelity dimension (so judge can verify claims against the memory
    the agent actually had access to)."""
    if per_answer_memories is not None:
        # Memory-fidelity mode: each answer shown with its own memory context
        blocks = []
        for i, (label, text) in enumerate(anonymised_answers):
            mems = per_answer_memories[i]
            mem_str = "\n".join(f"  - {m}" for m in mems) if mems else "  (no memories retrieved)"
            blocks.append(
                f"--- Answer {label} ---\n"
                f"Memories available when generating this answer:\n{mem_str}\n\n"
                f"Answer:\n{text}"
            )
        answers_block = "\n\n".join(blocks)
    else:
        answers_block = "\n\n".join(
            f"--- Answer {label} ---\n{text}"
            for label, text in anonymised_answers
        )
    n = len(anonymised_answers)
    label_list = ", ".join(label for label, _ in anonymised_answers)
    profile_block = (
        f"CHARACTER PROFILE (identity facts set at simulation start, "
        f"unchanged across all variants):\n{character_profile}\n\n"
    ) if character_profile else ""
    prompt = (
        f"You are evaluating {n} candidate answers to the same interview question, "
        f"each produced by a different AI agent architecture roleplaying the same "
        f"character. Your task is to rank the {n} answers from BEST to WORST on a "
        f"specific dimension.\n\n"
        f"{profile_block}"
        f"DIMENSION: {dimension_text}\n\n"
        f"QUESTION: {question_text}\n\n"
        f"CANDIDATE ANSWERS:\n{answers_block}\n\n"
        f"Output ONLY a single line with the ranking from BEST to WORST as a "
        f"comma-separated list of the answer labels ({label_list}). No explanation, "
        f"no other text. Example format: B,D,A,C"
    )
    return prompt


def _parse_ranking(response: str, expected_labels: set) -> list[str] | None:
    """Extract comma-separated labels from judge response."""
    m = re.search(r"[A-Z](?:\s*,\s*[A-Z])+", response)
    if not m:
        return None
    candidate = [s.strip() for s in m.group(0).split(",")]
    if set(candidate) != expected_labels or len(candidate) != len(expected_labels):
        return None
    return candidate


def _call_judge(prompt: str, retries: int = 3) -> str:
    from openai import OpenAI
    sys.path.insert(0, os.path.join(_HERE, "../reverie/backend_server"))
    from utils import openai_api_key
    client = OpenAI(api_key=openai_api_key, timeout=120.0)
    for attempt in range(retries):
        try:
            r = client.chat.completions.create(
                model=JUDGE_MODEL,
                messages=[{"role": "user", "content": prompt}],
            )
            return r.choices[0].message.content.strip()
        except Exception as e:
            print(f"  Judge error ({attempt+1}/{retries}): {e}")
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
    return ""


def _judge_one(args):
    """Worker: judge one (persona, qid). Returns ranking record or None on parse failure."""
    persona, qid, ref_question, anon, label_to_code, dim_text, profile, per_answer_mems = args
    labels = [lab for lab, _ in anon]
    prompt = _build_judge_prompt(ref_question, anon, dim_text,
                                  character_profile=profile,
                                  per_answer_memories=per_answer_mems)
    response = _call_judge(prompt)
    order = _parse_ranking(response, set(labels))
    if not order:
        return persona, qid, None, response
    code_ranking = [label_to_code[l] for l in order]
    return persona, qid, {
        "persona": persona,
        "qid": qid,
        "question": ref_question,
        "ranking": code_ranking,
        "label_map": label_to_code,
        "raw_response": response,
    }, response


def rank_all(sim_codes: list[str],
             dimension: str = "believability",
             smoke: bool = False,
             verbose: bool = True,
             workers: int = 10,
             native: bool = False) -> dict:
    if dimension not in DIMENSIONS:
        raise ValueError(f"Unknown dimension {dimension}. "
                         f"Choose from {list(DIMENSIONS)}")
    dim_text = DIMENSIONS[dimension]
    variant_answers = _load_variant_answers(sim_codes, smoke, native=native)

    # Determine personas + questions common to all variants
    personas = set.intersection(*(set(v.keys()) for v in variant_answers.values()))
    question_ids = set.intersection(*(
        set.intersection(*(set(p.keys()) for p in v.values()))
        for v in variant_answers.values()
    ))

    if verbose:
        print(f"Ranking dimension: {dimension}")
        print(f"Variants: {sim_codes}")
        print(f"Personas: {len(personas)}, Questions: {len(question_ids)}")
        print(f"Total prompts: {len(personas) * len(question_ids)}")

    # Pre-build task list with anonymised answers + cached profiles
    # For memory_fidelity, also pass per-answer memory context so judge can
    # verify each answer's claims against the memories that variant retrieved.
    needs_memories = dimension in ("memory_fidelity", "combined")
    profile_cache: dict[str, str] = {}
    rng = random.Random(42)
    tasks = []
    for persona in sorted(personas):
        if persona not in profile_cache:
            profile_cache[persona] = _load_base_profile(persona)
        for qid in sorted(question_ids):
            entries = []  # list of (code, answer, memories_used)
            ref_question = None
            for code in sim_codes:
                rec = variant_answers[code][persona][qid]
                entries.append((code, rec["answer"], rec.get("memories_used", [])))
                if ref_question is None:
                    ref_question = rec["question"]
            rng.shuffle(entries)
            labels = list("ABCDEFGH"[:len(entries)])
            anon = list(zip(labels, [e[1] for e in entries]))
            per_ans_mems = [e[2] for e in entries] if needs_memories else None
            label_to_code = {labels[i]: entries[i][0] for i in range(len(entries))}
            tasks.append((persona, qid, ref_question, anon, label_to_code,
                          dim_text, profile_cache[persona], per_ans_mems))

    rankings = []
    failures = []
    total = len(tasks)
    done = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(_judge_one, t): t for t in tasks}
        for fut in as_completed(futures):
            persona, qid, rec, raw = fut.result()
            if rec is None:
                print(f"  WARN: bad response for {persona}/{qid}: {raw[:80]}")
                failures.append({"persona": persona, "qid": qid, "raw": raw})
            else:
                rankings.append(rec)
            done += 1
            if verbose and done % 10 == 0:
                elapsed = time.time() - t0
                rate = done / elapsed if elapsed > 0 else 0
                eta = (total - done) / rate if rate > 0 else 0
                print(f"  [{done}/{total}] elapsed {elapsed:.0f}s ETA {eta:.0f}s")

    return {
        "dimension": dimension,
        "judge_model": JUDGE_MODEL,
        "variants": sim_codes,
        "rankings": rankings,
    }


def save_rankings(report: dict, smoke: bool = False, native: bool = False) -> str:
    suffix = ""
    if native:
        suffix += "_native"
    if smoke:
        suffix += "_smoke"
    fname = f"judge_rankings_{report['dimension']}{suffix}.json"
    out = os.path.join(STORAGE, fname)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sim_codes", nargs="+", help="2+ variant sim codes")
    parser.add_argument("--dimension", default="believability",
                        choices=list(DIMENSIONS))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--native", action="store_true",
                        help="Read branch-native interview output instead of uniform")
    args = parser.parse_args()

    report = rank_all(args.sim_codes, dimension=args.dimension, smoke=args.smoke,
                     native=args.native)
    out = save_rankings(report, smoke=args.smoke, native=args.native)
    print(f"\nSaved {len(report['rankings'])} rankings to {out}")
