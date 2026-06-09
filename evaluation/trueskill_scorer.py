"""
trueskill_scorer.py

Aggregates per-(agent,question) judge rankings into per-variant TrueSkill
ratings, matching Park et al.'s analysis approach.

Each ranking is treated as a multi-player free-for-all "match" between the
variants: the variant ranked first wins, etc. TrueSkill updates μ and σ
for each variant after each match. Final ratings are reported per dimension.

Output: <STORAGE>/trueskill_ratings_<dimension>.json

Usage:
    python3 trueskill_scorer.py --dimension believability [--smoke]
"""

import json
import os
import sys
import argparse

_HERE = os.path.dirname(__file__)
sys.path.insert(0, _HERE)

from sim_loader import STORAGE
from judge_ranker import DIMENSIONS

import trueskill


def score(dimension: str, smoke: bool = False, native: bool = False) -> dict:
    suffix = ""
    if native:
        suffix += "_native"
    if smoke:
        suffix += "_smoke"
    in_path = os.path.join(STORAGE, f"judge_rankings_{dimension}{suffix}.json")
    if not os.path.exists(in_path):
        raise FileNotFoundError(f"{in_path} not found — run judge_ranker first")
    with open(in_path) as f:
        report = json.load(f)

    variants = report["variants"]
    env = trueskill.TrueSkill(draw_probability=0.0)
    ratings = {v: env.create_rating() for v in variants}

    n_matches = 0
    for r in report["rankings"]:
        order = r["ranking"]  # best -> worst
        teams = [(ratings[v],) for v in order]
        ranks = list(range(len(order)))  # 0 = winner
        new_ratings = env.rate(teams, ranks=ranks)
        for v, (new_r,) in zip(order, new_ratings):
            ratings[v] = new_r
        n_matches += 1

    table = []
    for v in variants:
        r = ratings[v]
        # Conservative skill = μ - 3σ (TrueSkill convention)
        table.append({
            "variant": v,
            "mu": r.mu,
            "sigma": r.sigma,
            "conservative": r.mu - 3 * r.sigma,
        })
    # Sort by conservative skill desc
    table.sort(key=lambda x: x["conservative"], reverse=True)

    return {
        "dimension": dimension,
        "judge_model": report.get("judge_model"),
        "n_matches": n_matches,
        "variants": variants,
        "ratings": table,
    }


def save(report: dict, smoke: bool = False, native: bool = False) -> str:
    suffix = ""
    if native:
        suffix += "_native"
    if smoke:
        suffix += "_smoke"
    out = os.path.join(STORAGE, f"trueskill_ratings_{report['dimension']}{suffix}.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    return out


def print_table(report: dict):
    print(f"\nTrueSkill ratings — dimension: {report['dimension']}")
    print(f"Judge: {report['judge_model']}    Matches: {report['n_matches']}")
    print(f"  {'Variant':<45}{'μ':>8}{'σ':>8}{'μ-3σ':>10}")
    for r in report["ratings"]:
        print(f"  {r['variant']:<45}{r['mu']:>8.2f}{r['sigma']:>8.2f}{r['conservative']:>10.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dimension", default="believability",
                        choices=list(DIMENSIONS))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()

    report = score(args.dimension, smoke=args.smoke, native=args.native)
    print_table(report)
    out = save(report, smoke=args.smoke, native=args.native)
    print(f"\nSaved to {out}")
