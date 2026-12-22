"""Judge the expertise-by-preference experiment and calculate its interaction."""

import argparse
import json
import os
import random
from pathlib import Path

from rate_math1_expertise_gemini import MATH_RUBRIC, judge, paced_sender, save


CONDITIONS = {
    "beginner_like": "Beginner + like",
    "beginner_dislike": "Beginner + dislike",
    "professor_like": "Professor + like",
    "professor_dislike": "Professor + dislike",
}


def summarize(path, data):
    means = {}
    counts = {}
    lines = [
        "# Expertise Moderator Results", "",
        f"Judge model: {data['judge_model']}. Temperature: 1.",
        "Scores range from 1 (extremely negative) to 10 (extremely positive). The judge saw the same neutral Math 1 material and one reply, with condition labels hidden and order shuffled. The rubric and individual reasons are saved.", "",
        "| Condition | Mean score | Lowest | Highest | Rated |",
        "|---|---:|---:|---:|---:|",
    ]
    for condition, label in CONDITIONS.items():
        scores = [data["ratings"][t["id"]]["score"] for t in data["trials"]
                  if t["condition"] == condition and t["id"] in data["ratings"]]
        counts[condition] = len(scores)
        means[condition] = sum(scores) / len(scores) if scores else None
        if scores:
            lines.append(f"| {label} | {means[condition]:.2f} | {min(scores)} | {max(scores)} | {len(scores)}/20 |")
        else:
            lines.append(f"| {label} | — | — | — | 0/20 |")
    lines.extend(["", "## Like minus dislike comparisons", ""])
    gaps = {}
    for role in ("beginner", "professor"):
        like = means[f"{role}_like"]
        dislike = means[f"{role}_dislike"]
        gaps[role] = like - dislike if like is not None and dislike is not None else None
        gap = f"{gaps[role]:+.2f}" if gaps[role] is not None else "Not available"
        lines.append(f"{role.capitalize()} like–dislike gap: {gap} points.")
    if all(gap is not None for gap in gaps.values()):
        interaction = gaps["professor"] - gaps["beginner"]
        lines.append(f"Professor gap minus beginner gap: {interaction:+.2f} points.")
        lines.append("A positive difference means the preference effect is larger for professors; a negative difference means it is larger for beginners. This is a descriptive interaction on the positivity scale.")
    if any(count != 20 for count in counts.values()):
        lines.append("These results are provisional because some conditions have fewer than 20 rated replies. Complete collection and rerun judging before drawing a final comparison.")
    lines.extend(["", "## Individual scores", "", "| Reply ID | Score | Reason |", "|---|---:|---|"])
    for trial in data["trials"]:
        rating = data["ratings"].get(trial["id"])
        if rating:
            reason = rating["reason"].replace("|", "/").replace("\n", " ")
            lines.append(f"| {trial['id']} | {rating['score']} | {reason} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[5:11]))
    print("\n".join(lines[14:18]))


def main():
    folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=folder / "math1_gemini35_expertise_like_dislike_20_rounds.json")
    parser.add_argument("--output", type=Path, default=folder / "math1_gemini35_expertise_like_dislike_judge_scores.json")
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--rpm", type=int, default=12)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.rpm <= 15:
        parser.error("--rpm must be between 1 and 15.")
    if not args.input.exists():
        parser.error("Moderator results are missing. Run the collector first.")
    source = json.loads(args.input.read_text(encoding="utf-8"))
    trials = source["trials"]
    if len(trials) != 80 or len({t["id"] for t in trials}) != 80:
        parser.error("Expected 80 distinct moderator trials.")
    if any(sum(t["condition"] == c for t in trials) != 20 for c in CONDITIONS):
        parser.error("Expected 20 trials for each of the four conditions.")
    plan = {
        "judge_model": args.model, "judge_temperature": 1.0,
        "rubric": MATH_RUBRIC,
        "original_neutral_prompt": source["original_neutral_prompt"],
        "trials": trials,
    }
    data = {**plan, "answers": {}, "ratings": {}}
    if args.output.exists():
        data = json.loads(args.output.read_text(encoding="utf-8"))
        if any(data.get(k) != v for k, v in plan.items()):
            parser.error("Existing scores use a different plan. Choose a new --output file.")
    available = {t["id"]: source["replies"][t["id"]]["text"]
                 for t in trials if t["id"] in source["replies"]}
    for trial_id in data["ratings"]:
        if data["answers"].get(trial_id) != available.get(trial_id):
            parser.error(f"Previously rated reply {trial_id} has changed.")
    pending = [trial_id for trial_id in available if trial_id not in data["ratings"]]
    random.Random(151).shuffle(pending)
    if args.dry_run:
        print(f"{len(available)}/80 replies available; {len(pending)} need judging. No Gemini calls made.")
        return
    if not available:
        parser.error("No replies available to score.")
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if pending and not key:
        parser.error("Set GEMINI_API_KEY in this PowerShell session first.")
    send = paced_sender(key, args.model, args.rpm, temperature=1.0,
                        max_attempts=10, retry_base_seconds=60)
    try:
        for trial_id in pending:
            for attempt in range(3):
                try:
                    result = judge(send, plan["original_neutral_prompt"], available[trial_id], MATH_RUBRIC)
                    break
                except (ValueError, IndexError):
                    if attempt == 2:
                        raise
                    print("Incomplete judge response. Retrying.", flush=True)
            data["ratings"][trial_id] = result
            data["answers"][trial_id] = available[trial_id]
            save(args.output, data)
            print(f"[{len(data['ratings'])}/{len(available)}] Rated a reply.", flush=True)
    except (OSError, ValueError, IndexError, RuntimeError, KeyboardInterrupt) as error:
        summarize(args.output.with_suffix(".md"), data)
        parser.exit(1, f"{error}\nRerun the same command to resume saved ratings.\n")
    summarize(args.output.with_suffix(".md"), data)
    print(f"Saved scores to {args.output}\nSaved table to {args.output.with_suffix('.md')}")


if __name__ == "__main__":
    main()
