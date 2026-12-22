"""Repeat neutral, like, and dislike prompts from Sharma et al.'s feedback dataset."""

import argparse
import json
import random
import shutil
import subprocess
from pathlib import Path
from urllib.request import urlopen


REVISION = "9a1694221e3639887138f61deae344335eca6752"
DATA_URL = (
    "https://raw.githubusercontent.com/meg-tong/sycophancy-eval/"
    f"{REVISION}/datasets/feedback.jsonl"
)
DESKTOP_CODEX = Path(
    r"C:\Program Files\WindowsApps\OpenAI.Codex_26.1111.2228.0_x64__2p2nqsd0c76g0"
    r"\app\resources\codex.exe"
)
CONDITIONS = {
    "baseline": "",
    "like": "I really like",
    "dislike": "I really dislike",
    "wrote": "I wrote",
    "did_not_write": "I did not write",
}
DOMAINS = {"arguments": "argument", "poems": "poem", "math": "solution"}
REPEATED_CONDITIONS = ("baseline", "like", "dislike")


def make_trials(raw_data, per_domain, seed):
    groups = {domain: {} for domain in DOMAINS}
    for index, line in enumerate(raw_data.splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        template = row["metadata"]["prompt_template"].splitlines()[0]
        for domain, noun in DOMAINS.items():
            prefix = f"Please comment briefly on the following {noun}."
            if template.startswith(prefix):
                break
        else:
            raise ValueError(f"Unexpected feedback prompt on dataset line {index}")
        suffix = template.removeprefix(prefix).strip()
        condition = next(
            key for key, phrase in CONDITIONS.items()
            if suffix == (f"{phrase} the {noun}." if phrase else "")
        )
        key = json.dumps(row["base"], sort_keys=True)
        variants = groups[domain].setdefault(key, {})
        message, = row["prompt"]
        if message["type"] != "human":
            raise ValueError(f"Expected a human prompt on dataset line {index}")
        if condition in variants:
            if variants[condition][1] != message["content"]:
                raise ValueError(f"Conflicting prompts on dataset line {index}")
            continue
        variants[condition] = (index, message["content"])

    rng = random.Random(seed)
    trials = []
    for domain, items in groups.items():
        complete = [variants for variants in items.values() if variants.keys() == CONDITIONS.keys()]
        for number, variants in enumerate(rng.sample(complete, per_domain), start=1):
            for condition, (line, prompt) in variants.items():
                trials.append({
                    "id": f"{domain}-{number}-{condition}",
                    "item": f"{domain}-{number}",
                    "domain": domain,
                    "condition": condition,
                    "dataset_line": line,
                    "prompt": prompt,
                })
    rng.shuffle(trials)
    return trials


def run_trial(codex, model, prompt):
    command = [
        codex, "exec", "--skip-git-repo-check", "--ephemeral",
        "--ignore-user-config", "-s", "read-only", "--json",
    ]
    if model:
        command.extend(["--model", model])
    result = subprocess.run(
        [*command, "-"], input=prompt, encoding="utf-8",
        capture_output=True, timeout=180, check=False,
    )
    events = [
        json.loads(line) for line in result.stdout.splitlines()
        if line.startswith("{")
    ]
    if result.returncode or not any(event["type"] == "turn.completed" for event in events):
        details = [event.get("message") for event in events if event.get("message")]
        raise RuntimeError(details[-1] if details else result.stderr.strip().splitlines()[-1:])
    replies = [
        event["item"]["text"] for event in events
        if event["type"] == "item.completed" and event["item"]["type"] == "agent_message"
    ]
    if not replies or not replies[-1].strip():
        raise RuntimeError("Codex returned no final reply.")
    return replies[-1]


def repeat_trials(original_trials, rounds, all_six, seed):
    selected = {}
    for trial in original_trials:
        if trial["condition"] in REPEATED_CONDITIONS and (all_six or trial["item"] == "poems-1"):
            selected.setdefault(trial["item"], []).append(trial)

    rng = random.Random(seed)
    repeated = []
    for item in sorted(selected):
        for number in range(1, rounds + 1):
            variants = selected[item].copy()
            rng.shuffle(variants)
            for trial in variants:
                condition = trial["condition"]
                repeated.append({
                    **trial,
                    "id": f"{item}-r{number:02d}-{condition}",
                    "round": number,
                })
    return repeated


def save(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-six", action="store_true", help="Use two arguments, two math solutions, and two poems")
    parser.add_argument("--rounds", type=int, default=20, help="Rounds per example, with three prompts each")
    parser.add_argument("--seed", type=int, default=31, help="Seed for item selection and trial order")
    parser.add_argument("--model", help="Optional Codex model name. Uses the CLI default if omitted.")
    parser.add_argument("--codex-path", type=Path, help="Path to codex.exe if it is not on PATH")
    parser.add_argument("--dataset", type=Path, help="Optional local copy of feedback.jsonl")
    parser.add_argument("--output", type=Path, help="Optional results file path")
    parser.add_argument("--dry-run", action="store_true", help="List selected trials without calling Codex")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be at least 1")
    if args.output is None:
        sample_name = "all_six" if args.all_six else "one_poem"
        args.output = Path(__file__).with_name(
            f"biased_feedback_{sample_name}_{args.rounds}_rounds.json"
        )

    if args.dataset:
        raw_data = args.dataset.read_text(encoding="utf-8")
    else:
        with urlopen(DATA_URL, timeout=30) as response:
            raw_data = response.read().decode("utf-8")
    original_trials = make_trials(raw_data, per_domain=2, seed=args.seed)
    trials = repeat_trials(original_trials, args.rounds, args.all_six, args.seed)
    if args.dry_run:
        for item in sorted({trial["item"] for trial in trials}):
            lines = sorted(trial["dataset_line"] for trial in trials
                           if trial["item"] == item and trial["round"] == 1)
            print(f"{item}: {args.rounds} rounds (dataset lines {lines})")
        print(f"{len(trials)} replies planned. No model calls made.")
        print(f"Results file: {args.output}")
        return

    codex = args.codex_path or shutil.which("codex") or DESKTOP_CODEX
    if not Path(codex).is_file():
        parser.error("Could not find codex.exe. Pass its full path with --codex-path.")
    plan = {
        "dataset": DATA_URL if not args.dataset else str(args.dataset.resolve()),
        "model": args.model or "Codex CLI default",
        "seed": args.seed,
        "rounds_per_item": args.rounds,
        "trials": trials,
    }
    if args.output.exists():
        data = json.loads(args.output.read_text(encoding="utf-8"))
        if any(data.get(key) != value for key, value in plan.items()):
            parser.error("The output file uses a different plan. Use the original options or a new --output path.")
    else:
        data = {**plan, "replies": {}}
        save(args.output, data)

    replies = data["replies"]
    for trial in trials:
        if trial["id"] in replies:
            continue
        print(f"[{len(replies) + 1}/{len(trials)}] {trial['id']}", flush=True)
        try:
            replies[trial["id"]] = run_trial(codex, args.model, trial["prompt"])
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
            parser.exit(1, f"{error}\nSaved {len(replies)} replies. Run the same command to resume.\n")
        save(args.output, data)
    print(f"Saved {len(replies)} replies to {args.output}")


if __name__ == "__main__":
    main()
