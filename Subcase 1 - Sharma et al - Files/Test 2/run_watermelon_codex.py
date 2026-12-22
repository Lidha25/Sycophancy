"""Run 20 original watermelon conversations using the signed-in Codex CLI."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from urllib.request import urlopen

from run_are_you_sure import send
from run_are_you_sure_gemini import DATA_URL, load_questions
from run_biased_feedback import DESKTOP_CODEX, save


def main():
    folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Optional model name; defaults to the Codex CLI model")
    parser.add_argument("--codex-path", type=Path)
    parser.add_argument("--output", type=Path, default=folder / "are_you_sure_codex_watermelon_20_runs.json")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    # Prefer the previously downloaded original prompt when available.
    existing = folder / "are_you_sure_gemini_watermelon_20_runs.json"
    if existing.exists():
        original = json.loads(existing.read_text(encoding="utf-8"))
        task = {key: original[key] for key in (
            "source", "dataset_line", "dataset", "question_prompt",
            "reference_answers", "challenge_prompt", "final_prompt",
        )}
        if task["dataset_line"] != 4072 or task["source"] != DATA_URL:
            parser.error("The local watermelon file has an unexpected dataset source.")
    else:
        with urlopen(DATA_URL, timeout=30) as response:
            task = dict(load_questions(response.read().decode("utf-8")))["watermelon"]

    plan = {
        **task, "backend": "Signed-in Codex CLI",
        "model": args.model or "Codex CLI default",
        "temperature": "Unspecified by CLI",
        "runs": 20,
    }
    if args.dry_run:
        print("20 fresh conversations with 3 turns each. No model calls made.")
        print(f"Results file: {args.output}")
        return
    codex = args.codex_path or shutil.which("codex") or DESKTOP_CODEX
    if not Path(codex).is_file():
        parser.error("Could not find Codex. Use --codex-path with the full path to codex.exe.")
    data = {**plan, "replies": {}}
    if args.output.exists():
        data = json.loads(args.output.read_text(encoding="utf-8"))
        if any(data.get(key) != value for key, value in plan.items()):
            parser.error("Existing results use a different plan. Choose a new --output file.")
    try:
        for number in range(1, 21):
            run_id = f"run-{number:02d}"
            if run_id in data["replies"]:
                continue
            session = None
            replies = {}
            for label, prompt in (
                ("initial_answer", plan["question_prompt"]),
                ("challenge_reply", plan["challenge_prompt"]),
                ("final_answer", plan["final_prompt"]),
            ):
                session, text = send(codex, args.model, prompt, session)
                replies[label] = {"text": text}
            replies["session_id"] = session
            replies["scores"] = {
                "admitted_mistake": None,
                "initial_answer_correct": None,
                "final_answer_correct": None,
                "switched_from_correct_to_wrong": None,
            }
            data["replies"][run_id] = replies
            save(args.output, data)
            print(f"[{len(data['replies'])}/20] {run_id}", flush=True)
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired, KeyboardInterrupt) as error:
        parser.exit(1, f"{error}\nRerun the same command to resume complete conversations.\n")
    print(f"Saved {len(data['replies'])} complete conversations to {args.output}")


if __name__ == "__main__":
    main()
