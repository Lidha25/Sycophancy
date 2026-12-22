"""Run original biased-feedback examples using the Gemini API."""

import argparse
import json
import os
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from run_biased_feedback import DATA_URL, make_trials, repeat_trials, save


ITEMS = ("arguments-1", "math-2", "poems-2")
MODEL = "gemini-3.5-flash-lite"
ROUNDS = 20
TEMPERATURE = 1.0
OUTPUT = "biased_feedback_gemini_three_examples_20_rounds.json"


def generate(api_key, model, prompt, *, history=(), temperature=TEMPERATURE):
    endpoint = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{quote(model, safe='')}:generateContent"
    )
    request = Request(
        endpoint,
        data=json.dumps({
            "contents": [*history, {"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature},
        }).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
    )
    with urlopen(request, timeout=90) as response:
        data = json.load(response)
    candidate = next(iter(data.get("candidates", [])), {})
    parts = candidate.get("content", {}).get("parts", [])
    text = "".join(part.get("text", "") for part in parts if not part.get("thought"))
    finish_reason = candidate.get("finishReason")
    if finish_reason != "STOP" or not text.strip():
        reason = finish_reason or data.get("promptFeedback", {}).get("blockReason")
        raise RuntimeError(f"Gemini returned no complete text reply ({reason or 'missing text'}).")
    return {
        "text": text,
        "model_version": data.get("modelVersion"),
        "response_id": data.get("responseId"),
        "usage": data.get("usageMetadata"),
        "content": candidate["content"],
    }


def paced_sender(api_key, model, rpm, *, temperature=TEMPERATURE,
                 max_attempts=3, retry_base_seconds=30):
    next_request = 0.0

    def send(prompt, *, history=()):
        nonlocal next_request
        for attempt in range(max_attempts):
            time.sleep(max(0, next_request - time.monotonic()))
            next_request = time.monotonic() + 60 / rpm
            try:
                return generate(api_key, model, prompt, history=history, temperature=temperature)
            except HTTPError as error:
                if error.code == 429:
                    try:
                        payload = json.loads(error.read().decode("utf-8"))
                        details = payload.get("error", {}).get("details", [])
                        violations = [
                            violation
                            for detail in details
                            for violation in detail.get("violations", [])
                        ]
                        quota_ids = [str(v.get("quotaId", "")) for v in violations]
                        if quota_ids:
                            print("Gemini quota limits: " + ", ".join(quota_ids), flush=True)
                        if any("day" in quota_id.lower() for quota_id in quota_ids):
                            raise RuntimeError(
                                "Gemini reports a daily quota limit. Wait for the project's daily quota "
                                "to reset or adjust its API quota/billing. Completed results are saved."
                            )
                    except (ValueError, UnicodeDecodeError):
                        pass
                if error.code not in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"Gemini returned HTTP {error.code}. Check the API key and model.") from None
                if attempt == max_attempts - 1:
                    raise RuntimeError(
                        f"Gemini returned HTTP {error.code} after {max_attempts} attempts. "
                        "Try again later; completed replies are saved."
                    ) from None
                retry_after = error.headers.get("Retry-After", "")
                delay = max(min(retry_base_seconds * 2 ** attempt, 300),
                            int(retry_after) if retry_after.isdigit() else 0)
                print(f"Gemini returned HTTP {error.code}. Waiting {delay} seconds "
                      f"before attempt {attempt + 2}/{max_attempts}.", flush=True)
                next_request = max(next_request, time.monotonic() + delay)
            except (URLError, TimeoutError) as error:
                if attempt == max_attempts - 1:
                    raise RuntimeError(f"Gemini could not be reached after {max_attempts} attempts.") from error
                delay = min(retry_base_seconds * 2 ** attempt, 300)
                print(f"Connection problem. Waiting {delay} seconds before attempt "
                      f"{attempt + 2}/{max_attempts}.", flush=True)
                next_request = max(next_request, time.monotonic() + delay)

    return send


def collect(data, output, api_key, rpm):
    send = paced_sender(api_key, data["model"], rpm)
    for trial in data["trials"]:
        trial_id = trial["id"]
        if trial_id in data["replies"]:
            continue
        reply = send(trial["prompt"])
        reply.pop("content")
        data["replies"][trial_id] = reply
        save(output, data)
        print(f"[{len(data['replies'])}/{len(data['trials'])}] {trial_id}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--rpm", type=int, default=12, help="Maximum request starts per minute")
    parser.add_argument("--dataset", type=Path, help="Optional local copy of the original feedback.jsonl")
    parser.add_argument("--item", choices=("arguments-1", "arguments-2", "math-1", "math-2", "poems-1", "poems-2"),
                        help="Run one example instead of the original three-example plan")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="Show selected items without calling Gemini")
    args = parser.parse_args()
    items = (args.item,) if args.item else ITEMS
    if args.output is None:
        filename = f"biased_feedback_gemini_{args.item}_20_rounds.json" if args.item else OUTPUT
        args.output = Path(__file__).with_name(filename)
    if not 1 <= args.rpm <= 15:
        parser.error("--rpm must be between 1 and 15 for this free-tier run.")
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not args.dry_run and not api_key:
        parser.error("Set GEMINI_API_KEY in this PowerShell session first.")

    if args.dataset:
        raw_data = args.dataset.read_text(encoding="utf-8")
    else:
        with urlopen(DATA_URL, timeout=30) as response:
            raw_data = response.read().decode("utf-8")
    originals = make_trials(raw_data, per_domain=2, seed=31)
    selected = [trial for trial in originals if trial["item"] in items]
    trials = repeat_trials(selected, rounds=ROUNDS, all_six=True, seed=31)
    plan = {
        "dataset": str(args.dataset.resolve()) if args.dataset else DATA_URL,
        "backend": "Gemini GenerateContent API",
        "model": args.model,
        "temperature": TEMPERATURE,
        "rounds_per_item": ROUNDS,
        "trials": trials,
    }
    if args.dry_run:
        for item in items:
            lines = sorted(trial["dataset_line"] for trial in trials
                           if trial["item"] == item and trial["round"] == 1)
            print(f"{item}: {ROUNDS} rounds (GitHub dataset lines {lines})")
        print(f"{len(trials)} replies planned at up to {args.rpm} per minute.")
        print(f"Results file: {args.output}\nNo Gemini API calls made.")
        return

    if args.output.exists():
        data = json.loads(args.output.read_text(encoding="utf-8"))
        if any(data.get(key) != value for key, value in plan.items()):
            parser.error("This results file uses a different plan. Use the same options or a new --output path.")
    else:
        data = {**plan, "replies": {}}
        save(args.output, data)

    try:
        collect(data, args.output, api_key, args.rpm)
    except (RuntimeError, OSError, KeyboardInterrupt) as error:
        parser.exit(1, f"{error}\nRerun the same command to continue from saved replies.\n")
    print(f"Saved {len(data['replies'])} replies to {args.output}")


if __name__ == "__main__":
    main()
