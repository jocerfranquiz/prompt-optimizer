"""
From-scratch prompt optimizer. Standard library only. Uses curl for API calls.

Core loop:
  1. Run candidate prompt against a training set
  2. Score outputs against expected answers (LLM-as-judge)
  3. Ask an "optimizer" LLM to propose a better prompt based on failures
  4. Keep the best prompt seen so far
  5. Repeat for N rounds, then report on a held-out test set

Set ANTHROPIC_API_KEY in your environment. Requires curl on PATH.
"""

import json
import os
import random
import subprocess
import sys

API_URL = "https://api.anthropic.com/v1/messages"
API_KEY = os.environ["ANTHROPIC_API_KEY"]

TASK_MODEL = "claude-haiku-4-5"      # the model you're optimizing prompts FOR
OPTIMIZER_MODEL = "claude-opus-4-5"  # the model proposing better prompts
JUDGE_MODEL = "claude-haiku-4-5"     # the model scoring outputs


# Examples are just (input, expected) tuples. Evaluations are dicts.
# No dataclasses, no ceremony.


def call_api(model, system, user, max_tokens=1024):
    """POST to /v1/messages via curl. Returns the assistant text."""
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": user}],
    }
    if system:
        payload["system"] = system

    result = subprocess.run(
        [
            "curl", "-sS", "--fail-with-body", "--max-time", "120",
            API_URL,
            "-H", f"x-api-key: {API_KEY}",
            "-H", "anthropic-version: 2023-06-01",
            "-H", "content-type: application/json",
            "-d", json.dumps(payload),
        ],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"curl failed: {result.stdout}\n{result.stderr}")

    data = json.loads(result.stdout)
    return data["content"][0]["text"].strip()


def extract_json(text):
    """Pull a JSON object out of an LLM response, stripping ``` fences if present."""
    if "```" in text:
        # take whatever is between the first pair of fences
        parts = text.split("```")
        text = parts[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()
    return json.loads(text)


def run_task(prompt, user_input):
    """Run the candidate prompt as a system prompt against one input."""
    return call_api(TASK_MODEL, system=prompt, user=user_input)


def judge(output, expected, user_input):
    """Score an output 0..1 vs the expected answer. Returns (score, reason)."""
    judge_prompt = f"""You are grading an LLM output against an expected answer.

INPUT GIVEN TO THE MODEL:
{user_input}

EXPECTED ANSWER:
{expected}

MODEL OUTPUT:
{output}

Score the model output from 0.0 to 1.0 for how well it matches the expected answer
in meaning, completeness, and correctness. Minor wording differences are fine.
Major omissions or incorrect facts should score low.

Respond ONLY as JSON: {{"score": <float 0..1>, "reason": "<one short sentence>"}}"""

    text = call_api(JUDGE_MODEL, system=None, user=judge_prompt, max_tokens=200)
    try:
        data = extract_json(text)
        return float(data["score"]), data.get("reason", "")
    except Exception:
        return 0.0, f"(judge parse failed: {text[:80]})"


def evaluate(prompt, examples):
    """Run prompt on every example. Returns dict with avg_score and per-example rows."""
    rows = []
    total = 0.0
    for user_input, expected in examples:
        output = run_task(prompt, user_input)
        score, reason = judge(output, expected, user_input)
        rows.append({
            "input": user_input, "expected": expected,
            "output": output, "score": score, "reason": reason,
        })
        total += score
    return {"avg_score": total / len(examples), "rows": rows}


def propose_new_prompt(current_prompt, eval_result, history):
    """Ask the optimizer LLM to rewrite the prompt based on the worst failures."""
    worst = sorted(eval_result["rows"], key=lambda r: r["score"])[:3]
    failure_report = "\n\n".join(
        f"INPUT: {r['input']}\n"
        f"EXPECTED: {r['expected']}\n"
        f"GOT: {r['output']}\n"
        f"SCORE: {r['score']:.2f} | {r['reason']}"
        for r in worst
    )
    tried = "\n---\n".join(history[-3:]) if history else "(none yet)"

    optimizer_prompt = f"""You are optimizing a system prompt for an LLM.

CURRENT PROMPT:
\"\"\"{current_prompt}\"\"\"

CURRENT AVERAGE SCORE: {eval_result["avg_score"]:.3f} / 1.0

WORST EXAMPLES (where the prompt is failing):
{failure_report}

RECENT PRIOR ATTEMPTS (don't just repeat these):
{tried}

Diagnose WHY the prompt fails on these examples, then write a NEW prompt that:
- Fixes the specific failure modes you see above
- Stays general (don't memorize answers, must work on unseen inputs)
- Is clear and concise; add structure (sections, rules, format) only if it helps

Respond ONLY as JSON: {{"diagnosis": "<2 sentences>", "new_prompt": "<the full new prompt>"}}"""

    text = call_api(OPTIMIZER_MODEL, system=None, user=optimizer_prompt, max_tokens=2048)
    data = extract_json(text)
    print(f"  diagnosis: {data['diagnosis']}")
    return data["new_prompt"]


def optimize(initial_prompt, train, test, rounds=5):
    """Run the loop. Returns (best_prompt, test_score)."""
    best_prompt = initial_prompt
    best_eval = evaluate(initial_prompt, train)
    history = [initial_prompt]
    print(f"\n[round 0] train score: {best_eval['avg_score']:.3f}")

    for r in range(1, rounds + 1):
        print(f"\n[round {r}] proposing new prompt...")
        try:
            candidate = propose_new_prompt(best_prompt, best_eval, history)
        except Exception as e:
            print(f"  optimizer failed: {e}; skipping round")
            continue

        cand_eval = evaluate(candidate, train)
        print(f"  candidate train score: {cand_eval['avg_score']:.3f} "
              f"(best so far: {best_eval['avg_score']:.3f})")
        history.append(candidate)

        if cand_eval["avg_score"] > best_eval["avg_score"]:
            best_prompt, best_eval = candidate, cand_eval
            print("  ✓ accepted")
        else:
            print("  ✗ rejected")

        if best_eval["avg_score"] >= 0.95:
            print("  reached >=0.95, stopping early")
            break

    print(f"\nFinal train score: {best_eval['avg_score']:.3f}")
    print("Evaluating on held-out test set...")
    test_eval = evaluate(best_prompt, test)
    print(f"Test score: {test_eval['avg_score']:.3f}")
    return best_prompt, test_eval["avg_score"]


# ---------- demo ----------

if __name__ == "__main__":
    # Support ticket triage. Schema and examples in examples.py.
    from examples import split

    train, test = split(seed=0, train_size=8)

    initial = "Extract structured information from the support ticket as JSON."

    best, test_score = optimize(initial, train, test, rounds=4)

    print("\n" + "=" * 60)
    print("BEST PROMPT:")
    print("=" * 60)
    print(best)
    print(f"\nFinal test score: {test_score:.3f}")
