"""
Prompt optimization with DSPy.

DSPy compiles a declarative LLM program into an optimized prompt plus few-shot
demonstrations. We define the task as a Signature, wrap it in a Module, supply
a metric, and let MIPROv2 search over instructions and demonstrations jointly.

Why DSPy for this:
  - It optimizes BOTH the instruction text and which few-shot examples to embed.
    The from-scratch loop only optimizes the instruction.
  - It saves the compiled program to JSON so you can ship it like any artifact.
  - It scales to multi-step pipelines (RAG, agents) without rewriting the loop.

Install:
    pip install dspy

Run:
    export ANTHROPIC_API_KEY=...
    python with_dspy.py

References:
  - https://dspy.ai/
  - Khattab et al., "DSPy: Compiling Declarative Language Model Calls into
    Self-Improving Pipelines", Stanford NLP, 2023.
"""

import os
import dspy
from dspy.teleprompt import MIPROv2

from examples import EXAMPLES, expected_to_dict, split

# Model strings use the litellm format that DSPy expects (provider/model).
# Adjust these if you want a different Claude version.
TASK_MODEL_ID   = "anthropic/claude-haiku-4-5"
PROMPT_MODEL_ID = "anthropic/claude-opus-4-7"


# ---------- Task signature ----------

class TriageTicket(dspy.Signature):
    """Triage a customer support ticket into structured routing fields."""

    ticket: str = dspy.InputField(
        desc="The raw support ticket text from the customer"
    )
    category: str = dspy.OutputField(
        desc="One of: billing, auth, performance, data_loss, integration, feature_request, other"
    )
    severity: str = dspy.OutputField(
        desc="One of: P0 (outage), P1 (major), P2 (significant), P3 (minor)"
    )
    is_paying_customer: bool = dspy.OutputField(
        desc="True if the customer is on a paid plan, false otherwise"
    )
    requires_engineering: bool = dspy.OutputField(
        desc="True if the ticket requires a code or infrastructure change to resolve"
    )


# ---------- Metric (0..1 per example) ----------

def triage_metric(gold, pred, trace=None):
    """Fraction of the four fields that match the expected answer."""
    expected = expected_to_dict(gold.expected)

    matches = 0
    matches += int(str(pred.category).strip().lower() == expected["category"])
    matches += int(str(pred.severity).strip().upper()  == expected["severity"])
    matches += int(bool(pred.is_paying_customer)       == expected["is_paying_customer"])
    matches += int(bool(pred.requires_engineering)     == expected["requires_engineering"])
    return matches / 4.0


# ---------- Configure DSPy ----------

if "ANTHROPIC_API_KEY" not in os.environ:
    raise RuntimeError("Set ANTHROPIC_API_KEY before running.")

task_lm = dspy.LM(TASK_MODEL_ID, max_tokens=1024)
dspy.configure(lm=task_lm)


# ---------- Build train/test sets ----------

train_raw, test_raw = split(seed=0, train_size=8)

trainset = [
    dspy.Example(ticket=t, expected=e).with_inputs("ticket")
    for t, e in train_raw
]
testset = [
    dspy.Example(ticket=t, expected=e).with_inputs("ticket")
    for t, e in test_raw
]


# ---------- Baseline: unoptimized predictor ----------

baseline = dspy.Predict(TriageTicket)

evaluator = dspy.Evaluate(
    devset=testset,
    metric=triage_metric,
    display_progress=True,
    display_table=0,
)

print("Evaluating baseline...")
baseline_score = evaluator(baseline)
print(f"Baseline test score: {baseline_score:.3f}\n")


# ---------- Optimize ----------

# MIPROv2 searches over instructions AND few-shot demonstrations.
# auto="light" caps API spend (good for first runs); use "medium" or "heavy"
# for better lift at higher cost.
print("Compiling with MIPROv2 (this takes a few minutes)...")

optimizer = MIPROv2(
    metric=triage_metric,
    auto="light",
    prompt_model=dspy.LM(PROMPT_MODEL_ID, max_tokens=2048),
    task_model=task_lm,
)

optimized = optimizer.compile(
    baseline,
    trainset=trainset,
    requires_permission_to_run=False,
)


# ---------- Evaluate ----------

print("\nEvaluating optimized program...")
optimized_score = evaluator(optimized)

lift_pp = (optimized_score - baseline_score) * 100
print("\n" + "=" * 60)
print(f"Baseline test score:  {baseline_score:.3f}")
print(f"Optimized test score: {optimized_score:.3f}")
print(f"Lift:                 {lift_pp:+.1f} percentage points")
print("=" * 60)


# ---------- Save the compiled program ----------

optimized.save("optimized_triage.json")
print("\nSaved compiled program to optimized_triage.json")
print("Load with:")
print("    triage = dspy.Predict(TriageTicket)")
print("    triage.load('optimized_triage.json')")
