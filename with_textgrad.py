"""
Prompt optimization with TextGrad.

TextGrad treats the system prompt as a Variable with `requires_grad=True` and
uses LLM-generated critiques as "textual gradients" to update it. The optimizer
is TextualGradientDescent (TGD), analogous to SGD in deep learning.

Why TextGrad for this:
  - The mental model is familiar if you've trained neural nets: forward pass,
    loss, backward pass, optimizer step.
  - Cleanly extends to multi-step LLM pipelines: each intermediate Variable can
    carry its own gradient back to the input prompt.
  - Good for research and prototypes where you want to inspect the gradients.

Install:
    pip install textgrad

Run:
    export ANTHROPIC_API_KEY=...
    python with_textgrad.py

References:
  - https://github.com/zou-group/textgrad
  - Yuksekgonul et al., "TextGrad: Automatic Differentiation via Text", Stanford, 2024.

Note: TextGrad's engine names and API have evolved. If the engine strings below
don't resolve, list available engines with `tg.get_engine_names()` and adjust.
"""

import os
import json
import textgrad as tg
from anthropic import Anthropic

from examples import EXAMPLES, expected_to_dict, split


# Engine names follow TextGrad's registry. If a name fails to resolve, try
# the dated version (e.g. "claude-3-7-sonnet-20250219") or check the docs.
FORWARD_ENGINE  = "claude-haiku-4-5"   # cheap model that runs the task
BACKWARD_ENGINE = "claude-opus-4-7"    # smart model that writes gradients


# ---------- Configure engines ----------

if "ANTHROPIC_API_KEY" not in os.environ:
    raise RuntimeError("Set ANTHROPIC_API_KEY before running.")

# Backward engine writes the textual gradients used to update the prompt.
tg.set_backward_engine(BACKWARD_ENGINE, override=True)

# Forward engine runs the task.
forward_engine = tg.get_engine(FORWARD_ENGINE)


# ---------- The prompt as a Variable ----------

INITIAL_PROMPT = "Extract structured information from the support ticket as JSON."

system_prompt = tg.Variable(
    INITIAL_PROMPT,
    requires_grad=True,
    role_description=(
        "system prompt for triaging customer support tickets. Must produce JSON "
        "with keys: category, severity, is_paying_customer, requires_engineering"
    ),
)


# ---------- Forward model ----------

# BlackboxLLM uses the current value of `system_prompt` on each call.
# When the prompt is updated by optimizer.step(), subsequent calls use the new value.
model = tg.BlackboxLLM(forward_engine, system_prompt=system_prompt)


# ---------- Loss function (LLM-as-judge) ----------

EVAL_INSTRUCTION = """You are evaluating a support-ticket triage output against an expected answer.

The output should be JSON with exactly these four keys:
- category (one of: billing, auth, performance, data_loss, integration, feature_request, other)
- severity (one of: P0, P1, P2, P3)
- is_paying_customer (bool)
- requires_engineering (bool)

Score the output and identify specific failure modes. Be precise about which
field is wrong and why, so the system prompt can be improved to fix that class
of error. Successful examples need no critique. Focus only on failures."""

loss_fn = tg.TextLoss(EVAL_INSTRUCTION)


# ---------- Optimizer ----------

optimizer = tg.TGD(parameters=[system_prompt])


# ---------- Train/test split ----------

trainset, testset = split(seed=0, train_size=8)


# ---------- Independent evaluator (uses raw Anthropic API to keep eval honest) ----------

_anthropic_client = Anthropic()


def hard_score(prompt_text, ticket, expected_json):
    """Exact-field match scoring: 0..1. Used for honest train/test reporting,
    independent of the LLM judge that produces gradients during training."""
    resp = _anthropic_client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=512,
        system=prompt_text,
        messages=[{"role": "user", "content": ticket}],
    )
    output = resp.content[0].text.strip()

    # Try to find JSON in the output
    try:
        start = output.index("{")
        end = output.rindex("}") + 1
        got = json.loads(output[start:end])
    except (ValueError, json.JSONDecodeError):
        return 0.0

    want = expected_to_dict(expected_json)
    matches = sum(
        int(str(got.get(k, "")).strip().lower() == str(v).lower())
        for k, v in want.items()
    )
    return matches / len(want)


def evaluate(prompt_text, examples, label):
    """Run hard-score evaluation across a set."""
    total = sum(hard_score(prompt_text, t, e) for t, e in examples)
    avg = total / len(examples)
    print(f"  {label} score: {avg:.3f}  ({len(examples)} examples)")
    return avg


# ---------- Train ----------

print(f"Initial prompt:\n  {system_prompt.value}\n")
print("Evaluating baseline...")
baseline_test = evaluate(system_prompt.value, testset, "baseline test")
print()

EPOCHS = 3

for epoch in range(1, EPOCHS + 1):
    print(f"=== Epoch {epoch}/{EPOCHS} ===")

    for i, (ticket, expected) in enumerate(trainset, start=1):
        optimizer.zero_grad()

        ticket_var = tg.Variable(
            ticket,
            requires_grad=False,
            role_description="customer support ticket text",
        )
        response = model(ticket_var)

        # Wrap the comparison context as a Variable so the loss can read it.
        eval_context = tg.Variable(
            f"EXPECTED:\n{expected}\n\nMODEL OUTPUT:\n{response.value}",
            requires_grad=False,
            role_description="model output paired with the expected answer",
            predecessors=[response],
        )

        loss = loss_fn(eval_context)
        loss.backward()
        optimizer.step()

        print(f"  example {i}/{len(trainset)} processed")

    print(f"\n  Updated prompt after epoch {epoch}:")
    print(f"  {system_prompt.value[:300]}{'...' if len(system_prompt.value) > 300 else ''}\n")


# ---------- Evaluate optimized prompt ----------

print("Evaluating optimized prompt...")
optimized_test = evaluate(system_prompt.value, testset, "optimized test")

lift_pp = (optimized_test - baseline_test) * 100
print("\n" + "=" * 60)
print(f"Baseline test score:  {baseline_test:.3f}")
print(f"Optimized test score: {optimized_test:.3f}")
print(f"Lift:                 {lift_pp:+.1f} percentage points")
print("=" * 60)

print("\nFinal optimized prompt:\n")
print(system_prompt.value)

with open("optimized_prompt.txt", "w") as f:
    f.write(system_prompt.value)
print("\nSaved final prompt to optimized_prompt.txt")
