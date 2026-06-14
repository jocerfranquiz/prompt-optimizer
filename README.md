# prompt-optimizer

Three implementations of automated prompt optimization for LLM tasks, in order
of increasing abstraction. Companion code to the LinkedIn article
[**"The hidden cost of prompt guessing"**](https://www.linkedin.com/in/jocerfranquiz/).

All three solve the same problem: triage customer support tickets into
structured routing fields (category, severity, paying-customer flag,
engineering-required flag). The shared dataset is in `examples.py` so results
are directly comparable across approaches.

## Why this exists

Most teams ship LLM features by tweaking prompts manually, eyeballing the
output, and shipping. That doesn't scale. The article makes the economic case:
a senior engineer spending half a day on prompt tweaking costs roughly $500 in
loaded salary; a scripted optimizer costs around $1.50 in API calls and
produces a reproducible, version-controllable artifact.

This repo shows the same loop at three levels of abstraction.

## The three implementations

| Script | Lines | Dependencies | Best for |
|---|---|---|---|
| `from_scratch.py` | ~200 | stdlib + `curl` | Learning the algorithm. Full control of every prompt and call. |
| `with_dspy.py` | ~120 | `dspy` | Production pipelines. Joint optimization of instructions and few-shot examples. |
| `with_textgrad.py` | ~150 | `textgrad`, `anthropic` | Multi-step LLM pipelines. Familiar PyTorch-style forward/backward/step. |

### `from_scratch.py`

The four-step loop with no abstractions:

1. Run the candidate prompt on the training set
2. Score each output with an LLM judge (continuous 0..1 score)
3. Show the three worst failures to a smarter optimizer model, ask it to rewrite
4. Accept the new prompt only if the train score improves

Uses Python's standard library and `curl` for API calls. No third-party
SDK. Good for understanding the algorithm, debugging, or running in
restricted environments.

### `with_dspy.py`

Stanford's [DSPy](https://dspy.ai/) compiles a declarative LLM program into an
optimized prompt plus few-shot demonstrations. We define the task as a
`Signature`, supply a metric, and let `MIPROv2` search over instructions and
example selections jointly.

DSPy's main advantage over the from-scratch loop: it optimizes which few-shot
examples to embed in the prompt, not just the instruction text. For most
real-world tasks this is the biggest single lever.

### `with_textgrad.py`

Stanford's [TextGrad](https://github.com/zou-group/textgrad) treats the prompt
as a `Variable` with `requires_grad=True` and uses LLM-generated critiques as
"textual gradients" to update it. The optimizer is `TextualGradientDescent`
(`TGD`), analogous to SGD.

TextGrad's main advantage: it cleanly extends to multi-step LLM pipelines
(e.g. retrieval + generation) where each intermediate output can carry a
gradient back to the input prompt. For single-step tasks it's overkill, but
the mental model is worth learning.

## Setup

```bash
git clone <this-repo>
cd prompt-optimizer
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...
```

## Run

```bash
python from_scratch.py    # ~$1.50, ~15 min for default 4 rounds
python with_dspy.py       # ~$2 to $5 depending on MIPROv2 auto mode
python with_textgrad.py   # ~$2 to $4 for 3 epochs
```

Each script prints a baseline test score, the optimized test score, and the
lift in percentage points.

## Expected results

On this task with the default settings, you should see something like:

| Script | Baseline | Optimized | Lift |
|---|---|---|---|
| `from_scratch.py` | 0.40 to 0.55 | 0.75 to 0.90 | +20 to +40 pp |
| `with_dspy.py` | 0.40 to 0.55 | 0.80 to 0.95 | +25 to +45 pp |
| `with_textgrad.py` | 0.40 to 0.55 | 0.70 to 0.85 | +15 to +35 pp |

These are ranges, not guarantees. Variance is high with a 12-example dataset.
For production use, scale the dataset to 100+ labeled examples and run multiple
seeds.

## Picking a model

All scripts default to:

- **Task model**: `claude-haiku-4-5` ($1 / $5 per million tokens). Used for the
  90% of calls that are evaluations.
- **Optimizer model**: `claude-opus-4-7` ($5 / $25 per million tokens). Used
  only for the single call per round that proposes a new prompt.

To switch providers or models, edit the constants at the top of each script.
DSPy and TextGrad both route through litellm, so any litellm-supported model
string should work.

## Known issues and version notes

- **DSPy**: API stabilized around v2.5. If `MIPROv2` or `dspy.LM` signatures
  differ on your install, check https://dspy.ai/.
- **TextGrad**: engine names have changed across releases. If the default
  engine strings don't resolve, list registered engines with
  `tg.get_engine_names()` or check the
  [TextGrad repo](https://github.com/zou-group/textgrad).
- **Model names**: Anthropic model strings update as new versions ship. The
  pricing figures in the article were verified for Haiku 4.5 and Opus 4.7
  as of April 2026.

## Files

```
prompt-optimizer/
├── README.md             ← you are here
├── LICENSE               ← GPL-3.0
├── requirements.txt
├── .gitignore
├── examples.py           ← shared support-ticket dataset
├── from_scratch.py       ← pure-stdlib implementation
├── with_dspy.py          ← DSPy + MIPROv2
└── with_textgrad.py      ← TextGrad + TGD
```

## Further reading

- Yang et al., [Large Language Models as Optimizers](https://arxiv.org/abs/2309.03409) (OPRO). Google DeepMind, ICLR 2024.
- Khattab et al., DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines. Stanford NLP, 2023.
- Yuksekgonul et al., TextGrad: Automatic Differentiation via Text. Stanford, 2024.
- Fernando et al., Promptbreeder: Self-Referential Self-Improvement Via Prompt Evolution. DeepMind, 2023.

## License

GPL-3.0. See LICENSE.

## Author

**Jocer Franquiz** · [linkedin.com/in/jocerfranquiz/](https://www.linkedin.com/in/jocerfranquiz/)

If you run this on a real task, I'd love to hear what lift you got. Open an
issue or send me a message on LinkedIn or Twitter/X
