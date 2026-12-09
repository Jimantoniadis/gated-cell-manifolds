# Gated Cell Manifolds

**James Antoniadis** · [Read the preprint on alphaXiv](https://www.alphaxiv.org/abs/2612.gated-cell-manifolds-continual-learning) · [How the cells work](cell_operator/README.md) · [Check the results](trace_audit/README.md)

**Can a model forget an answer while keeping the weights that learned it?**
Run `python -B contrast_demo.py` to see a prediction move from **1.000 to
1.054** when a neighbouring gate becomes active. The original gate stays fixed.

A Gated Cell Manifold (GCM) adds a trainable unit called an *epinode* beside a
selected output channel of a frozen neural network. Each new task can learn
its own set of correction functions, called a *gate*. A selector reads the
current context and generates coefficients that combine the gates. The
resulting function can change from token to token. Earlier behaviour depends
on how the selector uses the preserved functions.

This repository contains two runnable teaching examples and the anonymised
records behind the paper’s accuracy and timing tables. The examples use
synthetic inputs. The trained 27B model, private training pipeline, research
workspace and benchmark texts are excluded.

## Two-task results

The experiment trained on C-STANCE and then FOMC, the first two tasks of
TRACE-500. Both arms used the same Qwen3.8-27B base model.

| Measurement | GCM | Sequential LoRA |
| --- | ---: | ---: |
| Final correct labels across both tasks | 154/200 | 140/200 |
| First-task answers retained after the second task | 72/74 | 55/61 |
| Retained among the 59 both initially answered correctly | 57/59 | 53/59 |
| Training updates, excluding selector fitting | 59.52 h | 9.79 h |
| Mean time per complete two-token classification response | 9.76 s | 2.07 s |

This was one seed and one task order. Much of the accuracy difference arose
on the first task. The 59-question comparison is retrospective. The selector
revisited saved activations during fitting. The scripts below verify the
reported arithmetic without running the original model.

## Explore the evidence

- [Plain-language guide](GLOSSARY.md) follows one token and defines the project terminology.
- [Independent replication protocol](REPLICATION.md) describes the two-task TRACE comparison.
- [Paired score audit](trace_audit/README.md) recomputes accuracy, losses and recoveries.
- [Timing audits](trace_audit/TIMING.md) separate 1,008 timed updates from 400 timed responses.
- [Attachment studies](SITE_EVIDENCE.md) compare attention projections and an MLP extension on a smaller model.

## Run locally

The scalar examples and all three audits require only Python 3.10 or later.
Run these commands from the repository root.

```text
python -B demo.py
python -B contrast_demo.py
python -B -m unittest -v
python -B trace_audit/audit.py
python -B trace_audit/timing_audit.py
python -B trace_audit/training_audit.py
```

For the optional projection example, use an environment with PyTorch 2.x.
It trains two gates on a small frozen layer and fits a selector on the CPU.

```sh
cd cell_operator
python -B example.py
python -B -m unittest -v
```

## Local glossary and rules

- **Base function**: `base(address)`, the callable representing the original
  model's response. The reference reads it but never changes it.
- **Address**: the small numeric vector used to locate an example. The demo is
  one-dimensional.
- **Pole** pairs a centre with the learned correction wanted there. Its **splat** is the surrounding region of influence.
- **Selector** computes an **address code** with one activation per gate. Within its radius,
  `a_i(x)=exp(-||x-c_i||²/(2 sigma²))`; beyond the radius, the activation is
  exactly zero.
- **Gate weight**: the scalar coefficient multiplying that activation. Fitting
  creates a zero-start gate and assigns its own coefficient from
  `target - base(address)`. Previously learned gate coefficients are frozen.
- **Overlap**: when multiple gates are within radius, their weighted
  activations add. Adding a gate can therefore change predictions near its
  center, while old gate parameters remain unchanged.
- **Withdrawal**: remove gates with a matching concept id. Surviving centers
  and coefficients remain unchanged; no training examples are replayed.
- **Compiled radial basis function (RBF)** is a separate direct fit using distances to the centres. Its targets are the
  individual frozen gate responses at their own centers (a one-gate code),
  rather than the sum from overlapping gates or the original example targets.
  It solves a small linear system and stores only centers and coefficients.
  At inference it evaluates that direct function with the same hard radius
  rule; it does not call or store individual gate blocks.

## Synthetic demo

The demo uses frozen `f0(x)=0`, `sigma=0.5`, radius `1.0`, and three examples:
`(0,+1)`, `(1,0)`, `(2,-1)`. The gate weights are `(+1,0,-1)`. Gate
predictions at `x = 0, 0.5, 1, 1.5, 2` are `(+1, +0.606531, 0, -0.606531,
-1)`. A query at `x=5` has no active gates and returns the unchanged base.
The demo prints the compiled direct-RBF values and the effect of withdrawing
the first gate.

`contrast_demo.py` is a second, separate example. It uses the same three
addresses with nonzero, distinct targets `(1, 0.4, -1)`, `sigma=0.5`, and
radius `1.35`. The wider radius makes neighboring gates overlap at each pole.
The compiled function targets each pole's own frozen gate response (the
one-gate code), while the retained GCM response sums all active gates. It shows
how direct compilation changes coefficients and recovers those individual
pole targets even when the retained sum has overlap error. Between poles, the
two functions can differ. This contrast makes compilation behavior visible;
it is not a new benchmark or a claim of general fidelity.

Run it with `python -B contrast_demo.py`; the main tests include assertions for
distinct coefficients, overlap, and pole-value fidelity.

## Three separate reference modules

- [`gcm_reference.py`](gcm_reference.py) is the tiny standard-library teaching
  implementation above. It shows zero-start additions, frozen old gate
  weights, exact radius cutoffs, and a separate direct RBF compile/rebuild.
- [`cell_operator/`](cell_operator/README.md) is an optional PyTorch CPU
  reference for a trainable cell on one frozen projection. It demonstrates a
  learned selector and synthetic updates to a fresh correction block. It is a
  more detailed operator example and has its own run instructions and tests.
- [`trace_audit/`](trace_audit/README.md) is a standalone audit of an existing
  sealed score table. It recomputes aggregate counts from that table; it does
  not train a model, run inference, or validate either software example.

These directories answer different questions: a small concept demo, a
projection-level CPU example, and a score-table audit. Results from one should
not be read as validation of another.

## Citation

James Antoniadis (2026). [*Gated Cell Manifolds for continual learning in frozen neural networks*](https://www.alphaxiv.org/abs/2612.gated-cell-manifolds-continual-learning). alphaXiv preprint.

James Antoniadis originated the GCM approach. OpenAI coding assistants helped
implement experiments, check results and prepare the manuscript and examples.
