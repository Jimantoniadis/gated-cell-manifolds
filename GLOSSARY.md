# Gated Cell Manifold in plain language

Start with a pretrained network. Suppose one of its outputs would be **1.20** for the input now arriving. Keep the original calculation. Put a second calculation beside it. If the second one supplies **+0.45**, the following operation receives **1.65**. Only the second calculation needs new weights. The question is how to produce the right ones as the text changes.

## One token from start to finish

1. Read a unit of text in context. Record a list of numbers from the unchanged model. This is the **address**.
2. Feed the address to a **selector**. In the two-task experiment it returned two numbers, one per gate.
3. Combine the gate weights according to those numbers. The whole map from address to the function used at that position is the **manifold**.
4. Apply the resulting function to the input arriving at each **cell**. Add that cell’s result to its base channel.
5. Repeat for the next token. The address can change. Even the same word can have a different address in a different sentence.

For example, “bank” beside “river” and “bank” beside “interest rate” share a spelling. Their contexts can produce different internal signals. This illustrates what an address can represent. The study did not test this particular word pair.

## The core vocabulary

### Base node

One original output channel in the pretrained network. Its row of weights and any bias remain fixed. If the correction is zero, that channel gives its original result for the same input.

### Epinode

A gated cell attached beside an original output channel. It reads the same incoming signals and adds a correction before the next operation. The name draws on the epigenome analogy. The original information remains intact while the context changes its effect. One can attach epinodes to selected channels or to every output of a projection.

### Site and gated cell

A site is where the model calculates a set of outputs. A cell reads the local input alongside an original channel and adds a correction to that channel. It does not change neighbouring rows.

### Receptive field

The small group of signals a cell examines together. Here four signals give 15 terms, including products and a constant. The weights on those terms determine the correction.

### Gate

A learned correction function. In the benchmark one task supplies a set of weights spanning many cells. Calling it a gate can be misleading if it suggests a simple on/off switch.

### Address

A list of numbers describing the current token in context. A token is a unit of text. The model computes an address from internal activity, so the same word can have different addresses.

### Pole and splat

A pole anchors a desired function at an address. Think of a tent pole whose foot fixes the location and whose top sets the desired shape. A splat describes how far its influence spreads.

### Manifold

The map from addresses to working functions. It takes the fixed base and learned functions as ingredients. A point between two anchors may yield a combination of their weights.

### Selector and code

The selector reads the address. It outputs a code, one number per gate in the two-task study. These numbers set the contributions of the gates. Negative contributions are allowed.

### Working weights

The temporary numbers used to evaluate a cell now. The benchmark combines stored gate weights for each token. A separate design uses a decoder that emits the numbers directly.

### Zero start and era

A new correction starts at zero. An era is one learning stage, such as adding the monetary policy task. An epoch is one pass over the examples within a stage.

### Compilation

Fitting a shared rule for using the available functions. Here the selector practises on saved addresses and their desired codes, including earlier ones. This is functional replay.

### Forgetting

A previously correct answer becomes wrong. A stored gate can survive while the selector stops calling it correctly. Deliberate withdrawal means rebuilding without a chosen gate.

## What exactly is generated?

A **weight** is a multiplier. A **bias** is an offset. In the cell a coefficient on the constant term supplies an offset. The other coefficients multiply signals, squares or products of signals. The collection of coefficients defines a **function**, a rule for converting inputs into an output. The same function can therefore return different numbers for different local inputs.

In the **retained-block version**, the selector supplies a code. For illustration, assume the code is (0.70, 0.30). If the same position in two stored gate blocks contains 0.20 and −0.10, the working weight is 0.70 × 0.20 + 0.30 × (−0.10) = **0.11**. Repeat for each coefficient. Such a combination is sometimes called a **hybrid weight**. The real code can be signed and need not sum to one. The TRACE comparison used this version.

In the **direct decoder version**, a fitted function emits the coefficients from the address without consulting the original gate blocks at inference. This was tested separately on a smaller model. The tiny scalar example uses a related direct fit for one output. The 27-billion-parameter results do not measure that version.

### Why use the word “manifold”?

Imagine the base model as a sheet with zero added correction. Each pole fixes a desired function at a location. The shape between these locations determines what a new address receives. This is why we describe the map as a **function of functions**. A picture of a sheet compresses many dimensions into two. It does not imply a mathematical proof of smoothness, or that the learned map hits every target exactly.

### Can the base be identified by absence?

In the teaching example a fixed **radius** sets how far an address can be from a centre. The **width** controls how quickly its influence fades before that boundary. All influences are zero outside their radii. There is no need to represent the base by its own pole. The measured TRACE selector instead learned approximate zero output on a small number of calibration positions. It has no hard distance guarantee. Zero correction at one layer also cannot undo an earlier change to its input.

## Reading the reference implementation

- **Gaussian** describes a bell-shaped influence. A **radial basis function** (RBF) is a response set by distance from a centre. The toy uses a Gaussian with an additional hard cutoff. Distance exactly equal to the radius is included.
- **Overlap** means several gates contribute to the same query. With width 0.5 and radius 1.35, the second gate contributes about 0.054 at the first address. Its frozen neighbour still contributes 1. The sum becomes 1.054.
- **Direct fit** in the toy solves for coefficients so the compiled curve passes through each individual gate’s own centre target. It does not aim to copy the overlapping sum. It may differ between centres. The full-sized selector uses a different fit.
- **Withdrawal** in the demo removes a centre and refits the direct curve from the remaining targets. A related memory may still produce similar content. Withdrawal alone cannot certify deletion of a fact from every part of a system.
- **Private fit** means the optimiser updates only the new gate. The word “private” refers to parameter separation. It makes no data privacy claim.
- **Fat Pole** is the project name for teaching one concept through several grounded views, for example a statement and its valid inverse. It changes the training examples. Enlarging the radius changes access instead. The TRACE comparison did not test Fat Pole augmentation as an intervention.

## Reading the study

- **Attention and V.** Attention moves information between text positions. Queries and keys help decide which positions matter. Values (V) carry content. The output projection combines the resulting signals. GCM added corrections only to the values in this comparison.
- **Native or base** means the original model running without learned adjustments. A **checkpoint** is a saved model state at one point in training.
- **TRACE-500** supplies 500 training examples per task here. We used two of eight tasks. **C-STANCE** asks for a Chinese writer’s attitude towards a target. **FOMC** refers to the Federal Open Market Committee. The task classifies monetary policy language as favouring tighter policy, easier policy or neither.
- **Sequential LoRA** is the comparison method. Low-rank adaptation learns an update as a product of smaller matrices. The same adapter continued training on task two. It did not get a new isolated adapter per task.
- **Acquisition** is learning the current task. **Retention** asks which previously correct items remain correct after further training. A net gain of one can include three recovered answers and two losses.
- **Strict accuracy** counts correct answer labels under the fixed scoring rule. A response can express the right idea and still miss the required label format. **EOS** is the model’s end-of-sequence signal.
- **Paired** means both methods faced the same test item. **Held out** means excluded from fitting. **Disjoint** in the audit removes exact training-prompt matches. It cannot rule out a paraphrase or pretraining exposure.
