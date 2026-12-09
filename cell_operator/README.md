# A trainable Gated Cell for a frozen projection

This optional PyTorch example implements the retained-block calculation used in the paper. It is a small CPU reference for one projection, with an example training loop and a learned selector. No model download is required. The score audit and browser demonstration work independently of PyTorch.

With Python 3.10+ and PyTorch 2.x installed, run from this directory:

```sh
python -B example.py
python -B -m unittest -v
```

## What changes during learning?

The base node is one row of the original linear layer. Its parameters are fixed. The cell reads that layer's input and **adds to one output channel**. For a packed projection, pass only the value slice to the correction, leaving other channels unchanged. Each cell reads 16 groups of four input features. These groups are its receptive fields. Each supplies 15 terms, including one constant, to a quadratic function.

A **gate** is a fitted set of coefficient rows for all the cells at a site. A **site** is the output interval that receives corrections. A new private fit means that only one fresh, zero-initialised block is optimised. When the fit ends it is frozen. The example's supervised targets are small synthetic regression signals. In a language model the loss instead comes from target token predictions downstream.

A **pole** pairs an activation address with the desired gate function. Here the selector sees one address per training position and learns a code with one coordinate per gate. Its joint fit revisits old addresses, a form of functional replay. Zero codes train the selector on example base-only addresses. A fitted selector can be wrong away from those examples. The browser's hard radius is a different construction.

At inference, the **manifold** maps each token's reference vector to a working function. The selector produces real-valued coordinates with no softmax. They multiply the corresponding frozen blocks to generate a new row of weights for each cell. This lets adjacent tokens have different working weights. The reference vector is distinct from the local input on which those weights operate. In a full transformer use a separate uncorrected reference pass and its own cache, with the corrected pass sharing the same token history.

The example demonstrates acquisition, recompilation and batch inference. It omits the host, tokenizer, large-model streaming, data and hardware controls used for TRACE. Its printed diagnostics describe synthetic fixtures only. No performance claim follows from them.
