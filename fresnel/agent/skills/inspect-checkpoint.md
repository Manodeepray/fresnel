---
name: inspect-checkpoint
description: Explain what a trained model has learned using the Inspector views (lens, attention, patching, directions, weights).
---
1. `list_checkpoints`, pick a ref. For arithmetic use prompts like `12+07=`.
2. `inspect_lens(ref, text)`: at which layer does the right next token become
   top-1? Report the layer and its probability.
3. `inspect_attention(ref, text)`: which heads are labelled (previous-token,
   first-token sink, induction)? Mention the strongest scores.
4. `inspect_patching(ref, clean, corrupt)`: same length prompts differing in one
   operand digit. The layers/components with the largest effect carry the answer.
5. `inspect_direction(ref, positive, negative)`: >= 2 prompts per set; reports
   the best layer and separation for a concept (e.g. carry vs no carry).
6. `inspect_weights(ref)` or `inspect_weights(ref, compare_to)`: spectra, stable
   rank, Hill alpha; with two refs, which matrices changed most (dW).
7. Installed plugins may add `inspect_*` functions: `list_plugins`, then
   `inspect_plugin`.
State findings as claims with the numbers behind them; say what would falsify them.
