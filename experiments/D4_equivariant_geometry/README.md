# D4-equivariant geometry (pre-registered gate)

Question: Can a fixed test-time D4 transform ensemble of the frozen E0
checkpoint reduce Card and Reference axis error together, without any
case-level selection?

This is a *system-level* test. The deployable system is:

1. Same input image and same frozen checkpoint.
2. Eight fixed transforms of the preprocessed image: identity, 90/180/270
   rotations, horizontal/vertical flips, and the two transposed variants.
3. Sliding-window logits for each transform, inverse-transformed back to the
   original grid, softmax-averaged.
4. Argmax mask -> the official `axes_from_mask` geometry -> official metrics.

No fold, label, checkpoint, threshold, geometry, or evaluation code is changed.
The Retrospective 621-case OOF split is the only development set. Multicenter
(442) and Prospective (411) are untouched until the gate passes and the scheme
is frozen.

## Pre-registered decision

- Run Fold 0 first, all 125 validation cases, no case selection.
- Primary endpoint: official Full Angle MAE, paired against the frozen E0
  Fold-0 predictions.
- Secondary: Card MAE, Reference MAE, Mean Dice, ID4/ID5/ID6 Dice, valid count.
- The gate passes only if Full MAE improves, Card and Reference both improve,
  and no severe Dice regression or invalid-case increase appears.
- If the gate fails, do not tune the transform set, weights, or thresholds.
- If it passes, repeat the identical fixed scheme on the remaining folds, then
  externally; external data must not influence any choice.

The historical E0 validation PNGs are kept as the frozen baseline. This
experiment also reports a same-protocol re-inference of the identity transform
so that any difference between "historical PNG" and "current GPU run" is
visible rather than hidden.
