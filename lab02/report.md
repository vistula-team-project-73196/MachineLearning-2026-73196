# Lab 2: A neural network from scratch

## Goal

Build a two-hidden-layer classifier for the scikit-learn digits in plain NumPy: forward pass, cross-entropy loss and hand-derived backpropagation, without any autograd. Prove the gradients correct with a numerical check, see how the learning rate and the width change training, and measure what the forward and backward passes cost.

## Method

**Data.** `load_digits`: 1797 images of 8×8 pixels, i.e. 64 features with values 0–16, and 10 classes. Inputs are divided by 16, labels are one-hot encoded, and the split is 70/30, stratified, `random_state=42`, giving 1257 training and 540 test samples.

**Architecture (item 2, designed on paper).** 64 → W → ReLU → W → ReLU → 10 → softmax, for W = 16 and W = 64.

| Layer | Input | Weights | Bias | Output | Parameters, W = 16 | Parameters, W = 64 |
|---|---|---|---|---|---|---|
| Hidden 1 | (N, 64) | (64, W) | (W,) | (N, W) | 1,040 | 4,160 |
| Hidden 2 | (N, W) | (W, W) | (W,) | (N, W) | 272 | 4,160 |
| Output | (N, W) | (W, 10) | (10,) | (N, 10) | 170 | 650 |
| **Total** |  |  |  |  | **1,482** | **8,970** |

**Initialisation.** Biases are zero and weights are drawn from a normal distribution. The manual's N(0, 0.01) is ambiguous: the second argument can be the standard deviation or the variance. It is read here as variance 0.01, i.e. σ = 0.1, for every result below. The literal σ = 0.01 was run through the same gradient check and training grid as a control (the `_std0.01` result files); conclusion 1 explains why it cannot meet the manual's criteria.

**Loss.** Mean cross-entropy over the batch, computed from a numerically stable log-softmax (the row maximum is subtracted before the exponent).

**Gradients, derived by hand with the chain rule (item 5).** For a batch $X$ of $N$ rows the forward pass is
$Z_1 = XW_1 + b_1$, $A_1 = \mathrm{ReLU}(Z_1)$, $Z_2 = A_1W_2 + b_2$, $A_2 = \mathrm{ReLU}(Z_2)$, $Z_3 = A_2W_3 + b_3$, $P = \mathrm{softmax}(Z_3)$,
and the loss is $L = -\frac{1}{N}\sum_n \sum_k Y_{nk} \log P_{nk}$.

1. Softmax with cross-entropy. For one row, $\partial p_k / \partial z_j = p_k(\delta_{kj} - p_j)$, so
   $\partial L_n / \partial z_j = -\sum_k y_k (\delta_{kj} - p_j) = p_j \sum_k y_k - y_j = p_j - y_j$,
   because a one-hot row sums to 1. With the batch mean this gives $dZ_3 = (P - Y)/N$, shape $(N, 10)$.
2. A linear layer $Z = AW + b$ with upstream gradient $dZ$ gives $dW = A^\top dZ$ (the shape of $W$),
   $db = \sum_n dZ_{n,:}$ (the shape of $b$) and $dA = dZ\,W^\top$ (the shape of $A$).
3. ReLU lets the gradient through only where its input was positive: $dZ = dA \odot \mathbf{1}[Z > 0]$.

Going backwards: $dW_3 = A_2^\top dZ_3$ $(W \times 10)$; $dZ_2 = (dZ_3 W_3^\top) \odot \mathbf{1}[Z_2 > 0]$ and
$dW_2 = A_1^\top dZ_2$ $(W \times W)$; $dZ_1 = (dZ_2 W_2^\top) \odot \mathbf{1}[Z_1 > 0]$ and $dW_1 = X^\top dZ_1$ $(64 \times W)$;
every bias gradient is the column sum of its $dZ$. The input is not trained, so $dX$ is never computed.
The first test of the implementation was that every gradient has exactly the shape of its parameter.

**Gradient check.** Batch of the first 32 training samples, float64 throughout. For each width, 10 random weights from W1, W2 and W3 are nudged by ±1e-5 and the central difference is compared with the analytic slope; relative error = |analytic − numeric| / max(|analytic|, |numeric|), pass below 1e-6. Weights whose analytic gradient is exactly zero (dead ReLU paths) are skipped and redrawn, because they would pass without testing anything (1 skipped for W = 16, 5 for W = 64).

**Training.** Plain mini-batch SGD, batch 32, training set reshuffled every epoch, 50 epochs, for every learning rate in [0.001, 0.01, 0.1] and width in [16, 64]. Every run starts from a fresh initialisation with seed 42. Train loss, test loss and test accuracy are logged after every epoch (`training_log.csv`).

**Timing.** One warm-up, then 100 forward-plus-backward passes timed with `time.perf_counter`; the forward and the backward interval come from the same pass; medians are reported. Batches of 32 and 1257 rows (the whole training set), both widths.

**Environment.** Python and library versions are in `results/versions.txt`. Python and NumPy are seeded with 42; torch is not imported in this lab, so there is nothing to seed there. Hardware: CPU: Intel(R) Core(TM) i7-9850H CPU @ 2.60GHz; Logical cores: 12; OS: Windows-10-10.0.26300-SP0; Python 3.11.8, numpy 1.26.4.

## Results

### Sanity checks (items 3 and 4)

- train (1257, 64), test (540, 64), one-hot train (1257, 10)
- W=16: 1482 parameters; output shape (1257, 10); max |row sum - 1| = 4.4e-16 (ok, limit 1e-6); untrained loss 2.3021 (ln 10 = 2.3026); gradient shapes match parameters: True
- W=64: 8970 parameters; output shape (1257, 10); max |row sum - 1| = 4.4e-16 (ok, limit 1e-6); untrained loss 2.3199 (ln 10 = 2.3026); gradient shapes match parameters: True

### Gradient check (item 5)

| W | Weight | Index | Analytic | Numeric | Relative error | Result |
|---|---|---|---|---|---|---|
| 16 | W3 | 6,5 | 9.986666e-03 | 9.986666e-03 | 1.35e-09 | pass |
| 16 | W2 | 10,8 | -5.155936e-05 | -5.155936e-05 | 1.32e-07 | pass |
| 16 | W2 | 11,12 | -8.786711e-04 | -8.786711e-04 | 3.31e-09 | pass |
| 16 | W1 | 17,1 | -7.357173e-05 | -7.357173e-05 | 5.71e-08 | pass |
| 16 | W1 | 20,14 | -6.162482e-03 | -6.162482e-03 | 5.87e-10 | pass |
| 16 | W3 | 1,2 | 1.287973e-05 | 1.287972e-05 | 4.37e-07 | pass |
| 16 | W3 | 7,5 | 7.172313e-05 | 7.172312e-05 | 1.63e-07 | pass |
| 16 | W3 | 14,5 | 4.765335e-03 | 4.765335e-03 | 3.74e-09 | pass |
| 16 | W3 | 6,6 | 7.606478e-03 | 7.606478e-03 | 1.49e-10 | pass |
| 16 | W3 | 8,4 | 9.272502e-04 | 9.272503e-04 | 5.88e-09 | pass |
| 64 | W1 | 10,4 | 8.839329e-04 | 8.839328e-04 | 1.90e-08 | pass |
| 64 | W2 | 23,46 | -2.527086e-04 | -2.527086e-04 | 5.85e-09 | pass |
| 64 | W2 | 19,27 | 1.551736e-03 | 1.551736e-03 | 1.03e-09 | pass |
| 64 | W1 | 4,29 | -2.665617e-03 | -2.665617e-03 | 6.91e-09 | pass |
| 64 | W1 | 21,17 | 5.678907e-03 | 5.678907e-03 | 1.10e-09 | pass |
| 64 | W2 | 4,30 | 2.468676e-03 | 2.468676e-03 | 4.79e-09 | pass |
| 64 | W2 | 52,11 | -1.878479e-03 | -1.878479e-03 | 3.67e-09 | pass |
| 64 | W2 | 33,54 | 2.855890e-03 | 2.855890e-03 | 8.15e-09 | pass |
| 64 | W1 | 26,48 | -5.006485e-03 | -5.006485e-03 | 7.32e-10 | pass |
| 64 | W3 | 2,0 | -6.707816e-03 | -6.707816e-03 | 2.77e-10 | pass |

W = 16: 10/10 below 1e-6 (worst 4.37e-07) and W = 64: 10/10 below 1e-6 (worst 1.90e-08). The manual's criterion of at least 9 of 10 is met for both widths. The control with σ = 0.01 gives 6/10 (worst 1.00e-04) and 6/10 (worst 1.92e-06).

### Training (item 6)

![Training loss curves, σ = 0.1](results/loss_curves.png)

Final test accuracy after 50 epochs:

| Learning rate | W = 16 | W = 64 | W = 16, σ = 0.01 | W = 64, σ = 0.01 |
|---|---|---|---|---|
| 0.001 | 21.7% | 35.7% | 10.2% | 10.2% |
| 0.01 | 56.9% | 90.0% | 10.2% | 10.2% |
| 0.1 | 94.8% | 96.1% | 67.2% | 94.4% |

![Training loss curves, control σ = 0.01](results/loss_curves_std0.01.png)

### Timing (item 7)

| W | Batch | Forward, ms | Backward, ms | Backward / forward | FLOP prediction |
|---|---|---|---|---|---|
| 16 | 32 | 0.1001 | 0.1081 | 1.08 | 1.29 |
| 16 | 1257 | 1.4650 | 1.3869 | 0.95 | 1.29 |
| 64 | 32 | 0.1384 | 0.1745 | 1.26 | 1.54 |
| 64 | 1257 | 3.2439 | 3.9773 | 1.23 | 1.54 |

## Conclusions

1. **The initialisation scale decides whether the same network learns at all.** With σ = 0.01 the two ReLU layers shrink the signal so much that the logits stay close to zero, the softmax stays uniform and the loss sits at ln 10: 4 of 6 runs never leave chance level (~10%), and only lr = 0.1 wakes up, late (best 94.4%). The same tiny activations make the gradients tiny, so the float64 rounding of the central difference (about 1e-11 after dividing by 2h) becomes comparable to them and the gradient check fails although the formulas are right. With σ = 0.1 all checks pass and the best run reaches 96.1%. Scaling σ with the layer width is exactly what Xavier/He initialisation does.

2. **Over 50 epochs of plain SGD the learning rate matters more than the width.** lr = 0.001 barely moves the loss (21.7% for W = 16, 35.7% for W = 64), lr = 0.01 is still descending at epoch 50 (56.9% / 90.0%), and lr = 0.1 converges without diverging (94.8% / 96.1%). Width helps most when the steps are small: the wider network has more units passing useful gradient per step. At lr = 0.1 the two widths end 1.3 points apart.

3. **"Backward costs twice the forward" is a rule for big matrices, not a law.** Counting the matrix products (forward: three, backward: five, two per layer minus the input gradient that is never needed) predicts backward/forward = 1.29 for W = 16 and 1.54 for W = 64. Measured on the whole training set: 0.95 and 1.23, so the ratio grows with the width as the products start to dominate. For W = 16 backward is even faster than forward: its 64×16 products are cheap, while the forward pass also pays for the element-wise exp and log of the softmax. On a batch of 32 both passes take under 0.14 ms and the ratio mostly reflects NumPy call overhead. Backward dominates only once matrix multiplication dominates, i.e. with wider layers and bigger batches.
