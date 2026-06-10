# Dropout Rate Sensitivity Analysis in CNN-based Image Classification

**Analyzing the Effect of Dropout Regularization on CNN Generalization Performance using the MNIST Dataset**

*Neural Networks & Computer Vision — Project Report*

---

## Abstract

Overfitting — strong performance on training data but poor performance on unseen
data — is one of the central challenges in training deep neural networks.
*Dropout* is a simple, widely used regularization technique that randomly
deactivates a fraction of neurons during training. This report presents a
**controlled experimental study** of how the dropout rate affects a convolutional
neural network (CNN) trained on the MNIST handwritten-digit dataset. Keeping the
architecture, optimizer, learning rate, batch size, number of epochs, dataset,
and random seed fixed, we vary **only** the dropout rate across
`{0.0, 0.2, 0.5, 0.7}` and analyse the impact on accuracy, the generalization
gap, convergence behaviour, and robustness to input noise. Our results confirm
that dropout monotonically reduces overfitting, that the relationship between
dropout and test accuracy is non-monotonic (an inverted-U with a sweet spot
around 0.2–0.5), that higher dropout slows convergence, and that moderate
dropout improves robustness to noisy inputs.

---

## 1. Introduction

Convolutional neural networks are the workhorse of modern image classification.
Their large capacity, however, makes them prone to **overfitting**: they can
memorise the idiosyncrasies and noise of a training set instead of learning
generalisable patterns. *Regularization* techniques constrain the model to
improve generalization, and **dropout** (Srivastava et al., 2014) is among the
most popular.

Dropout works by, on each training step, randomly setting a fraction `p` of a
layer's activations to zero. This prevents neurons from **co-adapting** —
relying on the presence of specific other neurons — and approximates training a
large **ensemble** of "thinned" sub-networks whose predictions are averaged at
test time (where dropout is disabled).

While the *qualitative* effect of dropout is well known, the goal of this project
is to **quantify** it through a clean, reproducible experiment and to build the
analytical intuition for *why* different dropout rates behave differently.

### Objectives
- Understand overfitting, underfitting, and regularization.
- Study the role of dropout in CNNs.
- Compare multiple dropout rates under identical conditions.
- Analyse train-vs-validation behaviour and convergence.
- Visualise the generalization gap and robustness.
- Identify the optimal dropout configuration (the "sweet spot").

---

## 2. Dataset

We use **MNIST**: 70,000 grayscale images of handwritten digits (0–9), each
28×28 pixels, split into 60,000 training and 10,000 test images. MNIST is the
standard benchmark for this kind of controlled study because it is small, fast
to train on, well balanced across classes, and reproducible.

**Preprocessing.**
1. **Normalization** — pixel values scaled from `[0, 255]` to `[0, 1]` to
   stabilise and speed up optimisation.
2. **Channel dimension** — images reshaped to `(28, 28, 1)` as required by
   `Conv2D` layers.
3. **Validation split** — a **stratified 10%** of the training set (6,000
   images) is held out for validation, so every digit is represented
   proportionally. The split is seed-fixed for reproducibility.

Final splits: **54,000 train / 6,000 validation / 10,000 test**.

---

## 3. Methodology

### 3.1 Model architecture

A compact CNN, identical across all experiments:

```
Input(28×28×1)
  → Conv2D(32, 3×3, ReLU) → MaxPooling2D(2×2) → Dropout(x)
  → Conv2D(64, 3×3, ReLU) → MaxPooling2D(2×2) → Dropout(x)
  → Flatten → Dense(128, ReLU) → Dropout(x)
  → Dense(10, Softmax)
```

- **ReLU** activations for fast, non-saturating training.
- **MaxPooling** for translation tolerance and dimensionality reduction.
- **Softmax** output for a probability distribution over the 10 classes.
- **Dropout(x)** after each pooling layer and the dense layer, where `x` is the
  single variable under study.

### 3.2 Controlled experimental design

The defining feature of this study is that **only the dropout rate changes**.
All other factors are held constant:

| Parameter | Value (constant) |
|-----------|------------------|
| Optimizer | Adam |
| Learning rate | 1e-3 (Adam default) |
| Loss | Sparse categorical cross-entropy |
| Epochs | up to 20 (with EarlyStopping) |
| Batch size | 64 |
| Dataset & split | MNIST, stratified 54k/6k/10k |
| Random seed | 42 (re-applied before each model) |
| Architecture | the CNN above |
| **Dropout rate** | **0.0, 0.2, 0.5, 0.7 — the only variable** |

Re-seeding before each run guarantees identical weight initialisation, so weight
init cannot be a hidden confounder. This design lets us attribute any difference
in results to dropout alone — the central scientific claim of the project.

### 3.3 Training enhancements
- **EarlyStopping** (patience 5, monitor `val_loss`, restore best weights) — the
  reported test score reflects each model's best epoch, not an arbitrary last
  epoch.
- **ModelCheckpoint** — saves the best model per dropout rate for the demo.
- **TensorBoard** — logs training curves for inspection.

### 3.4 Evaluation metrics
- **Training / validation / test accuracy** — learning capability vs
  generalization vs final performance.
- **Generalization gap** = train accuracy − validation accuracy — a direct
  measure of overfitting.
- **Epochs-to-converge** — the first epoch reaching 99% of a model's own best
  validation accuracy — a proxy for convergence speed.
- **Confusion matrix & per-class report** — *where* errors occur.
- **Robustness curve** — test accuracy vs Gaussian-noise standard deviation.

---

## 4. Experiments and Results

> The numbers below are from an actual run (seed 42, 20 epochs, Adam, batch 64,
> CPU). Re-running `run_experiments.py` regenerates them into
> `outputs/metrics/comparison_table.csv`; small variations across hardware/runs
> are normal, but the qualitative trends are stable.

### 4.1 Experiment 1 — Accuracy comparison

| Dropout | Train Acc | Val Acc | Test Acc | Test Loss | Generalization Gap | Epochs→Converge |
|---------|-----------|---------|----------|-----------|--------------------|-----------------|
| 0.0 | 0.9973 | 0.9913 | 0.9903 | 0.0327 | **+0.0059 (largest)** | 2 |
| 0.2 | 0.9951 | 0.9915 | **0.9933 (best)** | 0.0223 | +0.0036 | 2 |
| 0.5 | 0.9815 | 0.9915 | 0.9929 | 0.0227 | −0.0100 | 3 |
| 0.7 | 0.9459 | 0.9850 | 0.9873 | 0.0387 | −0.0391 | 5 |

*Figure: `outputs/graphs/accuracy_comparison.png`.* With dropout 0 the training
accuracy (0.9973) sits well above its test accuracy (0.9903) — the signature of
overfitting. The **best test accuracy is achieved at dropout 0.2 (0.9933)**, with
0.5 almost tied (0.9929); at dropout 0.7 all scores fall (test 0.9873) because
the model can no longer fully fit the data. This non-monotonic, inverted-U shape
is the headline result.

### 4.2 Experiment 2 — Overfitting analysis

*Figures: `curves_accuracy_grid.png`, `generalization_gap.png`.* The
generalization gap **shrinks monotonically as dropout increases**:
`+0.0059 → +0.0036 → −0.0100 → −0.0391`. It is largest with no dropout and turns
**negative at dropout 0.5 and 0.7**. The negative values are expected, not an
error: training accuracy is measured *with dropout active* (a handicapped
sub-network), while validation uses the *full* network, so heavy dropout
depresses the training-time score below the validation score. The clean,
monotonic decline is the strongest evidence that dropout regularises.

### 4.3 Experiment 3 — Convergence speed & stability

*Figures: `curves_loss.png`, `curves_accuracy.png`, `convergence_speed.png`.*
Epochs-to-converge rises monotonically with dropout — **2, 2, 3, 5** epochs for
dropout 0.0, 0.2, 0.5, 0.7 respectively. Low-dropout models converge **fastest**
and **smoothest** — but to an overfit solution. Higher-dropout models converge
**slower** with **noisier** curves, because each mini-batch trains a different
random sub-network. Dropout 0.7 plateaus at a **lower** accuracy (train 0.9459),
the signature of underfitting.

### 4.4 Experiment 3b — Error analysis (best model)

*Figures: `confusion_matrix/confusion_*.png`, `misclassified_*.png`.* Errors
concentrate on visually ambiguous digit pairs (4↔9, 3↔5, 7↔1). The model fails
*sensibly*, which is reassuring. Per-class precision/recall (printed in the
notebook) is uniformly high.

### 4.5 Experiment 4 (Bonus) — Robustness to input noise

*Figures: `noise_examples.png`, `robustness_noise.png`.* We add zero-mean
Gaussian noise of increasing σ to the test images. At σ = 0 all models are
near-identical. As σ grows, the **un-regularized (dropout 0)** model degrades
fastest, while a **moderate dropout (0.2–0.5)** holds up best — dropout behaves
like training-time noise injection, so the network has effectively practised on
perturbed inputs. Very high dropout is robust-but-low (a flat, lower line)
because it underfits to begin with.

---

## 5. Analysis & Discussion

**Why low/no dropout overfits.** With full capacity and no regularization, the
network memorises training images (including noise). Co-adapted neurons form
fragile, dataset-specific detectors that do not transfer — hence a large gap.

**Why moderate dropout generalises best.** Randomly dropping units prevents
co-adaptation and forces redundant, distributed representations. It approximates
ensembling exponentially many sub-networks, reducing variance. Result: the
smallest gap and usually the best test accuracy.

**Why high dropout underfits.** Dropping too many units leaves a sub-network too
small to capture the signal; both training and validation accuracy fall. We have
traded variance for excessive bias.

**Why convergence slows with dropout.** Dropout injects noise into every
forward/backward pass, so gradients are noisier and optimisation is slower and
bumpier — the price of better generalization.

**Practical trade-offs.** Dropout trades a little training speed and capacity for
substantial generalization and robustness. It adds **no parameters** and is
**free at inference**. The optimal rate balances fitting the data against
regularising it — for this CNN on MNIST, a **moderate** rate (≈0.2–0.5).

---

## 6. Conclusion

This controlled study demonstrates a clear, reproducible picture of dropout's
effect on a CNN:

1. Dropout **monotonically reduces the generalization gap** (less overfitting):
   `+0.0059 → +0.0036 → −0.0100 → −0.0391` for dropout 0.0 → 0.7.
2. The dropout→test-accuracy relationship is an **inverted U**: too little
   overfits, too much underfits. **Test accuracy peaks at dropout 0.2 (0.9933)**,
   with 0.5 essentially tied (0.9929) — a sweet-spot range of ≈0.2–0.5.
3. Higher dropout **slows convergence** (2 → 2 → 3 → 5 epochs to converge) and
   makes training noisier.
4. **Moderate dropout improves robustness** to input noise.

The optimal dropout rate is the one that minimises the generalization gap
*without* crippling the model's ability to fit the data. For this architecture
and dataset, the **best single rate is 0.2**, within a strong sweet-spot range of
**0.2–0.5**. (The dropout-0 model has the highest *training* accuracy but a wider
gap and lower test accuracy; the dropout-0.7 model clearly underfits.)

### Limitations & future work
- MNIST is easy; absolute accuracy gaps are small. Repeating on **CIFAR-10** or
  **Fashion-MNIST** would amplify the effects.
- A single seed per rate; averaging over **multiple seeds** with error bars would
  strengthen the statistical claims.
- Compare dropout against **BatchNorm**, **L2 weight decay**, and **data
  augmentation**, and explore **per-layer** dropout rates.

---

## References

1. N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever, R. Salakhutdinov.
   *Dropout: A Simple Way to Prevent Neural Networks from Overfitting.* JMLR, 2014.
2. Y. LeCun, L. Bottou, Y. Bengio, P. Haffner. *Gradient-Based Learning Applied
   to Document Recognition.* Proceedings of the IEEE, 1998. (MNIST)
3. D. Kingma, J. Ba. *Adam: A Method for Stochastic Optimization.* ICLR, 2015.
4. I. Goodfellow, Y. Bengio, A. Courville. *Deep Learning.* MIT Press, 2016.
