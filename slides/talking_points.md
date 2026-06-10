# Presentation Outline & Talking Points
### Dropout Rate Sensitivity Analysis in CNN-based Image Classification
*Target: ~15 slides, 10–12 minutes.*

> Each slide below lists the **content** (what goes on the slide — keep it
> visual, few words) and the **script** (what you say). Insert figures from
> `outputs/graphs/` and `outputs/confusion_matrix/` where indicated.

---

### Slide 1 — Title
**Content:** Project title · team names · course · a clean MNIST-digit graphic.
**Script:** "Our project studies how one hyper-parameter — the dropout rate —
controls overfitting in a CNN, using a carefully controlled experiment."

### Slide 2 — The problem: overfitting
**Content:** Cartoon of train accuracy ↑ while test accuracy ↓; one-line
definition.
**Script:** "Deep networks can memorise training data and fail on new data.
That gap between training and real performance is overfitting — the problem we
attack."

### Slide 3 — The idea: dropout
**Content:** Before/after diagram of a dense layer with some units crossed out.
**Script:** "Dropout randomly switches off neurons during training, so the
network can't rely on any single unit. It's like training a huge ensemble of
smaller networks and averaging them."

### Slide 4 — Research question
**Content:** "How does the dropout rate affect overfitting, convergence,
accuracy, and robustness — all else held equal?"
**Script:** "We don't just *use* dropout; we measure its effect across four
rates: 0, 0.2, 0.5, 0.7."

### Slide 5 — Dataset: MNIST
**Content:** Sample grid (one digit per class) + split numbers (54k/6k/10k).
**Script:** "MNIST — 70,000 digits. We normalise to [0,1], add a channel, and
hold out a stratified 10% for validation. Standard, fast, reproducible."

### Slide 6 — Model architecture
**Content:** The layer stack diagram (Conv→Pool→Dropout ×2 → Dense → Dropout →
Softmax).
**Script:** "A compact CNN with dropout after each block. Crucially this exact
architecture is reused for every experiment."

### Slide 7 — Controlled experimental design ⭐
**Content:** Table: everything fixed (optimizer, lr, batch, epochs, seed, data) |
ONLY dropout varies.
**Script (the key line):** "We varied **only** the dropout rate while keeping
the architecture, optimizer, learning rate, batch size, epochs, dataset, and
random seed constant — so any difference is caused by dropout alone."

### Slide 8 — Experiment 1: Accuracy comparison
**Content:** `accuracy_comparison.png` (grouped bars).
**Script:** "At dropout 0 the training bar towers over validation/test — classic
overfitting. The bars converge as dropout rises, then all drop at 0.7."

### Slide 9 — Experiment 2: Overfitting / generalization gap ⭐
**Content:** `generalization_gap.png` + `curves_accuracy_grid.png`.
**Script:** "The generalization gap shrinks monotonically with dropout. This is
our cleanest evidence that dropout regularises."

### Slide 10 — Experiment 3: Convergence
**Content:** `curves_loss.png` + `convergence_speed.png`.
**Script:** "There's a cost: higher dropout converges slower and noisier,
because every step trains a different sub-network. Low dropout is fast — but
overfits."

### Slide 11 — Error analysis
**Content:** Best-model confusion matrix + misclassified-digit gallery.
**Script:** "The best model's errors are on genuinely ambiguous digits — 4 vs 9,
3 vs 5. It fails sensibly."

### Slide 12 — Experiment 4 (Bonus): Robustness to noise ⭐
**Content:** `noise_examples.png` + `robustness_noise.png`.
**Script:** "We added Gaussian noise to test images. The un-regularized model
collapses fastest; moderate dropout stays robust — dropout is like training-time
noise injection."

### Slide 13 — Results summary table
**Content:** The comparison table (train/val/test acc, gap, convergence).
**Script:** "Putting it together: dropout 0 overfits, 0.7 underfits, and the
sweet spot sits around 0.2–0.5 with the best balance of accuracy and gap."

### Slide 14 — Conclusions
**Content:** 4 bullets:
- Dropout monotonically ↓ overfitting (gap).
- Test accuracy vs dropout is an **inverted U** → sweet spot ≈ 0.2–0.5.
- Higher dropout ↓ convergence speed.
- Moderate dropout ↑ robustness.
**Script:** "The optimal dropout minimises the gap without starving the model of
capacity."

### Slide 15 — Takeaways, demo & future work
**Content:** "Live demo: Streamlit digit recogniser" + future work (CIFAR-10,
multi-seed error bars, vs BatchNorm/weight-decay) + "Questions?".
**Script:** "Quick live demo, then we'd extend this to harder datasets and
compare dropout against other regularizers. Thank you — questions?"

---

## Demo backup plan
If the live Streamlit demo fails, show a saved screenshot or the
`misclassified_*.png` gallery instead. Always have the rendered notebook open as
a fallback.

## Timing guide
- Slides 1–4 (motivation): ~2.5 min
- Slides 5–7 (setup): ~2.5 min
- Slides 8–12 (results): ~4.5 min
- Slides 13–15 (wrap-up + demo): ~2.5 min

## Presenter tips
- Lead every results slide with the **one** thing to notice, then explain why.
- Use the key methodology sentence (Slide 7) verbatim — graders look for it.
- Know your figures cold: be ready to point at the exact curve that shows the gap.
