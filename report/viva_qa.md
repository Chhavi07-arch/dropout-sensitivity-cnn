# Viva Questions & Model Answers

A study sheet covering the concepts behind this project. Every team member should
be comfortable explaining these in their own words.

---

## A. Core concepts

**Q1. What is overfitting? How do you detect it?**
Overfitting is when a model learns the training data *too* well — including its
noise — and fails to generalise to unseen data. You detect it when **training
accuracy is high but validation/test accuracy is much lower**, i.e. a large
**generalization gap**, or when validation loss starts rising while training
loss keeps falling.

**Q2. What is underfitting?**
The opposite: the model is too simple or too constrained to capture the
underlying pattern, so **both** training and validation accuracy are low. High
bias.

**Q3. What is the bias–variance trade-off?**
*Bias* is error from overly simplistic assumptions (underfitting); *variance* is
error from sensitivity to training-data noise (overfitting). Increasing model
capacity lowers bias but raises variance. Regularization (like dropout) reduces
variance at the cost of a little bias. The goal is the sweet spot that minimises
total error.

**Q4. What is regularization? Name some techniques.**
Any technique that constrains a model to improve generalization. Examples:
**dropout**, **L1/L2 weight decay**, **early stopping**, **data augmentation**,
**batch normalization** (has a regularizing side-effect), and reducing model
size.

---

## B. Dropout

**Q5. What is dropout and how does it work?**
During *training*, dropout randomly sets a fraction `p` of a layer's activations
to zero on each forward pass (and scales the rest so the expected sum is
preserved — "inverted dropout"). At *test time* dropout is **disabled** and the
full network is used. This prevents neurons from co-adapting.

**Q6. Why does dropout reduce overfitting?**
Two intuitions: (1) it stops neurons from **co-adapting**, forcing each to learn
features useful on its own → redundant, robust representations; (2) it
approximates training an **ensemble** of exponentially many thinned
sub-networks and averaging them at test time, which reduces variance.

**Q7. Why is dropout turned off at test time?**
We want a deterministic prediction using the model's full capacity. Inverted
dropout already scaled activations during training so that the expected
activation matches, meaning no extra scaling is needed at inference.

**Q8. Why does very high dropout (e.g. 0.7) hurt?**
Too many units are removed, so the effective sub-network is too small to model
the data → **underfitting**. Both training and validation accuracy drop. It also
makes gradients very noisy, slowing convergence.

**Q9. Why does dropout slow down convergence?**
Each step trains a *different* random sub-network, so the gradient signal is
noisier. The loss decreases more slowly and the curves are bumpier. More epochs
are needed to reach the same accuracy.

**Q10. Where should dropout be placed in a CNN?**
Commonly after pooling layers and especially before/after fully-connected layers
(which have the most parameters and overfit most). Convolutional layers need
less dropout (they already share weights); often a smaller rate is used there.

**Q11. What is a good default dropout rate?**
~0.5 for dense layers is the classic default; 0.2–0.3 for conv layers. The best
value is found empirically — exactly what this project does.

**Q12. Dropout vs Batch Normalization — are they the same?**
No. BatchNorm normalises activations to stabilise/accelerate training and has a
*mild* regularizing side effect. Dropout's purpose is regularization via noise.
They can be combined, though the interaction requires care (BN is usually placed
before activation; dropout after).

---

## C. CNNs & this architecture

**Q13. Why CNNs for images instead of plain dense networks?**
CNNs exploit spatial structure via **local receptive fields** and **weight
sharing**, giving translation tolerance and far fewer parameters than a fully
connected net on raw pixels.

**Q14. What does a convolution layer do?**
Slides learnable filters over the image computing dot products, producing feature
maps that detect patterns (edges → textures → shapes) at increasing depth.

**Q15. What does MaxPooling do?**
Downsamples feature maps by taking the max in each window. It reduces spatial
size (less computation), adds small translation invariance, and enlarges the
receptive field.

**Q16. Why ReLU?**
`max(0, x)` — cheap, non-saturating for positive inputs, mitigates vanishing
gradients, and induces sparsity. Trains faster than sigmoid/tanh.

**Q17. Why Softmax at the output?**
It converts logits into a probability distribution over the 10 classes (sums to
1), which pairs naturally with cross-entropy loss for classification.

**Q18. Why sparse categorical cross-entropy (not categorical)?**
Our labels are **integers** (0–9), not one-hot vectors. `sparse_categorical_
crossentropy` accepts integer labels directly — same math, less memory, no
manual one-hot encoding.

---

## D. Training & optimisation

**Q19. What is the Adam optimizer?**
An adaptive-learning-rate optimizer combining **momentum** (moving average of
gradients) and **RMSProp** (moving average of squared gradients). It adapts the
step size per parameter, converges fast, and works well with little tuning.

**Q20. What is a learning rate? What if it's too high/low?**
The step size for gradient updates. Too high → divergence/oscillation; too low →
very slow convergence and getting stuck. We use Adam's default 1e-3.

**Q21. What is batch size and how does it affect training?**
Number of samples per gradient update. Larger batches → smoother gradients,
faster per-epoch on GPU, but can generalise slightly worse; smaller batches →
noisier (a mild regularizer) but slower. We fix it at 64.

**Q22. What is an epoch?**
One full pass over the training data. We allow up to 20, with EarlyStopping to
halt once validation stops improving.

**Q23. What is EarlyStopping and why use it?**
A callback that stops training when the monitored metric (val_loss) stops
improving for `patience` epochs, and restores the best weights. It prevents
overfitting from over-training and saves compute.

---

## E. Evaluation & methodology

**Q24. Why a separate validation set as well as a test set?**
Validation is used *during* development (early stopping, model selection); the
test set is touched **once** at the end for an unbiased estimate of
generalization. Using the test set for decisions would leak information.

**Q25. What is the generalization gap and why is it the key metric here?**
`train accuracy − validation accuracy`. It directly quantifies overfitting,
which is precisely the phenomenon dropout targets — so it's the cleanest way to
show dropout working.

**Q26. Why stratified splitting?**
To preserve class proportions in train/validation, so accuracy isn't skewed by
class imbalance in a split.

**Q27. How did you make the experiment a *controlled* experiment?**
We varied **only** the dropout rate and fixed everything else — architecture,
optimizer, learning rate, batch size, epochs, data split, and random seed (re-
applied before each model so weight init is identical). Thus differences are
attributable to dropout alone.

**Q28. How did you ensure reproducibility?**
Seeded Python `random`, NumPy, TensorFlow, and `PYTHONHASHSEED` from one config
value; fixed the data split with that seed; re-seeded before each model build.

**Q29. What does the confusion matrix tell you?**
A 10×10 grid of true vs predicted labels. The diagonal is correct predictions;
off-diagonal cells reveal *which* digits get confused (e.g. 4↔9), guiding error
analysis.

**Q30. What is the robustness experiment and why include it?**
We add Gaussian noise of increasing strength to test images and measure accuracy
decay. It tests *real* generalization beyond clean data and shows that moderate
dropout yields features robust to perturbation — a practical benefit of
regularization.

---

## F. Likely "gotcha" questions

**Q31. Your dropout-0.7 model had val ≥ train accuracy. Is that a bug?**
No. Training accuracy is measured *with dropout active* (a crippled sub-network),
while validation uses the *full* network. With heavy dropout the training-time
accuracy is depressed, so val can exceed train. It's expected, not a bug.

**Q32. MNIST accuracies are all ~99%. Does dropout even matter here?**
The *absolute* accuracy differences are small because MNIST is easy, but the
**generalization gap, training stability, and noise robustness** differ clearly
— and those are what the study is about. On harder datasets the accuracy gaps
would widen too.

**Q33. Would your conclusions change on a different dataset?**
The *qualitative* story (overfit → sweet spot → underfit) generalises, but the
*optimal rate* is dataset- and architecture-specific and must be tuned.

**Q34. Could you have used k-fold cross-validation?**
Yes, it would give more robust estimates with error bars, at higher compute
cost. For a controlled teaching study with a fixed seed, a single stratified
hold-out is sufficient and clearer; multi-seed averaging is listed as future
work.

**Q35. Is dropout the best regularizer?**
No single best — it depends. Dropout is cheap and effective, but data
augmentation, weight decay, and batch norm are complementary and often combined.
