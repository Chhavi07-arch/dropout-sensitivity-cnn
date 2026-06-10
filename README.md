# Dropout Rate Sensitivity Analysis in CNN-based Image Classification

> A controlled study of how the **dropout rate** of a fixed convolutional
> neural network affects **overfitting, convergence, accuracy, and robustness**
> on the MNIST handwritten-digit dataset.

**Course:** Neural Networks & Computer Vision · **Framework:** TensorFlow / Keras

---

## 🎯 Project goal

Deep networks overfit easily — they memorise training data and fail to
generalise. **Dropout** combats this by randomly switching off units during
training. This project answers, with a scientifically valid experiment:

> *How does the dropout rate change a CNN's overfitting, convergence speed,
> generalization, and robustness — when everything else is held constant?*

We train the **same CNN** four times, varying **only** the dropout rate
`x ∈ {0.0, 0.2, 0.5, 0.7}`, and compare the results.

> **Methodological guarantee:** the architecture, optimizer, learning rate,
> batch size, epochs, dataset, and random seed are identical across runs, so
> every observed difference is attributable to dropout alone.

---

## 🧱 Project structure

```
NN&CV-Project/
│
├── data/                       # MNIST is auto-downloaded by Keras (cached here)
├── notebooks/
│   └── dropout_sensitivity_analysis.ipynb   # ⭐ main, presentation-ready notebook
│
├── src/                        # modular, reusable source package
│   ├── config.py               # all hyper-parameters (single source of truth)
│   ├── data.py                 # load + preprocess + split MNIST
│   ├── model.py                # the CNN architecture (build_cnn)
│   ├── train.py                # training loop + callbacks + experiment sweep
│   ├── evaluate.py             # metrics, generalization gap, comparison table
│   ├── visualize.py            # all presentation-ready plots
│   ├── robustness.py           # bonus: noisy-input robustness experiment
│   └── utils.py                # reproducibility + JSON I/O helpers
│
├── outputs/
│   ├── graphs/                 # accuracy/loss curves, gap, convergence, robustness
│   ├── confusion_matrix/       # confusion-matrix heatmaps
│   ├── saved_models/           # best checkpoint per dropout rate (.keras)
│   ├── metrics/                # comparison_table.csv, results_summary.json, ...
│   └── logs/                   # TensorBoard logs
│
├── app/
│   └── streamlit_app.py        # interactive "draw a digit → predict" demo
│
├── report/
│   ├── report.md               # 5–6 page written report
│   └── viva_qa.md              # viva questions + model answers
├── slides/
│   └── talking_points.md       # 15-slide presentation outline + script
│
├── run_experiments.py          # one-command headless pipeline
├── build_notebook.py           # regenerates the notebook from source
├── requirements.txt
└── README.md
```

---

## 🚀 Quick start

### 1. Install dependencies
```bash
# (recommended) create an isolated environment
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Run the experiments — choose one

**A. The notebook (recommended for submission & viva):**
```bash
jupyter notebook notebooks/dropout_sensitivity_analysis.ipynb
```
Run all cells top-to-bottom. Every figure renders inline *and* is saved to
`outputs/`.

**B. Headless, one command (great for reproducibility checks):**
```bash
python run_experiments.py                 # full run (20 epochs, 4 dropout rates)
python run_experiments.py --epochs 3      # fast smoke test
python run_experiments.py --rates 0 0.5   # a subset of rates
```

### 3. Optional extras
```bash
streamlit run app/streamlit_app.py        # interactive demo (after training)
tensorboard --logdir outputs/logs         # live training curves
```

> **Google Colab:** upload the project folder (or `git clone` it), then open the
> notebook. The setup cell auto-detects the project root, so imports just work.
> A GPU runtime makes training noticeably faster.

### 🛠 Troubleshooting

**macOS: `SSL: CERTIFICATE_VERIFY_FAILED` when downloading MNIST.**
The python.org Python build doesn't use the system certificate store. Fix it
once with either:
```bash
# Option A — run the installer's certificate script (replace 3.11 with your version)
/Applications/Python\ 3.11/Install\ Certificates.command

# Option B — point Python at certifi's bundle for the current shell
export SSL_CERT_FILE="$(python -c 'import certifi; print(certifi.where())')"
```

**`TBNotInstalledError` / no TensorBoard.** Harmless — the pipeline detects a
missing `tensorboard` package and skips logging. Install it with
`pip install tensorboard` to enable TensorBoard.

---

## 🔬 Experiments

| # | Experiment | What it measures |
|---|------------|------------------|
| 1 | **Accuracy comparison** | train / val / test accuracy per dropout rate |
| 2 | **Overfitting analysis** | generalization gap = train − val accuracy |
| 3 | **Convergence analysis** | epochs-to-converge + training stability |
| 4 | **Robustness (bonus)** | test accuracy vs increasing Gaussian input noise |

Plus per-model **confusion matrices**, **classification reports**, and a
**misclassified-digit gallery**.

---

## 🧠 Model architecture

```
Input(28×28×1)
  → Conv2D(32, 3×3, ReLU) → MaxPool2D → Dropout(x)
  → Conv2D(64, 3×3, ReLU) → MaxPool2D → Dropout(x)
  → Flatten → Dense(128, ReLU) → Dropout(x)
  → Dense(10, Softmax)
```
Optimizer **Adam** (lr = 1e-3) · loss **sparse categorical cross-entropy** ·
batch size **64** · up to **20 epochs** with **EarlyStopping**.

---

## 📊 Expected findings

| Dropout | Typical behaviour |
|---------|-------------------|
| **0.0** | Severe overfitting — largest train/val gap |
| **0.2** | Strong generalization, fast convergence |
| **0.5** | Best balance (often best test accuracy) |
| **0.7** | Underfitting — both train & val accuracy drop |

**Takeaway:** the dropout→accuracy curve is an **inverted U**; the sweet spot
for this CNN on MNIST sits around **0.2–0.5**. Dropout monotonically reduces the
generalization gap but, past the sweet spot, starves the model of capacity.

> Exact numbers depend on seed/hardware, but the qualitative story is stable.

---

## ✅ Reproducibility

* Every random source (Python, NumPy, TensorFlow, `PYTHONHASHSEED`) is seeded
  from `CONFIG.seed` (default `42`).
* The model is **re-seeded before each run** so weight initialisation is
  identical across dropout rates.
* The validation split is **stratified** and seed-fixed.
* All hyper-parameters live in one place: `src/config.py`.

---

## 📦 Deliverables checklist

- [x] Clean, modular, commented notebook with markdown analysis
- [x] Reusable `src/` package (no copy-pasted experiment code)
- [x] All four experiments + bonus robustness test
- [x] Presentation-ready plots, auto-saved to `outputs/`
- [x] Final comparison table + confusion matrices
- [x] Written report (`report/report.md`) and viva Q&A (`report/viva_qa.md`)
- [x] Presentation outline (`slides/talking_points.md`)
- [x] EarlyStopping, ModelCheckpoint, TensorBoard, Streamlit demo
- [x] `requirements.txt`, `.gitignore`, README

---

## 👥 Team division (suggested)

| Member | Responsibility |
|--------|----------------|
| 1 | Data preprocessing & normalization (`src/data.py`) |
| 2 | CNN model implementation (`src/model.py`) |
| 3 | Experiment automation (`src/train.py`, `run_experiments.py`) |
| 4 | Visualizations & confusion matrices (`src/visualize.py`) |
| 5 | Report & documentation (`report/`) |
| 6 | Presentation, viva prep & Streamlit demo (`slides/`, `app/`) |

---

## 📄 License

Created for educational coursework. Free to reuse and adapt for learning.
