# MLP for MNIST Digit Classification

A fully connected neural network (multilayer perceptron) that classifies handwritten digits, built in PyTorch
with a leak-free validation protocol, controlled experiments, baselines and multi-seed evaluation.

**Result:** 98.57% ± 0.11% test accuracy (mean ± standard deviation over 3 seeds), against 92.58% for logistic
regression and 98.04% for a single-hidden-layer network trained the same way.

All numbers below come from one complete run of [`mlp_mnist.ipynb`](mlp_mnist.ipynb) on a Colab T4 GPU. The
notebook is stored with its outputs. The full summary printed at the end of that run (every training run,
per-class metrics, confusion matrix, size and latency) is in [`results/results_summary.txt`](results/results_summary.txt);
the script [`mlp_mnist.py`](mlp_mnist.py) prints the same summary.

---

## The problem

MNIST contains 70,000 grayscale images of handwritten digits, each 28 × 28 pixels. The task is to predict which
digit (0–9) an image shows. The question studied here is how far a plain multilayer perceptron can go, and which
design choices actually matter, when every decision is made on validation data and the test set is used only once.

![Sample digits](figures/01_sample_digits.png)

## The model

Each image is flattened into a vector of 784 pixel values. Every hidden layer is one block:

```
Linear → BatchNorm → ReLU → Dropout
```

- **Linear** learns weighted combinations of its inputs.
- **BatchNorm** keeps activations at a stable scale, which speeds up training.
- **ReLU** makes the network non-linear; without it, stacked layers collapse into a single linear map.
- **Dropout** randomly switches off neurons during training to reduce overfitting.

The last layer outputs 10 scores (logits). Training minimises the cross-entropy loss, which applies the softmax
internally. With no hidden layers the model is a single `Linear(784, 10)` layer, i.e. **multinomial logistic
regression**, which serves as a baseline.

**Selected architecture:** 784 → 512 → 512 → 256 → 128 → 10 (832,906 parameters, 3.19 MB).

## Method

| Step | What is done |
|---|---|
| Data split | 60,000 training images → 54,000 train / 6,000 validation (fixed seed); 10,000 test images kept aside |
| Preprocessing | Normalised with the mean (0.1307) and standard deviation (0.3081) of the **54,000 training images only** |
| Training | AdamW, learning rate 10⁻³, weight decay 10⁻⁴, batch size 128, dropout 0.2 |
| Learning rate | Halved when validation loss stops improving for 3 epochs |
| Early stopping | Stops after 8 epochs without validation-loss improvement; the best weights are restored |
| Checks | Output shape, raw logits, gradients reach every parameter, identical weights for identical seeds |
| Selection | Architecture and hyperparameters chosen by **validation accuracy** |
| Evaluation | Final model and baselines trained with 3 seeds (42, 43, 44); test set used once, at the end |

## Results

### 1. Architecture: depth helps, up to a point

Validation accuracy with seed 42, all other settings fixed:

| | Architecture | Parameters | Validation accuracy | Train − validation gap |
|---|---|---|---|---|
| A | 784 → 256 → 10 | 204,042 | 97.93% | 1.53% |
| B | 784 → 512 → 256 → 10 | 537,354 | 98.40% | 1.30% |
| C | 784 → 1024 → 512 → 256 → 10 | 1,466,122 | 98.75% | 1.21% |
| **D** | **784 → 512 → 512 → 256 → 128 → 10** | **832,906** | **98.77%** | **0.91%** |

Going from one to two hidden layers adds 0.47 percentage points. The deeper networks C and D reach almost the
same accuracy, but D does so with 43% fewer parameters than C and the smallest overfitting gap, so it was kept.

### 2. Hyperparameters: the defaults were already good

Starting from D, one setting was changed at a time (11 runs). None beat the reference (98.77%):

| Change | Val. acc. | Change | Val. acc. |
|---|---|---|---|
| learning rate 3·10⁻⁴ | 98.58% | weight decay 0 | 98.62% |
| learning rate 3·10⁻³ | 98.50% | weight decay 10⁻³ | 98.72% |
| batch size 64 | 98.58% | Adam | 98.58% |
| batch size 256 | 98.65% | SGD + momentum, lr 0.01 | 98.62% |
| dropout 0.1 | 98.55% | SGD + momentum, lr 0.1 | 98.58% |
| dropout 0.3 | 98.58% | | |

All eleven variants fall within 0.22 percentage points of each other (98.50–98.72%). With a single seed and 6,000 validation
images, differences of this size are within noise, so the conclusion is that the model is **insensitive** to these
settings in the tested range, not that the reference is uniquely best.

### 3. Final model against baselines (test set, 3 seeds)

| Model | Parameters | Validation accuracy | **Test accuracy** | Mean training time |
|---|---|---|---|---|
| Logistic regression | 7,850 | 91.80% | 92.58% ± 0.23% | 12 s |
| Single-hidden-layer MLP | 204,042 | 98.01% | 98.04% ± 0.08% | 20 s |
| **Final MLP (D)** | **832,906** | **98.74%** | **98.57% ± 0.11%** | **51 s** |

Hidden layers reduce the test error from 7.4% (logistic regression) to 1.4%. The extra depth of the final model
removes about a quarter of the remaining errors of the single-hidden-layer network (1.96% → 1.43%).

![Architectures and baselines](figures/05_architectures_and_baselines.png)

### 4. Detailed evaluation (seed 43, chosen by validation accuracy)

| Metric (test set) | Value |
|---|---|
| Accuracy | 98.46% (154 errors out of 10,000) |
| Precision / recall / F1 (macro) | 98.46% / 98.45% / 98.45% |
| Size | 832,906 parameters, 3.19 MB |
| Latency (T4 GPU, median) | 0.57 ms for 1 image, 1.04 ms for a batch of 1,024 |

- **Easiest digits:** 0 (99.39% recall) and 1 (99.12%).
- **Hardest digit:** 9 (97.82% recall, 97.72% precision).
- **Most frequent confusion:** 4 predicted as 9 (13 cases), followed by 7 predicted as 2 (7) and 9 predicted as 4 (7).
  These are digits whose shapes differ by a small stroke.

![Confusion matrix and per-class performance](figures/04_confusion_matrix_per_class.png)

### 5. Training behaviour

![Training curves](figures/02_training_curves_3_seeds.png)

Training accuracy approaches 99.9% while validation accuracy levels off near 98.7%, so the network eventually
memorises the training set; early stopping keeps the weights from the epoch with the lowest validation loss. The
learning-rate halving is visible as a drop in training loss around epoch 20. Validation loss sits below training
loss in the first epochs because training loss is measured with dropout on.

![Misclassified examples](figures/07_misclassified_examples.png)

Many misclassified digits are ambiguous even to a human reader (an open 4 that resembles a 9, a 2 with a loop).

## Honest notes

- **Selection on validation, not test.** The seed examined in detail (43) had the highest validation accuracy but
  the lowest test accuracy of the three (98.46% against 98.57% and 98.68%). Picking by test accuracy would have
  reported a better number that was not obtained honestly.
- **Small optimism from selection.** Mean validation accuracy of the final model (98.74%) is 0.17 points above its
  test accuracy, as expected when a configuration is chosen because it scored well on the validation set.
- **Limits of an MLP.** Flattening the image discards the 2-D structure, so the model cannot exploit locality the
  way convolutional networks do; those routinely exceed 99% on MNIST. This project establishes a carefully
  measured MLP reference, not a state-of-the-art result.
- **One hyperparameter at a time.** The search varied one setting at a time and did not test combinations.
- **Hardware.** Results were produced on a T4 GPU; GPU and CPU runs can differ slightly.

## Run it yourself

**Colab (easiest):** open
[`mlp_mnist.ipynb` in Colab](https://colab.research.google.com/github/asif1424/mlp-mnist-classification/blob/main/mlp_mnist.ipynb),
choose *Runtime → Change runtime type → T4 GPU*, then *Runtime → Run all*. A full run takes about 17 minutes.

**Locally, as a script or a notebook:**

```bash
git clone https://github.com/asif1424/mlp-mnist-classification.git
cd mlp-mnist-classification
pip install -r requirements.txt

python mlp_mnist.py            # full run: prints every result, saves the figures to figures/
python mlp_mnist.py --quick    # 2 epochs per run: checks the pipeline in a few minutes
jupyter lab mlp_mnist.ipynb    # or step through the notebook
```

MNIST downloads automatically on the first run. The numbers from a `--quick` run (or `QUICK = True` in the
notebook) are not meaningful; it only checks that everything runs. On a CPU the full run takes considerably
longer than on a GPU.

## Repository contents

| Path | Content |
|---|---|
| [`mlp_mnist.ipynb`](mlp_mnist.ipynb) | The complete notebook, with the outputs of the run reported here |
| [`mlp_mnist.py`](mlp_mnist.py) | The same code as a script: runs every step, saves the figures and prints the full summary |
| [`results/results_summary.txt`](results/results_summary.txt) | Every training run, the selected configuration, test results, per-class metrics and confusion matrix |
| [`results/initial_training_log.txt`](results/initial_training_log.txt) | Epoch-by-epoch log of the first training run |
| [`figures/`](figures/) | All figures produced by the notebook |
| [`requirements.txt`](requirements.txt) | Python dependencies |

## References

- LeCun, Y., Bottou, L., Bengio, Y. & Haffner, P. (1998). Gradient-based learning applied to document
  recognition. *Proceedings of the IEEE* 86(11), 2278–2324.
- Ioffe, S. & Szegedy, C. (2015). Batch normalization: accelerating deep network training by reducing internal
  covariate shift. *ICML*.
- Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I. & Salakhutdinov, R. (2014). Dropout: a simple way to
  prevent neural networks from overfitting. *Journal of Machine Learning Research* 15, 1929–1958.
- Loshchilov, I. & Hutter, F. (2019). Decoupled weight decay regularization. *ICLR*.

## License

[MIT](LICENSE)
