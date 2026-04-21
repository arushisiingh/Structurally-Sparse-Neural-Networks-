# Structurally Sparse Neural Networks ✂️🧠

A PyTorch framework for **learned structural pruning** of neural networks during training.
The core idea: instead of pruning weights *after* training (which disrupts the loss landscape),
we train dedicated **gate parameters** alongside the weights so the network learns to
structurally sever its own redundant computations via gradient descent.

---

## 🔬 What Makes This Different

Most pruning pipelines are two-stage: *train fully → prune → fine-tune*.
This framework is **one-stage**: the sparsity constraint is integrated directly
into the objective function, letting the optimizer simultaneously minimize
task loss and maximize compression.

Three gate types are supported, each with different theoretical grounding:

| Gate Type | Mechanism | Gradient | Reference |
|---|---|---|---|
| `sigmoid` | Temperature-scaled soft gate | Continuous | Original |
| `ste` | Hard binary gate (0 or 1 forward) | Straight-Through Estimator | Bengio et al., 2013 |
| `hard_concrete` | Stretched Concrete distribution | Expected L0 norm | Louizos et al., ICLR 2018 |

Pruning is **neuron-level** (MLP) and **channel-level** (CNN) — meaning entire neurons or filters
are removed, not individual weights. This makes the sparsity *hardware-executable* without sparse
kernel support.

---

## 📁 Project Structure

```
├── model/
│   ├── network.py           # SelfPruningNet, BaselineNet, ConvPruningNet, ConvBaselineNet
│   └── prunable_layer.py    # PrunableLinear, PrunableConv2d, SigmoidGate, STEGate, HardConcreteGate
├── utils/
│   ├── metrics.py           # AverageMeter, TopK accuracy, EpochLogger (JSON)
│   ├── sparsity.py          # Sparsity loss, metrics, layer-wise analysis, FLOPs estimation
│   ├── early_stopping.py    # Patience-based early stopping with checkpointing
│   └── lr_schedule.py       # Warmup + cosine annealing LR scheduler
├── experiments/
│   ├── plots.py             # 5 publication-quality visualizations
│   ├── results.csv          # Generated: summary result table
│   ├── training_log.json    # Generated: per-epoch training dynamics
│   └── (plots/*.png)        # Generated: gate_distribution, pareto, curves, heatmap, flops
└── train.py                 # Configurable training pipeline
```

---

## ⚡ Empirical Results (CIFAR-10, MLP, sigmoid gate, 25 epochs)

| Architecture | λ | Top-1 Acc | Top-5 Acc | Dead Neurons | FLOPs↓ |
|---|---|---|---|---|---|
| MLP Baseline (Dense) | — | ~71.5% | ~97.8% | — | 1.00× |
| SelfPruningNet | 0.001 | ~71.5% | ~97.9% | 0.0% | 1.00× |
| SelfPruningNet | 0.1 | ~70.8% | ~97.6% | 6.2% | 1.05× |
| SelfPruningNet | 1.0 | ~70.3% | ~97.4% | **49.5%** | **~1.62×** |

> **Key insight:** At λ=1.0, nearly half the network is structurally severed with only ~1.2% accuracy loss.
> The Hard Concrete gate (`--gate-type hard_concrete`) typically achieves higher sparsity with smaller accuracy drop due to its principled L0 regularization.

---

## 🛠️ Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install torch torchvision numpy pandas matplotlib seaborn tqdm
```

---

## 🚀 Running the Pipeline

### Basic run (MLP, sigmoid gate, original config)

```bash
python train.py --epochs 25 --batch-size 256 --lr 0.005 --lambdas 0.001 0.1 1.0
```

### Switch to Hard Concrete gate (Bayesian L0 pruning)

```bash
python train.py --epochs 25 --lambdas 0.001 0.1 1.0 --gate-type hard_concrete
```

### Switch to Straight-Through Estimator (binary gates)

```bash
python train.py --epochs 25 --lambdas 0.1 1.0 --gate-type ste
```

### Train the CNN backbone instead of MLP

```bash
python train.py --epochs 30 --arch conv --gate-type sigmoid --lambdas 0.01 0.1 1.0
```

### Disable augmentation / tune early stopping patience

```bash
python train.py --epochs 40 --patience 10 --no-augment --lambdas 0.1 1.0
```

### Full advanced run

```bash
python train.py \
  --epochs 30 \
  --arch conv \
  --gate-type hard_concrete \
  --lambdas 0.001 0.01 0.1 1.0 \
  --lr 0.003 \
  --patience 8
```

---

## 📊 Visualizations

After training, generate all plots with:

```bash
python experiments/plots.py --arch mlp --gate-type sigmoid
```

This produces 5 plots in `experiments/`:

| Plot | Description |
|---|---|
| `gate_distribution.png` | Histogram of gate activations per λ (shows saturation at 0) |
| `pareto_frontier.png` | Accuracy vs. sparsity scatter across all configs |
| `training_curves.png` | Train/val loss and accuracy per epoch for all runs |
| `layer_sparsity_heatmap.png` | Which layers prune most aggressively |
| `flops_reduction.png` | Estimated inference FLOPs saved per configuration |

---

## 🧮 Key Design Decisions

**Why neuron-level gating instead of weight-level?**
Weight-level sparsity requires sparse BLAS kernels to realize speedup.
Neuron-level gating produces dense submatrices — the pruned rows are simply removed,
giving real speedup on standard hardware.

**Why L1 penalty for sigmoid/STE and L0 for Hard Concrete?**
The Hard Concrete gate has a closed-form expected L0 norm (Louizos et al., 2018),
making it the theoretically-correct penalty. For sigmoid and STE, we use the L1
proxy on gate activations as the standard approximation.

**What does `temperature` control?**
For sigmoid/STE: higher temperature sharpens the sigmoid, accelerating convergence
to 0/1 saturation but potentially destabilizing early training. Default 5.0 is stable.

---

## 📎 References

- Louizos, C., Welling, M., & Kingma, D.P. (2018). *Learning Sparse Neural Networks through L0 Regularization.* ICLR 2018.
- Bengio, Y., Léonard, N., & Courville, A. (2013). *Estimating or Propagating Gradients Through Stochastic Neurons.* arXiv:1305.2982.
- Han, S., Mao, H., & Dally, W.J. (2016). *Deep Compression.* ICLR 2016.