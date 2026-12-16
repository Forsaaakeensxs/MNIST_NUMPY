# MNIST Neural Network — NumPy only

A handwritten digit classifier (0–9) built **from scratch with NumPy**: no PyTorch, no TensorFlow, no scikit-learn.
Forward pass, backpropagation and gradient descent are written by hand, and a Tkinter interface lets you
draw a digit and watch the network "think" before it gives its prediction.

**Accuracy of the pretrained weights on the 10,000 MNIST test images: 96.5 %**

## Features

- **Fully connected network written in NumPy**: `784 → 392 (ReLU) → 10 (Softmax)`, cross-entropy loss.
- **Drawing interface (Tkinter)**: a 28 × 28 black-and-white canvas (784 pixels, like MNIST).
- **Animated inference** in 5 steps:
  1. Flattening the 28 × 28 image into a `[1, 784]` vector.
  2. `Z1 = X · W1 + b1`: connections light up while the 307,328 multiplications are counted.
  3. ReLU switches off the neurons with `z ≤ 0`.
  4. `Z2 = A1 · W2 + b2`.
  5. Softmax: each of the 10 output neurons shows its probability.

  A console shows real products taken from your weights, e.g. `x[407]=1.00 · w1[407,137]=+0.0412`.
- **Train with your own digits**: draw a digit, label it (0–9), collect samples and fine-tune the network on them.
- **MNIST-style preprocessing** of your drawing: the digit is cropped, scaled into a 20 × 20 box and centered by
  center of mass inside the 28 × 28 grid, the same way MNIST digits were prepared.

## Network

| Layer  | Shape         | Activation | Initialization            |
|--------|---------------|------------|---------------------------|
| Input  | 784           | —          | —                         |
| Hidden | 392           | ReLU       | He: `N(0, √(2/784))`      |
| Output | 10            | Softmax    | Xavier: `N(0, √(1/392))`  |

```
Z1 = X @ W1 + b1        [N, 784] @ [784, 392] + [1, 392]
A1 = max(0, Z1)
Z2 = A1 @ W2 + b2       [N, 392] @ [392, 10]  + [1, 10]
P  = softmax(Z2)
loss = -mean(Σ y · log P)
```

Backpropagation:

```
dZ2 = (P - Y) / N
dW2 = A1ᵀ @ dZ2          db2 = Σ dZ2
dZ1 = (dZ2 @ W2ᵀ) * (Z1 > 0)
dW1 = Xᵀ @ dZ1           db1 = Σ dZ1
W  -= lr * dW
```

## Project structure

```
MNIST_NUMPY/
├── training.py              # Shows the epochs or lr that the NN used.
├── main.py                  # NN class (forward, backward) and entry point
├── interface_tkinter.py     # Drawing interface, animation and self-training tab
├── config/
│   ├── allconfig.json       # Layer sizes and file paths
│   └── istrained.json       # {"selftrained": false} → which weights are loaded
├── saved_weights_bias/
│   └── pretrained_weights_bias.npz   # w1, b1, w2, b2 trained on MNIST
├── data/MNIST/raw/          # MNIST dataset (idx files). NOT INCLUDED.
└── requirements.txt
```

## Installation

Requires Python 3.10+ (Tkinter comes with the official Python installers for Windows and macOS).

```bash
git clone https://github.com/Forsaaakeensxs/MNIST_NUMPY.git
cd MNIST_NUMPY
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate
pip install -r requirements.txt
```

On Linux you may need to install Tkinter separately, e.g. `sudo apt install python3-tk`.

## Usage

```bash
python main.py
```

### Predict tab

1. Draw a digit with the **left mouse button** (the **right button** erases).
2. Press **Send to network** (or `Enter`).
3. Watch the animation; the prediction and the probability of each digit appear on the right.

`Del` / `Esc` clears the canvas. You can change the brush size and the animation speed.

### Train with my digits tab

1. Draw a digit, choose which digit it is (buttons or keys `0`–`9`) and press **Add sample** (or `Enter`).
2. Repeat for as many digits as you want. **Save samples…** stores them in a `.npz` file (`X`, `y`).
3. Press **Train network**. The network is trained on your samples with
   `S.backward(X, y, lr=0.1, N=200)`.

> **Warning:** after training with your own digits, the self-trained weights are used instead of the pretrained
> ones (`config/istrained.json` → `"selftrained": true`).
> To go back to the pretrained weights, set `"selftrained"` to `false` in `config/istrained.json`.

Training only on a handful of your own digits can make the network "forget" part of MNIST.
Mixing your samples with a batch of MNIST images gives better results.

## Using the interface with your own network

`interface_tkinter.py` contains no network: you pass yours in.

```python
from interface_tkinter import launch, collect_samples

launch(net)                                   # Predict + Train tabs
launch(net, train_fn=lambda X, y: ...)        # called by the "Train network" button
X, y = collect_samples()                      # drawing window only → X [N, 784] float32 0..1, y [N] int
```

Your network object needs:

- `forward(X)` with `X` of shape `[1, 784]` returning probabilities `[1, 10]`;
- `w1 [784, H]`, `b1 [1, H]`, `w2 [H, 10]`, `b2 [1, 10]`;
- after `forward`: `first_layer` (Z1), `a1` (ReLU output) and `second_layer` (Z2).

## Configuration

`config/allconfig.json`:

| Key                | Meaning                                  |
|--------------------|------------------------------------------|
| `IN_NEURONS`       | Input size (784 = 28 × 28)               |
| `HIDDEN_NEURONS`   | Hidden layer size                        |
| `OUT_NEURONS`      | Number of classes (10)                   |
| `PATH_PREW_B`      | Pretrained weights file                  |
| `PATH_SELW_B`      | Self-trained weights file                |
| `PATH_ISTRAINED`   | File with the `selftrained` flag         |

## Dataset
NOT INCLUDED. Only needed for training.py. Download the four idx fileas and put them in data/MNIST/raw/
[MNIST](https://en.wikipedia.org/wiki/MNIST_database): 60,000 training and 10,000 test images of 28 × 28
handwritten digits, stored in the original idx format in `data/MNIST/raw/`.

## License

MIT
