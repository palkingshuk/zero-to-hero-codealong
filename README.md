# Neural Networks: Zero to Hero (code-along)

My code-along notebooks for Andrej Karpathy's
[Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) series,
where neural networks are built from scratch in Python.

The code stays close to the lectures. I've added docstrings, comments and short
notes on the things I had to stop and think about, so the notebooks can also be
read without the videos.

## Progress

| # | Lecture | Notebook |
|---|---|---|
| 1 | micrograd: backpropagation from scratch | [micrograd_codealong.ipynb](micrograd_codealong.ipynb) |
| 2 | makemore part 1: bigrams | not started |
| 3 | makemore part 2: MLP | not started |
| 4 | makemore part 3: activations & BatchNorm | not started |
| 5 | makemore part 4: backprop ninja | not started |
| 6 | makemore part 5: WaveNet | not started |
| 7 | GPT from scratch | not started |
| 8 | GPT tokenizer | not started |
| 9 | Reproducing GPT-2 | not started |

## 1. micrograd

[Notebook](micrograd_codealong.ipynb) · [Lecture video](https://www.youtube.com/watch?v=VMj-3S1tku0) · [Karpathy's original micrograd](https://github.com/karpathy/micrograd)

A tiny engine that computes gradients automatically, and a small neural network
trained with it. No PyTorch is used.

It is built around one class, `Value`: a number that remembers how it was
computed. Calling `backward()` on a result then works out how much each input
affected it:

```python
a, b, c = Value(3.0), Value(4.0), Value(10.0)
L = a*b + c     # 22.0
L.backward()
a.grad          # 4.0: nudging a changes L about 4 times as much
```

This is the graph that `a*b + c` builds:

![Graph of a*b + c: 3 and 4 are multiplied to give 12, then 10 is added to give 22](value_graph.png)

**What the notebook covers**

1. Why training needs derivatives
2. The `Value` class: operators, closures and the chain rule
3. Drawing the graph of a calculation with Graphviz
4. `Neuron` → `Layer` → `MLP`
5. One step of gradient descent by hand
6. A full training loop that records its history and keeps the best parameters

**Result:** a 41-parameter network, `MLP(3, [4, 4, 1])`, trained on the lecture's
four examples for 1000 epochs. The loss fell from 4.86 to 0.006:

| Target | Prediction |
|---|---|
| 1.0 | 0.967 |
| -1.0 | -0.952 |
| -1.0 | -0.965 |
| 1.0 | 0.957 |

The starting weights are random, so your numbers will differ a little.

## Running it yourself

I use Python 3.14 on Windows.

**1. Get the code**

```
git clone https://github.com/palkingshuk/zero-to-hero-codealong.git
cd zero-to-hero-codealong
```

**2. Create a virtual environment and install the packages**

Windows (PowerShell):

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Mac/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` includes PyTorch, which is a large download. For the micrograd
notebook alone, `pip install ipykernel matplotlib graphviz` is enough.

**3. Install Graphviz**

The graph drawings need the Graphviz program as well as the Python package:

- Windows: `winget install Graphviz.Graphviz`
- Mac: `brew install graphviz`
- Debian/Ubuntu: `sudo apt install graphviz`

If `draw_graph(...)` still says it can't find Graphviz, make sure its `bin` folder
is on your `PATH`, then restart your editor.

**4. Open the notebook**

Open `micrograd_codealong.ipynb` in VS Code with the Jupyter extension, choose the
`.venv` kernel and click **Run All**. Run the cells from top to bottom, because
some variable names are reused.

## Credit

The lectures and the original code are by [Andrej Karpathy](https://karpathy.ai/).
This repo is my own practice while following along.
