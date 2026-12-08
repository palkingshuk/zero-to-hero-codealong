# Neural Networks: Zero to Hero (code-along)

My code-along notebooks for Andrej Karpathy's
[Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) series.

## Progress
- [x] 1. micrograd (backpropagation from scratch)
- [ ] 2. makemore part 1: bigrams
- [ ] 3. makemore part 2: MLP
- [ ] 4. makemore part 3: activations & BatchNorm
- [ ] 5. makemore part 4: backprop ninja
- [ ] 6. makemore part 5: WaveNet
- [ ] 7. GPT from scratch
- [ ] 8. GPT tokenizer
- [ ] 9. Reproducing GPT-2

## Setup
py -m venv .venv
..venv\Scripts\Activate.ps1      # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt

micrograd's graph drawing also needs the Graphviz program:
`winget install Graphviz.Graphviz` (Mac: `brew install graphviz`).
