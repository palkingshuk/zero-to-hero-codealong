# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

Personal code-along notebooks for Andrej Karpathy's *Neural Networks: Zero to Hero* series. The README's Progress checklist tracks which lectures are done; each lecture gets its own notebook (currently only `micrograd_codealong.ipynb`). This is a learning repo: there's no package, build, lint, or test suite. Code lives in notebook cells and is run interactively.

Commit messages mark how far into the video the work got (for example `1:09:00 - done till here`). Keep the code close to how Karpathy writes it in the lecture so the notebook still lines up with the video.

## Environment

- Windows, with a local venv at `.venv` (the kernel is named `.venv (3.14.4)`, so Python 3.14).
- Setup: `py -m venv .venv`, then `.venv\Scripts\Activate.ps1`, then `pip install -r requirements.txt`.
- Drawing graphs with the `graphviz` Python package also needs the Graphviz system binary (`winget install Graphviz.Graphviz`). Without it, `draw_graph(...)` fails.
- `requirements.txt` is encoded as **UTF-16 LE with a BOM**, so plain `cat`/grep output looks garbled. pip still reads it. If you edit it, either keep that encoding or rewrite the whole file as UTF-8, and don't mix the two.
- numpy isn't pinned; it comes in as a matplotlib dependency.

## Running notebook code outside Jupyter

To check a notebook's code headlessly, run nbconvert with the venv's Python:
`.venv/Scripts/python.exe -m jupyter nbconvert --to notebook --execute micrograd_codealong.ipynb --output <scratch path>`
Write the output somewhere outside the repo so the user's notebook outputs don't get overwritten. You may need to `pip install nbconvert` first. To read cell sources quickly, load the `.ipynb` with `json` rather than opening the raw file.

## micrograd notebook architecture

The cells depend on each other and are meant to run top to bottom:
- **`Value` class**: a scalar autograd node. It holds `data`, `grad`, `_prev` (a set of child nodes), `_op`, `label`, and a `_backward` closure. Each operator (`__add__`, `__mul__`, ...) builds the output node and sets that node's `_backward` to push `out.grad` down into its children's `.grad`. The notebook currently assigns with `=`; the lecture later switches this to `+=` so a node used more than once gets all its gradients added together.
- **`trace` / `draw_graph`** (graphviz `Digraph`, left-to-right layout): walk `_prev` to find every node and edge, then draw one record per `Value` (label | data | grad) plus a small node for each op. `value_graph.png` is an exported image of this graph.
- An example expression `L = (a*b + c) * f` is built and backpropagated by hand: set `L.grad = 1.0`, then call each node's `_backward()` in reverse order. Later in the lecture this turns into a topological-sort `backward()`.
- Variable names are reused between cells (for example `f` is first a function and later a `Value`), so cells run out of order can give wrong results.
