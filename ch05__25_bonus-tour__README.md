# Bonus Tour Notebook

`bonus_tour.ipynb` is a short, runnable walkthrough of the NumPy bonus modules in `ch05/20` to `ch05/24`: sampling strategies (temperature, top-k, top-p), speculative decoding, weight quantization, the toy bigram language model, and the multi-language sampling example. It needs only NumPy and Matplotlib.

The notebook ships with outputs (text and 3 plots). `build_notebook.py` regenerates it and re-executes every cell with plain Python `exec`, so notebook tooling is not required to build it:

```bash
python build_notebook.py            # rebuild with fresh outputs
python build_notebook.py --no-run   # write the notebook without outputs
```

To use it interactively, open `bonus_tour.ipynb` in Jupyter or VS Code from this folder (the first cell resolves the sibling bonus folders relative to the working directory).
