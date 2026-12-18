# Learning to Retrieve from Long-Horizon Video E2E

Compile the IEEE conference paper in this directory with TeX Live and IEEEtran. The source includes the architecture diagram and both result plots.

```bash
pdflatex -halt-on-error Relay.tex
pdflatex -halt-on-error Relay.tex
```

Run `python3 fig.py` here to regenerate the pretraining figure with Matplotlib. The architecture diagram comes from `figures/reader.png`. For the main comparison, run `python3 tools/plot_hourvideo.py` at the repository root and copy `results/hourvideo-511.pdf` here. Run `python3 tools/paired_latency.py` at the root to reproduce Table VI.
