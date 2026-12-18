# Paper source

Run the following commands from this directory with IEEEtran and a standard TeX Live installation. The four plots are included. The PDF in deliverables is the compiled submission copy.

```bash
pdflatex -halt-on-error Relay.tex
pdflatex -halt-on-error Relay.tex
```

To redraw the figures, install matplotlib and run `python3 fig.py` here before compiling. The uncertainty endpoints in the plot are the rounded intervals from `results/paper-stats.txt`. The main repository README explains how to recompute them from individual observations.
