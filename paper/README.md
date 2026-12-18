# Learning to Retrieve from Long-Horizon Video E2E

Compile the IEEE conference paper in this directory with TeX Live and IEEEtran. All four figures are included as grayscale vector PDFs.

```bash
pdflatex -halt-on-error Relay.tex
pdflatex -halt-on-error Relay.tex
```

To regenerate the figures in a full repository clone, install Matplotlib and run `python3 fig.py` from this directory. The script draws the architecture and reads the pretraining, transfer and HourVideo tables in `../results/`. The repository README describes how to verify the underlying results.
