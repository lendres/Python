# Python Library
A collection of general Python utilities from Lance A. Endres.

# Installation
To install run
```pip
pip install lendres
python -m spacy download en_core_web_sm
```

# Multiple-axis spacing
Use `xAxisSpacing` to separate additional top x-axes by a fixed number of points.
Use `yAxisSpacing` to separate additional right y-axes by a fraction of the axes width.
Omit either setting to keep its automatic spacing.

```python
from lendres.plotting.PlotHelper import PlotHelper

PlotHelper.SetSettings(xAxisSpacing=40, yAxisSpacing=0.2)
figure, axes = PlotHelper.NewMultiYAxesFigure(3)
```
