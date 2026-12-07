# MLP Classifier Experiment

A scikit-learn experiment on the Wisconsin breast cancer dataset. It compares hidden-layer sizes, activation functions, and solvers using five-fold cross-validation and mean balanced accuracy.

![Balanced accuracy by hidden-layer configuration](wyniki_neurony.png)
![Balanced accuracy by activation function](wyniki_aktywacja.png)
![Balanced accuracy by solver](wyniki_solver.png)

## Results

The script selects the best setting at each stage and uses it in the next. In one local run it selected a 60-neuron hidden layer, ReLU, and Adam, with a mean balanced accuracy of about 0.976. Several layer configurations were tied at the displayed precision.

The script fits its scaler before cross-validation and uses the same folds to compare settings and report the selected score. Treat the results as an exploratory comparison within this dataset.

## Tech stack

Python, pandas, scikit-learn, and Matplotlib.

## Run locally

From the repository root, with the included `data.csv`:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install pandas scikit-learn matplotlib
python main.py
```

The script prints the scores and regenerates the three PNG charts in the current directory.
