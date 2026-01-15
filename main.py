import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler


def load_data(path="data.csv"):
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        raise SystemExit(
            "brak data.csv - pobierz z kaggle (breast cancer wisconsin dataset)"
        )

    df = df.drop(["id", "Unnamed: 32"], axis=1, errors="ignore")
    df["diagnosis"] = df["diagnosis"].map({"M": 0, "B": 1})
    return df


def scale_features(df):
    X = df.drop("diagnosis", axis=1).values
    y = df["diagnosis"].values

    scaler = MinMaxScaler()
    X = scaler.fit_transform(X)

    return X, y


def run_cv(model, X, y):
    scores = cross_val_score(
        model,
        X,
        y,
        cv=5,
        scoring="balanced_accuracy",
    )
    return scores.mean()


def bar_plot(data, title, ylabel, filename, ylim=(0.92, 0.99)):
    plt.figure(figsize=(9, 5))
    plt.bar(data.keys(), data.values())
    plt.title(title)
    plt.ylabel(ylabel)
    plt.ylim(*ylim)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()


# ===================== main =====================

print("loading data...")
df = load_data()
X, y = scale_features(df)

# ---- test 1: neurons ----
print("testing hidden layers")

neuron_configs = [
    (30,),
    (30, 30),
    (60,),
    (60, 60),
    (100,),
    (50, 30),
    (80,),
]

neurons_results = {}

for cfg in neuron_configs:
    acc = run_cv(
        MLPClassifier(hidden_layer_sizes=cfg, max_iter=1000, random_state=42),
        X,
        y,
    )
    neurons_results[cfg] = acc
    print(f"{cfg}: {acc:.4f}")

best_neurons = max(neurons_results, key=neurons_results.get)

bar_plot(
    {str(k): v for k, v in neurons_results.items()},
    "hidden layers vs accuracy",
    "balanced accuracy",
    "wyniki_neurony.png",
)

# ---- test 2: activation ----
print("\ntesting activations")

activations = ["identity", "logistic", "tanh", "relu"]
activation_results = {}

for act in activations:
    acc = run_cv(
        MLPClassifier(
            hidden_layer_sizes=best_neurons,
            activation=act,
            max_iter=1000,
            random_state=42,
        ),
        X,
        y,
    )
    activation_results[act] = acc
    print(f"{act}: {acc:.4f}")

best_activation = max(activation_results, key=activation_results.get)

bar_plot(
    activation_results,
    f"activation (layers={best_neurons})",
    "balanced accuracy",
    "wyniki_aktywacja.png",
)

# ---- test 3: solver ----
print("\ntesting solvers")

solvers = ["lbfgs", "sgd", "adam"]
solver_results = {}

for solver in solvers:
    acc = run_cv(
        MLPClassifier(
            hidden_layer_sizes=best_neurons,
            activation=best_activation,
            solver=solver,
            max_iter=1000,
            random_state=42,
        ),
        X,
        y,
    )
    solver_results[solver] = acc
    print(f"{solver}: {acc:.4f}")

best_solver = max(solver_results, key=solver_results.get)

bar_plot(
    solver_results,
    f"solver (layers={best_neurons}, act={best_activation})",
    "balanced accuracy",
    "wyniki_solver.png",
)

# ---- summary ----
print("\nfinal setup:")
print(f"layers:     {best_neurons}")
print(f"activation: {best_activation}")
print(f"solver:     {best_solver}")
print(f"accuracy:   {solver_results[best_solver]:.4f}")
