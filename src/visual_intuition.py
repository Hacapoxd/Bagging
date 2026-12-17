"""Generate intuitive visual plots for Bagging on real ENAHO 2024 Puno workers:
1. 3 unstable deep trees vs smooth Bagging average curve (horas_semana -> log_ingreso).
2. Real 100-worker Bootstrap OOB dot grid illustrating (1 - 1/n)^n -> e^-1 ~ 36.8%.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import BaggingRegressor
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "processed" / "enaho2024_empleo_features.csv"
FIG_DIR = ROOT / "outputs" / "figures"

sns.set_theme(style="whitegrid", context="notebook")


def plot_unstable_vs_average(puno: pd.DataFrame) -> None:
    """Plot 3 individual bootstrap trees vs the smooth B=200 Bagging curve on real Puno workers."""
    # Sample 300 Puno workers for clear scatter legibility
    sub = puno.sample(n=300, random_state=42).sort_values("horas_semana")
    X = sub[["horas_semana"]].values
    y = sub["log_ingreso"].values
    grid = np.linspace(5, 80, 300).reshape(-1, 1)

    rng = np.random.default_rng(7)
    n = len(X)
    tree_curves = []
    for seed in range(3):
        idx = rng.integers(0, n, size=n)
        t = DecisionTreeRegressor(max_depth=10, min_samples_leaf=2, random_state=seed).fit(X[idx], y[idx])
        tree_curves.append(t.predict(grid))

    bag = BaggingRegressor(
        estimator=DecisionTreeRegressor(max_depth=10, min_samples_leaf=2, random_state=42),
        n_estimators=200,
        bootstrap=True,
        random_state=42,
        n_jobs=-1,
    ).fit(X, y)
    bag_curve = bag.predict(grid)

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9), sharey=True)

    # Panel A: 3 unstable trees
    axes[0].scatter(X[:, 0], y, color="#94a3b8", alpha=0.45, s=22, label="Trabajadores reales de Puno")
    colors_t = ["#d97706", "#ea580c", "#b45309"]
    for i, curve in enumerate(tree_curves):
        axes[0].plot(grid[:, 0], curve, color=colors_t[i], linewidth=1.8, alpha=0.88, label=f"Árbol bootstrap #{i+1}")
    axes[0].set_xlabel("Horas trabajadas por semana (Puno, ENAHO 2024)")
    axes[0].set_ylabel("log(1 + Ingreso mensual)")
    axes[0].set_title("Árboles Profundos Inestables (3 Muestras Bootstrap)", fontweight="bold")
    axes[0].legend(loc="lower right", fontsize=8.5)

    # Panel B: Bagging average stabilizes
    axes[1].scatter(X[:, 0], y, color="#94a3b8", alpha=0.35, s=22)
    for curve in tree_curves:
        axes[1].plot(grid[:, 0], curve, color="#f59e0b", linewidth=1.1, alpha=0.38)
    axes[1].plot(grid[:, 0], bag_curve, color="#0f766e", linewidth=3.4, label="Promedio Bagging (B = 200 árboles)")
    axes[1].set_xlabel("Horas trabajadas por semana (Puno, ENAHO 2024)")
    axes[1].set_title(r"Promediar Estabiliza: $\hat{f}_{\mathrm{bag}}(x) = \frac{1}{B}\sum \hat{f}^{*b}(x)$", fontweight="bold")
    axes[1].legend(loc="lower right", fontsize=9.5)

    plt.suptitle("Intuición Visual de Bagging en Trabajadores Reales de Puno (ENAHO 2024)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "10_arboles_inestables_vs_bagging.png", dpi=160)
    plt.close(fig)


def plot_bootstrap_oob_grid() -> None:
    """Visualize a real bootstrap draw of 100 observations showing In-Bag (~63%) vs OOB (~37%)."""
    rng = np.random.default_rng(2026)
    n = 100
    draw = rng.integers(0, n, size=n)
    counts = np.bincount(draw, minlength=n)
    in_bag = counts > 0
    oob_pct = (1.0 - in_bag.mean()) * 100.0

    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    for i in range(n):
        row = 4 - (i // 20)
        col = i % 20
        color = "#0f766e" if in_bag[i] else "#ea580c"
        ax.scatter(col, row, s=310, color=color, edgecolors="#ffffff", linewidth=1.2)
        if counts[i] >= 2:
            ax.text(col, row, f"{counts[i]}x", color="#ffffff", ha="center", va="center", fontsize=7.5, fontweight="bold")

    ax.scatter([], [], s=180, color="#0f766e", label=f"En bolsa / In-Bag ({int(in_bag.sum())}% — algunos repetidos 2x, 3x)")
    ax.scatter([], [], s=180, color="#ea580c", label=f"Fuera de bolsa / OOB ({oob_pct:.0f}% — usados para validar sin costo)")
    ax.set_xlim(-0.8, 19.8)
    ax.set_ylim(-1.1, 4.9)
    ax.axis("off")
    ax.set_title(r"Muestreo Bootstrap Real ($n = 100$): $(1 - 1/n)^n \to e^{-1} \approx 36.8\%$ Fuera de Bolsa (OOB)", fontsize=12.5, fontweight="bold")
    ax.legend(loc="lower center", ncol=2, frameon=True, fontsize=10)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "11_ilustracion_bootstrap_oob.png", dpi=160)
    plt.close(fig)
    print(f"Grid OOB generado: {int(in_bag.sum())} In-Bag | {int((~in_bag).sum())} OOB ({oob_pct:.1f}%)")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    puno = df[df["es_puno"] == 1].copy()
    plot_unstable_vs_average(puno)
    plot_bootstrap_oob_grid()
    print("Gráficos intuitivos guardados en:", FIG_DIR)


if __name__ == "__main__":
    main()
