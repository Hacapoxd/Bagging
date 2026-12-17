"""Empirical verification of Bagging theory: OOB ~36.8% rule, convergence in B, and variance reduction in Puno."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import BaggingRegressor
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import FEATURE_COLS, TARGET_COL

DATA_PATH = ROOT / "data" / "processed" / "enaho2024_empleo_features.csv"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"

sns.set_theme(style="whitegrid", context="notebook")


def make_strat_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified 80/20 split preserving Puno representation and income quartiles."""
    quartiles = pd.qcut(df[TARGET_COL], q=4, labels=False)
    strat_key = df["es_puno"].astype(str) + "_" + quartiles.astype(str)
    return train_test_split(df, test_size=0.20, random_state=42, stratify=strat_key)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    train_df, test_df = make_strat_split(df)

    X_train, y_train = train_df[FEATURE_COLS].values, train_df[TARGET_COL].values
    X_test, y_test = test_df[FEATURE_COLS].values, test_df[TARGET_COL].values
    puno_mask = (test_df["es_puno"] == 1).values
    X_puno, y_puno = X_test[puno_mask], y_test[puno_mask]

    # 1. Empirical check of the Bootstrap OOB constant (1 - 1/n)^n -> e^-1 ~ 36.79%
    rng = np.random.default_rng(42)
    n = len(X_train)
    oob_ratios = []
    for _ in range(100):
        idx = rng.integers(0, n, size=n)
        in_bag = len(np.unique(idx))
        oob_ratios.append(1.0 - in_bag / n)
    mean_oob_pct = float(np.mean(oob_ratios)) * 100.0
    theoretical_pct = float(np.exp(-1)) * 100.0
    print(f"Proporción OOB empírica (100 muestras bootstrap): {mean_oob_pct:.2f}% | Teórica (e^-1): {theoretical_pct:.2f}%")

    # 2. Convergence of OOB RMSE and Test RMSE as B grows
    b_values = [1, 5, 10, 25, 50, 100, 150, 200, 300]
    conv_rows = []
    for b in b_values:
        use_oob = b >= 15
        model = BaggingRegressor(
            estimator=DecisionTreeRegressor(min_samples_leaf=5, random_state=42),
            n_estimators=b,
            bootstrap=True,
            oob_score=use_oob,
            random_state=42,
            n_jobs=-1,
        ).fit(X_train, y_train)

        pred_test = model.predict(X_test)
        pred_puno = model.predict(X_puno)
        test_rmse = float(root_mean_squared_error(y_test, pred_test))
        puno_rmse = float(root_mean_squared_error(y_puno, pred_puno))
        test_r2 = float(r2_score(y_test, pred_test))

        if use_oob:
            oob_pred = model.oob_prediction_
            valid = ~np.isnan(oob_pred)
            oob_rmse = float(root_mean_squared_error(y_train[valid], oob_pred[valid]))
            oob_r2 = float(r2_score(y_train[valid], oob_pred[valid]))
        else:
            oob_rmse = np.nan
            oob_r2 = np.nan

        conv_rows.append(
            {
                "B_Arboles": b,
                "OOB_RMSE": round(oob_rmse, 4) if not np.isnan(oob_rmse) else np.nan,
                "Test_RMSE_Peru": round(test_rmse, 4),
                "Test_RMSE_Puno": round(puno_rmse, 4),
                "OOB_R2": round(oob_r2, 4) if not np.isnan(oob_r2) else np.nan,
                "Test_R2_Peru": round(test_r2, 4),
            }
        )

    conv_df = pd.DataFrame(conv_rows)
    conv_df.to_csv(OUT_DIR / "oob_convergence.csv", index=False)

    # Plot 04: OOB & Test RMSE convergence vs B
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.9))
    axes[0].plot(conv_df["B_Arboles"], conv_df["Test_RMSE_Peru"], marker="o", color="#2b5c8f", linewidth=2.2, label="RMSE Prueba (Perú)")
    axes[0].plot(conv_df["B_Arboles"], conv_df["OOB_RMSE"], marker="s", linestyle="--", color="#e67e22", linewidth=2.2, label="RMSE Fuera de Bolsa (OOB)")
    axes[0].set_xlabel("Número de árboles bootstrap (B)")
    axes[0].set_ylabel("RMSE en log-ingreso (menor es mejor)")
    axes[0].set_title("Convergencia del Error en Perú (OOB vs. Prueba)", fontweight="bold")
    axes[0].legend()

    axes[1].plot(conv_df["B_Arboles"], conv_df["Test_RMSE_Puno"], marker="o", color="#c0392b", linewidth=2.4, label="RMSE Prueba (Puno)")
    axes[1].axhline(conv_df.loc[conv_df["B_Arboles"] == 1, "Test_RMSE_Puno"].iloc[0], color="#7f8c8d", linestyle=":", label="1 solo Árbol (B=1)")
    axes[1].set_xlabel("Número de árboles bootstrap (B)")
    axes[1].set_ylabel("RMSE en log-ingreso (Puno)")
    axes[1].set_title("Reducción de Error en Puno al Crecer B (Sin Sobreajuste)", fontweight="bold")
    axes[1].legend()

    plt.suptitle("Propiedad Fundamental de Bagging: Estabilización del Error y Validación OOB (~36.8%)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "04_convergencia_oob_bagging.png", dpi=160)
    plt.close(fig)

    # 3. Empirical Stability Experiment: 15 perturbed subsamples predicting on Puno test workers
    n_runs = 15
    tree_preds = np.zeros((n_runs, len(X_puno)))
    bag_preds = np.zeros((n_runs, len(X_puno)))

    for r in range(n_runs):
        sub_idx = rng.choice(n, size=int(0.8 * n), replace=False)
        X_sub, y_sub = X_train[sub_idx], y_train[sub_idx]

        t_mod = DecisionTreeRegressor(min_samples_leaf=5, random_state=r).fit(X_sub, y_sub)
        b_mod = BaggingRegressor(
            estimator=DecisionTreeRegressor(min_samples_leaf=5, random_state=r),
            n_estimators=80,
            bootstrap=True,
            random_state=r,
            n_jobs=-1,
        ).fit(X_sub, y_sub)

        tree_preds[r] = t_mod.predict(X_puno)
        bag_preds[r] = b_mod.predict(X_puno)

    tree_std = np.std(tree_preds, axis=0)
    bag_std = np.std(bag_preds, axis=0)
    var_reduction_pct = (1.0 - np.mean(bag_std ** 2) / np.mean(tree_std ** 2)) * 100.0

    stab_df = pd.DataFrame(
        [
            {
                "Metodo": "Árbol de Decisión Único",
                "Desv_Estandar_Media_Puno": round(float(np.mean(tree_std)), 4),
                "Varianza_Media_Puno": round(float(np.mean(tree_std ** 2)), 5),
                "RMSE_Medio_15_Corridas": round(float(np.mean([root_mean_squared_error(y_puno, tree_preds[i]) for i in range(n_runs)])), 4),
            },
            {
                "Metodo": "Bagging (B=80 árboles)",
                "Desv_Estandar_Media_Puno": round(float(np.mean(bag_std)), 4),
                "Varianza_Media_Puno": round(float(np.mean(bag_std ** 2)), 5),
                "RMSE_Medio_15_Corridas": round(float(np.mean([root_mean_squared_error(y_puno, bag_preds[i]) for i in range(n_runs)])), 4),
            },
        ]
    )
    stab_df.to_csv(OUT_DIR / "stability_experiment.csv", index=False)

    # Plot 05: Prediction standard deviation distribution across Puno workers
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    sns.histplot(tree_std, color="#c0392b", alpha=0.55, bins=25, label=f"Árbol Único (media={np.mean(tree_std):.3f})", ax=axes[0])
    sns.histplot(bag_std, color="#16a085", alpha=0.65, bins=25, label=f"Bagging B=80 (media={np.mean(bag_std):.3f})", ax=axes[0])
    axes[0].set_xlabel("Desviación estándar de predicciones en 15 perturbaciones")
    axes[0].set_ylabel("Número de trabajadores de Puno")
    axes[0].set_title(f"Reducción Empírica de Varianza: -{var_reduction_pct:.1f}%", fontweight="bold")
    axes[0].legend()

    # Right: show 10 example Puno workers with prediction range (min-max) across 15 runs
    sample_idx = np.linspace(0, len(X_puno) - 1, 10, dtype=int)
    x_pos = np.arange(len(sample_idx))
    axes[1].errorbar(
        x_pos - 0.14,
        np.mean(tree_preds[:, sample_idx], axis=0),
        yerr=tree_std[sample_idx],
        fmt="o",
        color="#c0392b",
        capsize=4,
        label="Árbol Único (±1 DE)",
    )
    axes[1].errorbar(
        x_pos + 0.14,
        np.mean(bag_preds[:, sample_idx], axis=0),
        yerr=bag_std[sample_idx],
        fmt="s",
        color="#16a085",
        capsize=4,
        label="Bagging B=80 (±1 DE)",
    )
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels([f"T{i+1}" for i in range(len(sample_idx))])
    axes[1].set_xlabel("10 trabajadores de prueba en Puno")
    axes[1].set_ylabel("Predicción en log-ingreso")
    axes[1].set_title("Estabilidad de Predicción por Trabajador (15 submuestras)", fontweight="bold")
    axes[1].legend()

    plt.suptitle("Demostración Empírica en Puno: Cómo Bagging Estabiliza Modelos Inestables", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "05_estabilidad_varianza_puno.png", dpi=160)
    plt.close(fig)

    print("\n=== CONVERGENCIA OOB ===")
    print(conv_df.to_string(index=False))
    print("\n=== EXPERIMENTO DE ESTABILIDAD EN PUNO (15 SUBMUESTRAS) ===")
    print(stab_df.to_string(index=False))
    print(f"Reducción empírica de varianza en Puno: {var_reduction_pct:.1f}%")


if __name__ == "__main__":
    main()
