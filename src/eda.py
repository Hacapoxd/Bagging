"""Exploratory Data Analysis (EDA) of monthly labor income in Peru and Puno (ENAHO 2024 Modulo 05)."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "processed" / "enaho2024_empleo_clean.csv"
FIG_DIR = ROOT / "outputs" / "figures"

sns.set_theme(style="whitegrid", context="notebook")


def plot_income_distribution(df: pd.DataFrame) -> None:
    """Compare monthly labor income distribution and log-income between Peru and Puno."""
    puno = df[df["es_puno"] == 1]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Left: clipped monthly income KDE/hist
    sns.kdeplot(df["ingreso_mensual"].clip(upper=6000), label=f"Perú (Mediana: S/ {df['ingreso_mensual'].median():.0f})", color="#2b5c8f", fill=True, alpha=0.25, linewidth=2.2, ax=axes[0])
    sns.kdeplot(puno["ingreso_mensual"].clip(upper=6000), label=f"Puno (Mediana: S/ {puno['ingreso_mensual'].median():.0f})", color="#c0392b", fill=True, alpha=0.25, linewidth=2.2, ax=axes[0])
    axes[0].axvline(df["ingreso_mensual"].median(), color="#2b5c8f", linestyle="--", linewidth=1.4)
    axes[0].axvline(puno["ingreso_mensual"].median(), color="#c0392b", linestyle="--", linewidth=1.4)
    axes[0].set_xlabel("Ingreso laboral mensual (S/, recortado a 6,000 para visualización)")
    axes[0].set_ylabel("Densidad")
    axes[0].set_title("Asimetría del Ingreso Laboral: Perú vs. Puno", fontweight="bold")
    axes[0].legend()

    # Right: log1p income
    sns.kdeplot(df["log_ingreso"], label="Perú (log-ingreso)", color="#2b5c8f", fill=True, alpha=0.25, linewidth=2.2, ax=axes[1])
    sns.kdeplot(puno["log_ingreso"], label="Puno (log-ingreso)", color="#c0392b", fill=True, alpha=0.25, linewidth=2.2, ax=axes[1])
    axes[1].set_xlabel("log(1 + Ingreso mensual)")
    axes[1].set_ylabel("Densidad")
    axes[1].set_title("Transformación Logarítmica (Variable Objetivo)", fontweight="bold")
    axes[1].legend()

    plt.suptitle("Distribución del Ingreso Laboral Mensual — ENAHO 2024 Módulo 05 (INEI)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "01_distribucion_ingreso_peru_puno.png", dpi=160)
    plt.close(fig)


def plot_puno_gaps(df: pd.DataFrame) -> None:
    """Plot median monthly labor income in Puno by education, area, and formality."""
    puno = df[df["es_puno"] == 1].copy()
    groups = [
        ("Sin superior", puno.loc[puno["P301A"] < 8, "ingreso_mensual"].median(), "Educación"),
        ("Educ. superior", puno.loc[puno["P301A"] >= 8, "ingreso_mensual"].median(), "Educación"),
        ("Área rural", puno.loc[puno["es_rural"] == 1, "ingreso_mensual"].median(), "Área"),
        ("Área urbana", puno.loc[puno["es_rural"] == 0, "ingreso_mensual"].median(), "Área"),
        ("Sin contrato formal", puno.loc[~puno["P511A"].isin([1, 2, 3]), "ingreso_mensual"].median(), "Formalidad"),
        ("Con contrato formal", puno.loc[puno["P511A"].isin([1, 2, 3]), "ingreso_mensual"].median(), "Formalidad"),
    ]
    gdf = pd.DataFrame(groups, columns=["Segmento", "Mediana", "Dimension"])

    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    colors = ["#c0392b", "#2b5c8f", "#d9822b", "#2e86de", "#7f8c8d", "#16a085"]
    bars = ax.barh(gdf["Segmento"][::-1], gdf["Mediana"][::-1], color=colors[::-1], height=0.6)
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 35, bar.get_y() + bar.get_height() / 2, f"S/ {w:,.0f}", va="center", fontsize=10, fontweight="bold")
    ax.set_xlabel("Ingreso laboral mensual mediano en Puno (S/)")
    ax.set_title("Brechas de Ingreso Laboral en Puno según Educación, Área y Formalidad (ENAHO 2024)", fontsize=12, fontweight="bold")
    ax.set_xlim(0, gdf["Mediana"].max() * 1.22)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "02_ingreso_por_educacion_y_sector_puno.png", dpi=160)
    plt.close(fig)


def plot_correlations(df: pd.DataFrame) -> None:
    """Plot Pearson correlation of structural labor predictors with log_ingreso."""
    corr_df = pd.DataFrame(
        {
            "log_ingreso": df["log_ingreso"],
            "Nivel educativo": df["P301A"],
            "Educación superior": (df["P301A"] >= 8).astype(int),
            "Horas trabajadas/semana": df["P513T"],
            "Tamaño de empresa": df["P512A"],
            "Contrato formal": df["P511A"].isin([1, 2, 3]).astype(int),
            "Lleva cuentas formales": (df["P510B"] == 1).astype(int),
            "Sector público": df["P510"].isin([1, 2, 3]).astype(int),
            "Edad": df["P208A"],
            "Es mujer": (df["P207"] == 2).astype(int),
            "Reside en Puno": df["es_puno"],
            "Área rural": df["es_rural"],
            "Sector agricultura/ganadería": ((df["P506R4"] // 100).between(1, 3)).astype(int),
        }
    )
    corrs = corr_df.corr()["log_ingreso"].drop("log_ingreso").sort_values()

    fig, ax = plt.subplots(figsize=(9.0, 5.4))
    colors = ["#c0392b" if v < 0 else "#16a085" for v in corrs.values]
    ax.barh(corrs.index, corrs.values, color=colors)
    ax.axvline(0, color="#333333", linewidth=0.9)
    for i, v in enumerate(corrs.values):
        offset = 0.012 if v >= 0 else -0.012
        ha = "left" if v >= 0 else "right"
        ax.text(v + offset, i, f"{v:+.2f}", va="center", ha=ha, fontsize=9)
    ax.set_xlabel("Correlación de Pearson con log(1 + Ingreso mensual)")
    ax.set_title("Correlación de Variables Laborales con el Ingreso (Perú, ENAHO 2024)", fontsize=12, fontweight="bold")
    ax.set_xlim(-0.55, 0.55)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "03_correlacion_variables_laborales.png", dpi=160)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    puno = df[df["es_puno"] == 1]
    print(f"EDA cargado: {len(df):,} trabajadores Perú | {len(puno):,} en Puno")
    print(f"Puno urbano mediano: S/ {puno.loc[puno['es_rural'] == 0, 'ingreso_mensual'].median():.1f} | Puno rural: S/ {puno.loc[puno['es_rural'] == 1, 'ingreso_mensual'].median():.1f}")
    plot_income_distribution(df)
    plot_puno_gaps(df)
    plot_correlations(df)
    print(f"Figuras EDA guardadas en {FIG_DIR}")


if __name__ == "__main__":
    main()
