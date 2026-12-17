"""Clean and filter occupied workers with positive monthly labor income from INEI ENAHO 2024 Modulo 05."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "raw" / "modulo05" / "966-Modulo05" / "Enaho01a-2024-500.csv"
OUT_PATH = ROOT / "data" / "processed" / "enaho2024_empleo_clean.csv"

INCOME_COLS = ["I524A1", "D529T", "I530A", "D536", "I538A1", "D540T", "I541A", "D543", "D544T"]
USE_COLS = [
    "CONGLOME",
    "VIVIENDA",
    "HOGAR",
    "CODPERSO",
    "UBIGEO",
    "DOMINIO",
    "ESTRATO",
    "OCU500",
    "P207",
    "P208A",
    "P301A",
    "P506R4",
    "P507",
    "P510",
    "P510B",
    "P511A",
    "P512A",
    "P513T",
] + INCOME_COLS


def clean_employment_data() -> pd.DataFrame:
    """Load, filter occupied workers, compute monthly labor income, and save clean CSV."""
    df = pd.read_csv(RAW_CSV, encoding="latin1", usecols=USE_COLS, low_memory=False)

    for col in INCOME_COLS + ["OCU500"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    df["ingreso_anual"] = df[INCOME_COLS].sum(axis=1)
    df["ingreso_mensual"] = df["ingreso_anual"] / 12.0

    # Keep occupied workers (OCU500 == 1) aged 14+ with realistic monthly labor income [100, 25000] soles
    df["P208A"] = pd.to_numeric(df["P208A"], errors="coerce")
    df = df[
        (df["OCU500"] == 1)
        & (df["P208A"] >= 14)
        & (df["ingreso_mensual"] >= 100.0)
        & (df["ingreso_mensual"] <= 25000.0)
    ].copy()

    df["ubigeo"] = df["UBIGEO"].astype(str).str.strip().str.zfill(6)
    df["departamento"] = df["ubigeo"].str[:2]
    df["es_puno"] = (df["departamento"] == "21").astype(int)

    num_cols = ["P208A", "P513T", "DOMINIO", "ESTRATO", "P207", "P301A", "P506R4", "P507", "P510", "P510B", "P511A", "P512A"]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["P513T"] = df["P513T"].clip(lower=1, upper=98).fillna(df["P513T"].median())
    df["P301A"] = df["P301A"].fillna(df["P301A"].mode().iloc[0]).astype(int)
    df["P512A"] = df["P512A"].fillna(1).astype(int)
    df["P510"] = df["P510"].fillna(0).astype(int)
    df["P510B"] = df["P510B"].fillna(2).astype(int)
    df["P511A"] = df["P511A"].fillna(7).astype(int)
    df["P506R4"] = df["P506R4"].fillna(0).astype(int)
    df["P207"] = df["P207"].astype(int)
    df["P208A"] = df["P208A"].astype(int)
    df["P507"] = df["P507"].astype(int)
    df["DOMINIO"] = df["DOMINIO"].astype(int)
    df["ESTRATO"] = df["ESTRATO"].astype(int)

    df["es_rural"] = (df["ESTRATO"] >= 6).astype(int)
    df["log_ingreso"] = np.log1p(df["ingreso_mensual"])

    keep_cols = [
        "ubigeo",
        "departamento",
        "es_puno",
        "es_rural",
        "DOMINIO",
        "ESTRATO",
        "P207",
        "P208A",
        "P301A",
        "P506R4",
        "P507",
        "P510",
        "P510B",
        "P511A",
        "P512A",
        "P513T",
        "ingreso_mensual",
        "log_ingreso",
    ]
    out = df[keep_cols].reset_index(drop=True)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_PATH, index=False)

    puno = out[out["es_puno"] == 1]
    print(f"Dataset laboral limpio guardado en: {OUT_PATH}")
    print(f"Trabajadores Perú: {len(out):,} | Trabajadores Puno: {len(puno):,} | Nulos: {int(out.isna().sum().sum())}")
    print(f"Ingreso mediano Perú: S/ {out['ingreso_mensual'].median():.1f} | Puno: S/ {puno['ingreso_mensual'].median():.1f}")
    return out


if __name__ == "__main__":
    clean_employment_data()
