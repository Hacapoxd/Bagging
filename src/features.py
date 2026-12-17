"""Feature engineering for Peru and Puno labor income regression (ENAHO 2024 Modulo 05)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
IN_PATH = ROOT / "data" / "processed" / "enaho2024_empleo_clean.csv"
OUT_PATH = ROOT / "data" / "processed" / "enaho2024_empleo_features.csv"

TARGET_COL = "log_ingreso"

FEATURE_LABELS: dict[str, str] = {
    "edad": "Edad (años)",
    "edad_sq": "Edad al cuadrado (efecto experiencia)",
    "es_mujer": "Sexo femenino",
    "nivel_educativo": "Nivel educativo (escala ENAHO 1-11)",
    "educacion_superior": "Educación superior (técnica/univ.)",
    "horas_semana": "Horas trabajadas por semana",
    "jornada_completa": "Jornada completa (>= 40 h/sem)",
    "es_rural": "Área rural",
    "es_puno": "Reside en Puno",
    "dominio": "Dominio geográfico",
    "estrato": "Estrato geográfico",
    "categoria_ocupacional": "Categoría ocupacional (P507)",
    "es_independiente": "Trabajador independiente",
    "tamano_empresa": "Tamaño de empresa (1-5)",
    "es_sector_publico": "Sector público / Estado",
    "lleva_cuentas_formales": "Lleva contabilidad formal (P510B)",
    "tiene_contrato_formal": "Contrato laboral formal (P511A)",
    "sector_ciiu": "Gran sector económico (CIIU Rev.4)",
    "es_agricultura": "Sector agricultura/ganadería",
    "es_comercio": "Sector comercio",
    "es_construccion": "Sector construcción",
    "es_servicios_estado": "Sector educación/salud/Estado",
}

FEATURE_COLS: list[str] = list(FEATURE_LABELS.keys())


def map_ciiu_sector(code: pd.Series) -> pd.Series:
    """Group 4-digit CIIU Rev.4 codes into broad economic sectors (1-8)."""
    div = code // 100
    sector = pd.Series(8, index=code.index, dtype=int)  # 8: Otros servicios
    sector = sector.mask(div.between(1, 3), 1)   # 1: Agricultura, ganadería, pesca
    sector = sector.mask(div.between(5, 9), 2)   # 2: Minería
    sector = sector.mask(div.between(10, 33), 3) # 3: Manufactura
    sector = sector.mask(div.between(41, 43), 4) # 4: Construcción
    sector = sector.mask(div.between(45, 47), 5) # 5: Comercio
    sector = sector.mask(div.between(49, 56), 6) # 6: Transporte, hoteles, restaurantes
    sector = sector.mask(div.between(84, 88), 7) # 7: Administración pública, educación, salud
    return sector


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build interpretable labor market features for Bagging regression."""
    out = df.copy()
    out["edad"] = out["P208A"]
    out["edad_sq"] = out["P208A"] ** 2
    out["es_mujer"] = (out["P207"] == 2).astype(int)
    out["nivel_educativo"] = out["P301A"]
    out["educacion_superior"] = (out["P301A"] >= 8).astype(int)
    out["horas_semana"] = out["P513T"]
    out["jornada_completa"] = (out["P513T"] >= 40).astype(int)
    out["dominio"] = out["DOMINIO"]
    out["estrato"] = out["ESTRATO"]
    out["categoria_ocupacional"] = out["P507"]
    out["es_independiente"] = (out["P507"] == 2).astype(int)
    out["tamano_empresa"] = out["P512A"]
    out["es_sector_publico"] = out["P510"].isin([1, 2, 3]).astype(int)
    out["lleva_cuentas_formales"] = (out["P510B"] == 1).astype(int)
    out["tiene_contrato_formal"] = out["P511A"].isin([1, 2, 3]).astype(int)

    out["sector_ciiu"] = map_ciiu_sector(out["P506R4"])
    out["es_agricultura"] = (out["sector_ciiu"] == 1).astype(int)
    out["es_comercio"] = (out["sector_ciiu"] == 5).astype(int)
    out["es_construccion"] = (out["sector_ciiu"] == 4).astype(int)
    out["es_servicios_estado"] = (out["sector_ciiu"] == 7).astype(int)

    keep = ["ubigeo", "departamento", "ingreso_mensual", TARGET_COL] + FEATURE_COLS
    return out[keep]


def main() -> None:
    df = pd.read_csv(IN_PATH)
    feat_df = build_features(df)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    feat_df.to_csv(OUT_PATH, index=False)
    print(f"Features guardados en: {OUT_PATH}")
    print(f"Filas: {len(feat_df):,} | Predictores: {len(FEATURE_COLS)} | Nulos: {int(feat_df.isna().sum().sum())}")


if __name__ == "__main__":
    main()
