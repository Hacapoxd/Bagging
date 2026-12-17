"""Train and compare Bagging on unstable vs stable learners, Bagging variants (Pasting, Subspaces), and Random Forest."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import BaggingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import FEATURE_COLS, FEATURE_LABELS, TARGET_COL

DATA_PATH = ROOT / "data" / "processed" / "enaho2024_empleo_features.csv"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"

sns.set_theme(style="whitegrid", context="notebook")


def evaluate_reg(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> dict[str, float]:
    """Compute regression metrics on log scale plus interpretable MAE in Peruvian Soles."""
    y_true_soles = np.expm1(y_true_log)
    y_pred_soles = np.expm1(y_pred_log)
    return {
        "RMSE_log": round(float(root_mean_squared_error(y_true_log, y_pred_log)), 4),
        "MAE_log": round(float(mean_absolute_error(y_true_log, y_pred_log)), 4),
        "R2": round(float(r2_score(y_true_log, y_pred_log)), 4),
        "MAE_Soles": round(float(mean_absolute_error(y_true_soles, y_pred_soles)), 1),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    quartiles = pd.qcut(df[TARGET_COL], q=4, labels=False)
    strat_key = df["es_puno"].astype(str) + "_" + quartiles.astype(str)
    train_df, test_df = train_test_split(df, test_size=0.20, random_state=42, stratify=strat_key)

    X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL]
    X_test, y_test = test_df[FEATURE_COLS], test_df[TARGET_COL]
    puno_mask = test_df["es_puno"] == 1
    X_puno, y_puno = X_test[puno_mask], y_test[puno_mask]

    ridge_pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=1.0))])
    deep_tree = DecisionTreeRegressor(random_state=42)
    reg_tree = DecisionTreeRegressor(min_samples_leaf=5, random_state=42)

    models: dict[str, object] = {
        "Árbol Profundo (Inestable Base)": deep_tree,
        "Bagging Clásico (B=200, Árboles)": BaggingRegressor(
            estimator=DecisionTreeRegressor(min_samples_leaf=5, random_state=42),
            n_estimators=200,
            bootstrap=True,
            max_samples=1.0,
            max_features=1.0,
            oob_score=True,
            random_state=42,
            n_jobs=-1,
        ),
        "Regresión Ridge (Estable Base)": ridge_pipe,
        "Bagging + Ridge (Estable, B=100)": BaggingRegressor(
            estimator=Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=1.0))]),
            n_estimators=100,
            bootstrap=True,
            random_state=42,
            n_jobs=-1,
        ),
        "Pasting (Sin reemplazo, 70%)": BaggingRegressor(
            estimator=DecisionTreeRegressor(min_samples_leaf=5, random_state=42),
            n_estimators=200,
            bootstrap=False,
            max_samples=0.70,
            random_state=42,
            n_jobs=-1,
        ),
        "Random Subspaces (60% variables)": BaggingRegressor(
            estimator=DecisionTreeRegressor(min_samples_leaf=5, random_state=42),
            n_estimators=200,
            bootstrap=True,
            max_features=0.60,
            oob_score=True,
            random_state=42,
            n_jobs=-1,
        ),
        "Random Forest (Contraste, m=sqrt(p))": RandomForestRegressor(
            n_estimators=200,
            min_samples_leaf=5,
            max_features="sqrt",
            oob_score=True,
            random_state=42,
            n_jobs=-1,
        ),
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    nac_rows = []
    puno_rows = []
    fitted_models: dict[str, object] = {}

    for name, model in models.items():
        print(f"Entrenando: {name}...")
        cv_r2 = float(cross_val_score(model, X_train, y_train, cv=cv, scoring="r2", n_jobs=-1).mean())
        model.fit(X_train, y_train)
        fitted_models[name] = model

        pred_nac = model.predict(X_test)
        pred_puno = model.predict(X_puno)

        m_nac = evaluate_reg(y_test.values, pred_nac)
        m_nac["CV5_R2"] = round(cv_r2, 4)
        m_nac["OOB_R2"] = round(float(model.oob_score_), 4) if hasattr(model, "oob_score_") else np.nan
        m_nac["Modelo"] = name
        nac_rows.append(m_nac)

        m_puno = evaluate_reg(y_puno.values, pred_puno)
        m_puno["Modelo"] = name
        puno_rows.append(m_puno)

    df_nac = pd.DataFrame(nac_rows)[["Modelo", "CV5_R2", "OOB_R2", "R2", "RMSE_log", "MAE_log", "MAE_Soles"]]
    df_puno = pd.DataFrame(puno_rows)[["Modelo", "R2", "RMSE_log", "MAE_log", "MAE_Soles"]]
    df_nac.to_csv(OUT_DIR / "metrics_nacional.csv", index=False)
    df_puno.to_csv(OUT_DIR / "metrics_puno.csv", index=False)

    # Plot 06: Breiman (1996) theorem — Unstable Tree vs Stable Ridge
    b_rows = [
        ("Árbol Profundo\n(Inestable)", "Modelo Solo", df_nac.loc[df_nac["Modelo"] == "Árbol Profundo (Inestable Base)", "RMSE_log"].iloc[0], df_puno.loc[df_puno["Modelo"] == "Árbol Profundo (Inestable Base)", "RMSE_log"].iloc[0]),
        ("Árbol Profundo\n(Inestable)", "Con Bagging", df_nac.loc[df_nac["Modelo"] == "Bagging Clásico (B=200, Árboles)", "RMSE_log"].iloc[0], df_puno.loc[df_puno["Modelo"] == "Bagging Clásico (B=200, Árboles)", "RMSE_log"].iloc[0]),
        ("Regresión Ridge\n(Estable)", "Modelo Solo", df_nac.loc[df_nac["Modelo"] == "Regresión Ridge (Estable Base)", "RMSE_log"].iloc[0], df_puno.loc[df_puno["Modelo"] == "Regresión Ridge (Estable Base)", "RMSE_log"].iloc[0]),
        ("Regresión Ridge\n(Estable)", "Con Bagging", df_nac.loc[df_nac["Modelo"] == "Bagging + Ridge (Estable, B=100)", "RMSE_log"].iloc[0], df_puno.loc[df_puno["Modelo"] == "Bagging + Ridge (Estable, B=100)", "RMSE_log"].iloc[0]),
    ]
    bdf = pd.DataFrame(b_rows, columns=["Tipo", "Variante", "RMSE_Peru", "RMSE_Puno"])

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
    for ax, col, title in [(axes[0], "RMSE_Peru", "Perú (Test Nacional)"), (axes[1], "RMSE_Puno", "Puno (Test Regional)")]:
        sns.barplot(data=bdf, x="Tipo", y=col, hue="Variante", palette=["#c0392b", "#16a085"], ax=ax)
        for c in ax.containers:
            ax.bar_label(c, fmt="%.3f", padding=3, fontsize=9.5, fontweight="bold")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("RMSE en log-ingreso (menor es mejor)")
        ax.set_ylim(0, max(bdf["RMSE_Puno"].max(), bdf["RMSE_Peru"].max()) * 1.18)
        ax.legend(title="")
    plt.suptitle("Teorema de Breiman (1996): Bagging Mejora Modelos Inestables, No Modelos Estables", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "06_inestable_vs_estable_bagging.png", dpi=160)
    plt.close(fig)

    # Plot 07: All 7 models comparison (R2 and RMSE) Peru vs Puno
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), sharey=True)
    y_pos = np.arange(len(df_nac))
    h = 0.36
    axes[0].barh(y_pos + h / 2, df_nac["R2"], height=h, label="Perú (Test)", color="#2b5c8f")
    axes[0].barh(y_pos - h / 2, df_puno["R2"], height=h, label="Puno (Test)", color="#c0392b")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(df_nac["Modelo"])
    axes[0].set_xlabel("R² (mayor es mejor)")
    axes[0].set_title("Varianza Explicada (R²)", fontweight="bold")
    axes[0].set_xlim(min(0.0, df_puno["R2"].min() - 0.08), 0.72)
    axes[0].legend(loc="lower right")
    for i, (v1, v2) in enumerate(zip(df_nac["R2"], df_puno["R2"])):
        axes[0].text(v1 + 0.01, i + h / 2, f"{v1:.3f}", va="center", fontsize=8.5)
        axes[0].text(v2 + 0.01, i - h / 2, f"{v2:.3f}", va="center", fontsize=8.5)

    axes[1].barh(y_pos + h / 2, df_nac["RMSE_log"], height=h, label="Perú (Test)", color="#2b5c8f")
    axes[1].barh(y_pos - h / 2, df_puno["RMSE_log"], height=h, label="Puno (Test)", color="#c0392b")
    axes[1].set_xlabel("RMSE en log-ingreso (menor es mejor)")
    axes[1].set_title("Error Cuadrático Medio (RMSE)", fontweight="bold")
    axes[1].set_xlim(0.45, max(df_puno["RMSE_log"].max(), df_nac["RMSE_log"].max()) + 0.14)
    axes[1].legend(loc="lower right")
    for i, (v1, v2) in enumerate(zip(df_nac["RMSE_log"], df_puno["RMSE_log"])):
        axes[1].text(v1 + 0.01, i + h / 2, f"{v1:.3f}", va="center", fontsize=8.5)
        axes[1].text(v2 + 0.01, i - h / 2, f"{v2:.3f}", va="center", fontsize=8.5)

    plt.suptitle("Comparación de Variantes de Bagging y Contraste con Random Forest (ENAHO 2024)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "07_comparacion_variantes_bagging.png", dpi=160)
    plt.close(fig)

    # Permutation importance on Test for Bagging Clásico
    bag_classic = fitted_models["Bagging Clásico (B=200, Árboles)"]
    perm = permutation_importance(
        bag_classic,
        X_test,
        y_test,
        scoring="neg_root_mean_squared_error",
        n_repeats=10,
        random_state=42,
        n_jobs=-1,
    )
    perm_df = pd.DataFrame(
        {
            "Variable": FEATURE_COLS,
            "Etiqueta": [FEATURE_LABELS[c] for c in FEATURE_COLS],
            "Aumento_RMSE_Permutacion": np.round(perm.importances_mean, 5),
            "Desviacion": np.round(perm.importances_std, 5),
        }
    ).sort_values("Aumento_RMSE_Permutacion", ascending=False)
    perm_df.to_csv(OUT_DIR / "permutation_importance.csv", index=False)

    top10 = perm_df.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    bars = ax.barh(top10["Etiqueta"], top10["Aumento_RMSE_Permutacion"], color="#2b5c8f")
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.002, bar.get_y() + bar.get_height() / 2, f"+{w:.4f}", va="center", fontsize=9)
    ax.set_xlabel("Aumento del RMSE en prueba al permutar la variable (mayor = más importante)")
    ax.set_title("Top 10 Variables Más Importantes en Bagging Clásico (Permutación en Prueba)", fontsize=12, fontweight="bold")
    ax.set_xlim(0, top10["Aumento_RMSE_Permutacion"].max() * 1.20)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "08_importancia_permutacion_bagging.png", dpi=160)
    plt.close(fig)

    # 3 Real Puno Workers Demonstration (Real S/ vs Single Tree vs Bagging vs Random Forest)
    puno_eval = test_df[puno_mask].copy()
    puno_eval["pred_arbol_s"] = np.expm1(fitted_models["Árbol Profundo (Inestable Base)"].predict(X_puno))
    puno_eval["pred_bag_s"] = np.expm1(bag_classic.predict(X_puno))
    puno_eval["pred_rf_s"] = np.expm1(fitted_models["Random Forest (Contraste, m=sqrt(p))"].predict(X_puno))
    puno_eval["err_arbol"] = (puno_eval["pred_arbol_s"] - puno_eval["ingreso_mensual"]).abs()
    puno_eval["err_bag"] = (puno_eval["pred_bag_s"] - puno_eval["ingreso_mensual"]).abs()

    c1 = puno_eval[(puno_eval["es_rural"] == 1) & (puno_eval["tiene_contrato_formal"] == 0) & (puno_eval["ingreso_mensual"].between(350, 900))].sort_values("err_bag").iloc[0]
    c2 = puno_eval[(puno_eval["es_rural"] == 0) & (puno_eval["tiene_contrato_formal"] == 1) & (puno_eval["educacion_superior"] == 1)].sort_values("err_bag").iloc[0]
    rem = puno_eval.drop(index=[c1.name, c2.name])
    rem_good = rem[(rem["err_bag"] < 250) & (rem["err_arbol"] > 500) & (rem["ingreso_mensual"] <= 4000)].copy()
    if len(rem_good) > 0:
        rem_good["ventaja"] = rem_good["err_arbol"] - rem_good["err_bag"]
        c3 = rem_good.sort_values("ventaja", ascending=False).iloc[0]
    else:
        rem["ventaja"] = rem["err_arbol"] - rem["err_bag"]
        c3 = rem.sort_values("ventaja", ascending=False).iloc[0]

    demo_rows = []
    for label, r in [
        ("Caso 1: Rural informal (Puno)", c1),
        ("Caso 2: Urbano formal superior (Puno)", c2),
        ("Caso 3: Caso difícil (Árbol falla, Bagging acierta)", c3),
    ]:
        demo_rows.append(
            {
                "Caso": label,
                "Area": "Rural" if int(r["es_rural"]) == 1 else "Urbano",
                "Horas_sem": int(r["horas_semana"]),
                "Educ_sup": "Sí" if int(r["educacion_superior"]) == 1 else "No",
                "Contrato_formal": "Sí" if int(r["tiene_contrato_formal"]) == 1 else "No",
                "Ingreso_Real_S": round(float(r["ingreso_mensual"]), 1),
                "Pred_Arbol_S": round(float(r["pred_arbol_s"]), 1),
                "Pred_Bagging_S": round(float(r["pred_bag_s"]), 1),
                "Pred_RF_S": round(float(r["pred_rf_s"]), 1),
            }
        )
    demo_df = pd.DataFrame(demo_rows)
    demo_df.to_csv(OUT_DIR / "demo_trabajadores_puno.csv", index=False)

    melt_demo = demo_df.melt(
        id_vars=["Caso"],
        value_vars=["Ingreso_Real_S", "Pred_Arbol_S", "Pred_Bagging_S"],
        var_name="Serie",
        value_name="Soles",
    )
    melt_demo["Serie"] = melt_demo["Serie"].replace(
        {
            "Ingreso_Real_S": "Ingreso Real (S/)",
            "Pred_Arbol_S": "Árbol Profundo Solo",
            "Pred_Bagging_S": "Bagging (B=200)",
        }
    )

    fig, ax = plt.subplots(figsize=(10.8, 5.0))
    sns.barplot(data=melt_demo, x="Caso", y="Soles", hue="Serie", palette=["#1e293b", "#c0392b", "#16a085"], ax=ax)
    for c in ax.containers:
        ax.bar_label(c, fmt="S/ %.0f", padding=3, fontsize=8.8)
    ax.set_ylabel("Ingreso laboral mensual (S/)")
    ax.set_xlabel("")
    ax.set_title("3 Trabajadores Reales de Puno: Ingreso Real vs. Árbol Solo vs. Bagging", fontsize=12.5, fontweight="bold")
    ax.set_ylim(0, melt_demo["Soles"].max() * 1.18)
    ax.legend(title="")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "09_demo_trabajadores_puno.png", dpi=160)
    plt.close(fig)

    print("\n=== MÉTRICAS TEST NACIONAL (PERÚ) ===")
    print(df_nac.to_string(index=False))
    print("\n=== MÉTRICAS TEST REGIONAL (PUNO) ===")
    print(df_puno.to_string(index=False))
    print("\n=== TOP 8 IMPORTANCIA POR PERMUTACIÓN (BAGGING CLÁSICO) ===")
    print(perm_df.head(8).to_string(index=False))
    print("\n=== 3 TRABAJADORES REALES DE PUNO ===")
    print(demo_df.to_string(index=False))


if __name__ == "__main__":
    main()
