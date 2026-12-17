"""Generate the mandatory 1-page A4 submission PDF for the Bagging recovery exposition."""

from __future__ import annotations

import argparse
from pathlib import Path
from textwrap import fill

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PDF = ROOT / "docs" / "entrega_bagging_221301.pdf"
REPO_URL = "https://github.com/Hacapoxd/Bagging"


def build_pdf(youtube_url: str, out_path: Path) -> None:
    """Create a clean, single-page A4 PDF with student info, Bagging topic, and links."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(8.27, 11.69))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Header banner
    header = FancyBboxPatch(
        (0.06, 0.855),
        0.88,
        0.095,
        boxstyle="round,pad=0.012",
        facecolor="#0f172a",
        edgecolor="none",
    )
    ax.add_patch(header)
    ax.text(0.085, 0.915, "RECUPERACIÓN [EXPOSICIÓN DE CURSO] — NUEVOS TEMAS", color="#38bdf8", fontsize=11, fontweight="bold")
    ax.text(0.085, 0.878, "Semana 5 · Subtema: Bagging (Bootstrap Aggregating)", color="#ffffff", fontsize=15.5, fontweight="bold")

    # Student card
    student_box = FancyBboxPatch(
        (0.06, 0.705),
        0.88,
        0.125,
        boxstyle="round,pad=0.01",
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
        linewidth=1.2,
    )
    ax.add_patch(student_box)
    ax.text(0.085, 0.805, "DATOS DEL ESTUDIANTE", color="#0f172a", fontsize=11, fontweight="bold")
    ax.text(0.085, 0.773, "Apellidos y Nombres:  CAPIA TINTAYA HARRISON", color="#1e293b", fontsize=11)
    ax.text(0.085, 0.745, "Código de Estudiante:  221301     |     N.º de orden:  5", color="#1e293b", fontsize=11)
    ax.text(0.085, 0.717, "Semana / Subtema asignado:  Semana 5 — Bagging", color="#1e293b", fontsize=11)

    # Links card
    links_box = FancyBboxPatch(
        (0.06, 0.515),
        0.88,
        0.165,
        boxstyle="round,pad=0.01",
        facecolor="#eff6ff",
        edgecolor="#93c5fd",
        linewidth=1.2,
    )
    ax.add_patch(links_box)
    ax.text(0.085, 0.655, "ENLACES DEL PROYECTO Y VIDEO", color="#1e3a8a", fontsize=11, fontweight="bold")
    ax.text(0.085, 0.618, "Repositorio público en GitHub (código, datos procesados y notebook en Positron):", color="#1e293b", fontsize=10.5, fontweight="bold")
    ax.text(0.085, 0.592, REPO_URL, color="#1d4ed8", fontsize=10.5)
    ax.text(0.085, 0.556, "Video de exposición en YouTube (público, 15–20 min, cámara encendida):", color="#1e293b", fontsize=10.5, fontweight="bold")
    ax.text(0.085, 0.530, youtube_url, color="#b91c1c" if "PENDIENTE" in youtube_url else "#1d4ed8", fontsize=10.5)

    # Summary card
    summary_box = FancyBboxPatch(
        (0.06, 0.105),
        0.88,
        0.385,
        boxstyle="round,pad=0.01",
        facecolor="#ffffff",
        edgecolor="#cbd5e1",
        linewidth=1.2,
    )
    ax.add_patch(summary_box)
    ax.text(0.085, 0.465, "RESUMEN DEL EJEMPLO ORIGINAL (PERÚ Y PUNO — ENAHO 2024 MÓDULO 05)", color="#0f172a", fontsize=10.8, fontweight="bold")

    paragraphs = [
        "Problemática: Predicción del ingreso laboral mensual (en log-ingreso y Soles S/) de trabajadores "
        "ocupados del Perú con análisis focalizado en Puno usando 22 variables laborales, educativas y "
        "sectoriales (CIIU) de microdatos reales del INEI (ENAHO 2024 Módulo 05: 48,931 trabajadores en Perú "
        "con mediana S/ 1,193; 1,447 en Puno con mediana S/ 803).",
        "Fundamentos y modelos comparados en Python + Positron: Verificación empírica de la constante OOB "
        "(36.77% vs. 36.79% teórico), convergencia del error al crecer B (sin sobreajuste), experimento de "
        "estabilidad en 15 perturbaciones, teorema de Breiman (Árbol Profundo inestable vs. Regresión Ridge "
        "estable con Bagging), Pasting, Random Subspaces y contraste con Random Forest.",
        "Resultados clave: En Puno, Bagging redujo la varianza empírica de las predicciones en -94.2%, "
        "rescatando el R² de un Árbol Profundo de -0.1108 a 0.4456 y reduciendo el error medio de S/ 887.5 "
        "a S/ 464.8 (-47.6%); en cambio, sobre Ridge el error permaneció intacto (0.6724). Las variables "
        "más relevantes por permutación fueron horas trabajadas, contrato formal, independencia, sexo y educación.",
    ]

    y_cursor = 0.436
    for para in paragraphs:
        wrapped = fill(para, width=90)
        n_lines = wrapped.count("\n") + 1
        ax.text(0.085, y_cursor, wrapped, color="#334155", fontsize=9.8, va="top", linespacing=1.42)
        y_cursor -= 0.0205 * n_lines + 0.016

    ax.text(
        0.50,
        0.055,
        "FINESI – UNA Puno  |  Ciencia de Datos 2026-II  |  Material y código 100% originales",
        color="#64748b",
        fontsize=9,
        ha="center",
    )

    with PdfPages(out_path) as pdf:
        pdf.savefig(fig)
    plt.close(fig)
    print(f"PDF de 1 página generado en: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Genera el PDF de 1 página para la exposición de Bagging.")
    parser.add_argument(
        "--youtube-url",
        default="[PENDIENTE - ejecutar: python docs/generate_pdf.py --youtube-url \"TU_LINK_YOUTUBE\"]",
        help="Enlace público del video en YouTube.",
    )
    parser.add_argument("--output", default=str(DEFAULT_PDF), help="Ruta de salida del PDF.")
    args = parser.parse_args()
    build_pdf(args.youtube_url, Path(args.output))


if __name__ == "__main__":
    main()
