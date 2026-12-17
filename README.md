# Bagging (Bootstrap Aggregating) Aplicado a la Predicción del Ingreso Laboral en Perú y Puno (ENAHO 2024)

**Recuperación [Exposición de Curso] — Semana 5 · Subtema: Bagging**  
- **Estudiante:** CAPIA TINTAYA HARRISON  
- **Código:** `221301` (N.º 5) — FINESI, UNA Puno  
- **IDE:** Positron + Python 3.12  
- **Repositorio:** https://github.com/Hacapoxd/Bagging  
- **Video en YouTube:** *(se actualizará al publicar el video)*

---

## 1. Descripción del Proyecto
Este repositorio desarrolla de manera 100% original y reproducible los fundamentos teóricos, matemáticos y empíricos del algoritmo **Bagging (*Bootstrap Aggregating*, Breiman 1996)** aplicados a un problema real del mercado laboral peruano: **predecir el ingreso laboral mensual (`log_ingreso` y Soles S/) de trabajadores ocupados del Perú**, con evaluación focalizada en **Puno**, utilizando microdatos oficiales de la **ENAHO 2024 — Módulo 05 (Empleo e Ingresos)** del INEI.

- **Muestra limpia integrada:** `48,931` trabajadores ocupados en Perú (`1,447` en Puno, UBIGEO `21`), `22` variables laborales y sectoriales CIIU, `0` valores nulos.
- **Brecha salarial real observada:** Mediana Perú `S/ 1,193.4/mes` vs. Puno `S/ 803.2/mes` (Puno urbano `S/ 1,080.5` vs. Puno rural `S/ 603.5`).

---

## 2. Verificación Empírica de los Fundamentos de Bagging
1. **Regla Bootstrap Out-of-Bag (OOB):** proporción empírica fuera de bolsa en 100 muestras bootstrap = **`36.77%`** (constante teórica $e^{-1} \approx 36.79\%$).
2. **Estabilidad y reducción de varianza en Puno (15 submuestras perturbadas):** Bagging redujo la varianza de las predicciones de `0.13786` a `0.00797` (**`-94.2%`**).
3. **Validación OOB sin costo extra:** `OOB R² = 0.5248` vs. `CV5 R² = 0.5258` vs. `Test R² = 0.5179`.
4. **Teorema de Breiman (1996) — Inestable vs. Estable:** sobre un Árbol Profundo (inestable), Bagging recorta el error en soles en Puno en **`-47.6%`** (`S/ 887.5 → S/ 464.8`); sobre Regresión Ridge (estable), el error permanece prácticamente idéntico (`RMSE 0.6724 → 0.6724`).

---

## 3. Resultados Comparativos

### Test Nacional (Perú)
| Modelo | CV5 R² | OOB R² | R² Test | RMSE (log) | MAE (log) | MAE (S/) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Árbol Profundo (Inestable Base) | 0.0297 | — | 0.0312 | 0.9063 | 0.6837 | S/ 1,004.6 |
| **Bagging Clásico (B=200, Árboles)** | **0.5258** | **0.5248** | **0.5179** | **0.6393** | **0.4829** | **S/ 675.8** |
| Regresión Ridge (Estable Base) | 0.4762 | — | 0.4667 | 0.6724 | 0.5216 | S/ 731.3 |
| Bagging + Ridge (Estable, B=100) | 0.4762 | — | 0.4667 | 0.6724 | 0.5216 | S/ 731.4 |
| Pasting (Sin reemplazo, 70%) | 0.5175 | — | 0.5118 | 0.6434 | 0.4857 | S/ 679.9 |
| Random Subspaces (60% variables) | 0.5297 | 0.5293 | 0.5214 | 0.6370 | 0.4848 | S/ 678.1 |
| Random Forest (Contraste, $m=\sqrt{p}$) | 0.5374 | 0.5377 | 0.5302 | 0.6311 | 0.4787 | S/ 669.0 |

### Test Regional (Puno, n=290 trabajadores en prueba)
| Modelo | R² Puno | RMSE (log) | MAE (log) | MAE (S/) |
| :--- | :---: | :---: | :---: | :---: |
| Árbol Profundo (Inestable Base) | -0.1108 | 0.9803 | 0.7356 | S/ 887.5 |
| **Bagging Clásico (B=200, Árboles)** | **0.4456** | **0.6926** | **0.5287** | **S/ 464.8** |
| Regresión Ridge (Estable Base) | 0.4590 | 0.6841 | 0.5556 | S/ 498.1 |
| Bagging + Ridge (Estable, B=100) | 0.4588 | 0.6843 | 0.5556 | S/ 498.1 |
| Pasting (Sin reemplazo, 70%) | 0.4409 | 0.6955 | 0.5323 | S/ 469.9 |
| Random Subspaces (60% variables) | 0.4640 | 0.6810 | 0.5330 | S/ 464.6 |
| Random Forest (Contraste, $m=\sqrt{p}$) | 0.4646 | 0.6806 | 0.5330 | S/ 466.1 |

![Convergencia OOB](outputs/figures/04_convergencia_oob_bagging.png)
![Estabilidad de varianza en Puno](outputs/figures/05_estabilidad_varianza_puno.png)
![Teorema de Breiman](outputs/figures/06_inestable_vs_estable_bagging.png)
![Comparación variantes Bagging](outputs/figures/07_comparacion_variantes_bagging.png)
![3 trabajadores reales de Puno](outputs/figures/09_demo_trabajadores_puno.png)

---

## 4. Instrucciones de Reproducción

1. **Clonar el repositorio:**
   ```bash
   git clone https://github.com/Hacapoxd/Bagging.git
   cd Bagging
   ```

2. **Crear entorno virtual e instalar dependencias:**
   ```bash
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

3. **Ejecutar el pipeline completo de Data Science:**
   ```bash
   python src/download_data.py        # Descarga ENAHO 2024 Módulo 05 (INEI)
   python src/clean_data.py           # Limpia 48,931 trabajadores (1,447 en Puno)
   python src/eda.py                  # Gráficos exploratorios Perú vs Puno
   python src/features.py             # Construye 22 predictores laborales y CIIU
   python src/bagging_theory_demo.py  # Verifica OOB 36.8%, convergencia B y varianza -94.2%
   python src/train_compare.py        # Compara 7 modelos, permutación y 3 casos de Puno
   ```

4. **Abrir la demostración interactiva en Positron:**
   - Abrir la carpeta del repositorio en **Positron**, elegir el intérprete `.venv` y ejecutar `notebooks/exposicion_bagging_enaho2024.ipynb`.

---

## 5. Estructura del Repositorio
```text
├── data/
│   ├── raw/                  # Microdatos crudos INEI (ignorados en Git; descargables con src/download_data.py)
│   └── processed/            # Bases limpias y variables laborales (enaho2024_empleo_*.csv)
├── docs/
│   ├── generate_pdf.py       # Generador de ficha PDF de 1 página
│   └── entrega_bagging_221301.pdf
├── notebooks/
│   └── exposicion_bagging_enaho2024.ipynb
├── outputs/
│   ├── figures/              # 9 gráficos explicativos y comparativos
│   └── *.csv                 # Tablas de métricas, OOB, estabilidad, permutación y 3 casos de Puno
├── slides/
│   ├── assets/               # Infografías propias generadas para Bagging
│   ├── design_system.css
│   └── diapositivas_bagging.html
├── src/
│   ├── download_data.py
│   ├── clean_data.py
│   ├── eda.py
│   ├── features.py
│   ├── bagging_theory_demo.py
│   ├── train_compare.py
│   └── build_video_brand.py
├── requirements.txt
└── README.md
```
