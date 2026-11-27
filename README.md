# CrediScore Perú — Motor de Admisión Crediticia y Riesgo (Scorecard WOE / IV)

Sistema end-to-end de evaluación de riesgo crediticio minorista calibrado al mercado peruano (operaciones en `S/`). Implementa el estándar regulatorio de banca (SBS / Basilea) combinando discretización mediante **Weight of Evidence (WOE)**, selección de variables por **Information Value (IV)**, **Regresión Logística escalada a Scorecard (300–850 pts)** y cálculo en tiempo real de **Pérdida Esperada ($EL = PD \times LGD \times EAD$)**.

🔗 **Demo Interactivo en Vivo:** [Probar CrediScore Perú en Streamlit](https://crediscore-peru-agiygcqmohsnczrcjlnjrb.streamlit.app/)

## Arquitectura y Resultados Técnicos
* **Dataset y Validación Temporal (OOT):** 40,000 solicitudes de crédito personal con split temporal estricto (80% entrenamiento / 20% validación *Out-of-Time* sobre los meses más recientes) y tasa de incumplimiento (`default > 90 días`) de 19.30%.
* **Motor Matemático WOE / IV (`src/02_woe_iv_engine.py`):** Transformador personalizado compatible con `scikit-learn` que discretiza variables financieras y filtra predictores con $\text{IV} \ge 0.02$ sin *data leakage*.
* **Desempeño en Validación Out-of-Time (`src/03_train_scorecard.py`):**
  * **ROC-AUC (OOT):** `0.7053` (Train: `0.7161`)
  * **Coeficiente Gini (OOT):** `0.4107` (Train: `0.4323`)
  * **Estadístico KS (OOT):** `29.89%` (Train: `31.71%`)
* **Calibración por Bandas de Riesgo:** Segmentación monotónica desde **Banda A (>645 pts, 7.61% mora real)** hasta **Banda D (<565 pts, 40.79% mora real)**.
* **Simulador Interactivo (`app.py`):** Aplicación en Streamlit para dictamen automático de políticas de admisión, auditoría transparente de puntos por variable y estimación de Pérdida Esperada.

## Ejecución Local
```bash
pip install -r requirements.txt
python src/01_generate_credit_data.py
python src/03_train_scorecard.py
streamlit run app.py
