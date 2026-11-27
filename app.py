import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

st.set_page_config(
    page_title="CrediScore Perú | Motor de Admisión Crediticia",
    page_icon="🏦",
    layout="wide"
)


@st.cache_resource
def load_artifacts():
    artifact = joblib.load("models/scorecard_model.joblib")
    with open("models/scorecard_metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return artifact, metrics


def classify_band(score: int) -> tuple[str, str]:
    if score > 645:
        return "A — Bajo Riesgo", "APROBADO AUTOMÁTICO (Tasa Preferencial)"
    elif score >= 606:
        return "B — Riesgo Moderado", "APROBADO ESTÁNDAR"
    elif score >= 565:
        return "C — Riesgo Medio-Alto", "REVISIÓN MANUAL / REDUCCIÓN DE MONTO"
    else:
        return "D — Alto Riesgo", "RECHAZADO POR POLÍTICA DE RIESGO"


def get_point_breakdown(input_df: pd.DataFrame, artifact: dict) -> pd.DataFrame:
    binner = artifact["binner"]
    scorecard_df = artifact["scorecard_table"]
    rows = []

    for col in artifact["selected_features"]:
        val = input_df[col].iloc[0]
        edges = binner.bin_edges_[col]
        if edges is not None:
            bin_label = str(pd.cut(pd.Series([val]), bins=edges, include_lowest=True).iloc[0])
        else:
            bin_label = str(val)

        match = scorecard_df[
            (scorecard_df["variable"] == col) & (scorecard_df["bin"] == bin_label)
        ]
        if not match.empty:
            pts = int(match["puntos"].iloc[0])
            woe = round(float(match["woe"].iloc[0]), 4)
            bad_rate = float(match["bad_rate"].iloc[0])
        else:
            pts, woe, bad_rate = 0, 0.0, 0.0

        rows.append({
            "Variable": col,
            "Valor Ingresado": val,
            "Tramo (Bin)": bin_label,
            "WOE": woe,
            "Mora Histórica Tramo": f"{bad_rate:.1%}",
            "Puntos Scorecard": pts
        })

    return pd.DataFrame(rows).sort_values("Puntos Scorecard", ascending=False)


artifact, metrics = load_artifacts()

st.title("🏦 CrediScore Perú — Motor de Admisión y Riesgo Crediticio")
st.markdown(
    "Sistema de evaluación crediticia minorista basado en **Weight of Evidence (WOE)**, "
    "**Information Value (IV)**, **Scorecard Calibrada (300–850 pts)** y cálculo de **Pérdida Esperada ($EL$)**."
)

# Sidebar: Datos del solicitante y de la operación
st.sidebar.header("📋 Perfil del Solicitante")
edad = st.sidebar.slider("Edad (años)", 21, 68, 34)
antiguedad_laboral = st.sidebar.slider("Antigüedad laboral (meses)", 1, 240, 36)
ingreso_mensual = st.sidebar.number_input("Ingreso mensual neto (S/)", 1130.0, 25000.0, 3800.0, step=100.0)
tipo_vivienda = st.sidebar.selectbox("Tipo de vivienda", ["Propia", "Familiar", "Alquilada"])

st.sidebar.header("💳 Comportamiento Buró (Sentinel / SBS)")
dias_mora_max = st.sidebar.selectbox("Días de mora máxima (últimos 12m)", [0, 15, 30, 60, 90], index=0)
utilizacion_tc = st.sidebar.slider("Utilización línea tarjeta de crédito (%)", 0, 100, 32) / 100.0
consultas_buro = st.sidebar.slider("Consultas en buró (últimos 6m)", 0, 10, 1)
num_entidades = st.sidebar.slider("Número de entidades con deuda", 1, 5, 2)

st.sidebar.header("💰 Condiciones del Préstamo")
monto_solicitado = st.sidebar.number_input("Monto solicitado (S/)", 1500.0, 80000.0, 12000.0, step=500.0)
plazo_meses = st.sidebar.selectbox("Plazo (meses)", [12, 18, 24, 36, 48], index=2)
lgd_pct = st.sidebar.slider("LGD estimada — Severidad de pérdida (%)", 20, 90, 45) / 100.0

# Cálculo de cuota mensual estimada (TEM ~ 2.08% -> TEA ~ 28%)
tem = 0.0208
cuota_mensual = monto_solicitado * (tem * (1 + tem) ** plazo_meses) / ((1 + tem) ** plazo_meses - 1)
ratio_cuota_ingreso = cuota_mensual / ingreso_mensual

input_data = pd.DataFrame([{
    "edad": edad,
    "antiguedad_laboral_meses": antiguedad_laboral,
    "ingreso_mensual_pen": ingreso_mensual,
    "tipo_vivienda": tipo_vivienda,
    "utilizacion_linea_tc": utilizacion_tc,
    "dias_mora_max_12m": dias_mora_max,
    "consultas_buro_6m": consultas_buro,
    "num_entidades_deuda": num_entidades,
    "monto_solicitado_pen": monto_solicitado,
    "plazo_meses": plazo_meses,
    "ratio_cuota_ingreso": round(ratio_cuota_ingreso, 4)
}])

# Inferencia del modelo
binner = artifact["binner"]
clf = artifact["model"]
X_woe = binner.transform(input_data[artifact["feature_cols"]])
pd_est = float(clf.predict_proba(X_woe)[0, 1])
logit_val = float(clf.decision_function(X_woe)[0])
score_raw = artifact["offset"] - artifact["factor"] * logit_val
score_final = int(np.clip(np.round(score_raw, 0), 300, 850))

banda, dictamen = classify_band(score_final)
ead = monto_solicitado
expected_loss = pd_est * lgd_pct * ead

# Panel principal de resultados
tab1, tab2 = st.tabs(["🎯 Evaluación de Solicitud", "📊 Validación Técnica (OOT / IV / Bandas)"])

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Score Crediticio", f"{score_final} pts", banda)
    c2.metric("Probabilidad de Default (PD)", f"{pd_est:.2%}")
    c3.metric("Cuota / Ingreso", f"{ratio_cuota_ingreso:.1%}", f"Cuota: S/ {cuota_mensual:,.2f}")
    c4.metric("Pérdida Esperada (EL)", f"S/ {expected_loss:,.2f}", f"LGD: {lgd_pct:.0%}")

    if "APROBADO" in dictamen:
        st.success(f"**Dictamen de Política Crediticia:** {dictamen}")
    elif "REVISIÓN" in dictamen:
        st.warning(f"**Dictamen de Política Crediticia:** {dictamen}")
    else:
        st.error(f"**Dictamen de Política Crediticia:** {dictamen}")

    st.subheader("🔍 Desglose Transparente de Puntaje (Scorecard Audit)")
    breakdown_df = get_point_breakdown(input_data, artifact)
    st.dataframe(breakdown_df, use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Métricas de Discriminación en Validación Temporal (Out-of-Time)")
    m1, m2, m3 = st.columns(3)
    m1.metric("ROC-AUC (OOT)", f"{metrics['oot']['roc_auc']:.4f}", f"Train: {metrics['train']['roc_auc']:.4f}")
    m2.metric("Coeficiente Gini (OOT)", f"{metrics['oot']['gini']:.4f}", f"Train: {metrics['train']['gini']:.4f}")
    m3.metric("Estadístico KS (OOT)", f"{metrics['oot']['ks']:.2%}", f"Train: {metrics['train']['ks']:.2%}")

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("**Ranking de Information Value (IV)**")
        st.dataframe(pd.DataFrame(metrics["iv_ranking"]), use_container_width=True, hide_index=True)

    with col_right:
        st.markdown("**Calibración por Bandas de Riesgo (OOT)**")
        band_df = pd.DataFrame(metrics["band_summary"])
        band_df["tasa_default_real"] = band_df["tasa_default_real"].map(lambda x: f"{x:.2%}")
        band_df["pd_promedio"] = band_df["pd_promedio"].map(lambda x: f"{x:.2%}")
        band_df["score_promedio"] = band_df["score_promedio"].map(lambda x: f"{x:.1f}")
        st.dataframe(band_df, use_container_width=True, hide_index=True)