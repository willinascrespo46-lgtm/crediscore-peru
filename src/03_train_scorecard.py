import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from importlib import import_module

sys.path.append(os.path.dirname(__file__))
woe_module = import_module("02_woe_iv_engine")
WOEBinner = woe_module.WOEBinner


def compute_ks_and_gini(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    roc_auc = roc_auc_score(y_true, y_prob)
    gini = 2 * roc_auc - 1
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    ks_stat = np.max(tpr - fpr)
    ks_idx = np.argmax(tpr - fpr)
    return {
        "roc_auc": round(float(roc_auc), 4),
        "gini": round(float(gini), 4),
        "ks": round(float(ks_stat), 4),
        "ks_threshold_pd": round(float(thresholds[ks_idx]), 4)
    }


def build_scorecard_table(
    binner: WOEBinner,
    clf: LogisticRegression,
    base_score: float = 600.0,
    base_odds: float = 4.2,
    pdo: float = 40.0
) -> tuple[pd.DataFrame, float, float]:
    """
    Convierte los coeficientes de Regresión Logística + WOE en puntos de Scorecard.
    Calibrado a cartera minorista (base_score=600 en base_odds=4.2, PDO=40).
    Score = Offset - Factor * logit
    """
    factor = pdo / np.log(2)
    offset = base_score - factor * np.log(base_odds)

    intercept = float(clf.intercept_[0])
    coefs = dict(zip(binner.selected_features_, clf.coef_[0]))
    n_vars = len(binner.selected_features_)

    rows = []
    for var in binner.selected_features_:
        beta = float(coefs[var])
        table = binner.woe_tables_[var].copy()
        table["puntos"] = np.round(
            -(beta * table["woe"] + intercept / n_vars) * factor + (offset / n_vars), 0
        ).astype(int)
        table["variable"] = var
        table["coef_logit"] = round(beta, 4)
        rows.append(table[["variable", "bin", "total", "bad", "bad_rate", "woe", "iv_bin", "puntos"]])

    scorecard_df = pd.concat(rows, ignore_index=True)
    return scorecard_df, float(factor), float(offset)


def train_and_evaluate():
    df = pd.read_csv("data/solicitudes_credito.csv")
    df = df.sort_values("fecha_solicitud").reset_index(drop=True)

    feature_cols = [
        "edad", "antiguedad_laboral_meses", "ingreso_mensual_pen", "tipo_vivienda",
        "utilizacion_linea_tc", "dias_mora_max_12m", "consultas_buro_6m",
        "num_entidades_deuda", "monto_solicitado_pen", "plazo_meses", "ratio_cuota_ingreso"
    ]

    # Split temporal estricto (80% Train / 20% Out-of-Time Validation)
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx].copy()
    oot_df = df.iloc[split_idx:].copy()

    # 1. Ajuste de WOE e IV solo en Train
    binner = WOEBinner(num_bins=5, min_iv=0.02)
    X_train_woe = binner.fit_transform(train_df[feature_cols], train_df["default_90d"])
    y_train = train_df["default_90d"].values

    X_oot_woe = binner.transform(oot_df[feature_cols])
    y_oot = oot_df["default_90d"].values

    # 2. Entrenamiento de Regresión Logística (estándar regulatorio SBS)
    clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
    clf.fit(X_train_woe, y_train)

    # 3. Evaluación en Train y Out-of-Time (OOT)
    train_probs = clf.predict_proba(X_train_woe)[:, 1]
    oot_probs = clf.predict_proba(X_oot_woe)[:, 1]

    train_metrics = compute_ks_and_gini(y_train, train_probs)
    oot_metrics = compute_ks_and_gini(y_oot, oot_probs)

    # 4. Construcción de la tabla de puntos Scorecard (300 - 850)
    scorecard_df, factor, offset = build_scorecard_table(binner, clf)

    # Calcular Score para todo OOT
    oot_logits = clf.decision_function(X_oot_woe)
    oot_scores = np.clip(np.round(offset - factor * oot_logits, 0), 300, 850).astype(int)
    oot_df["score"] = oot_scores
    oot_df["pd_estimada"] = oot_probs

    # Análisis por bandas de riesgo (Buro / Banca)
    bins_score = [0, 565, 605, 645, 900]
    labels_score = [
        "D - Alto Riesgo (<565)",
        "C - Riesgo Medio-Alto (565-605)",
        "B - Riesgo Moderado (606-645)",
        "A - Bajo Riesgo (>645)"
    ]
    oot_df["banda_riesgo"] = pd.cut(oot_df["score"], bins=bins_score, labels=labels_score)
    band_summary = oot_df.groupby("banda_riesgo", observed=False).agg(
        solicitudes=("default_90d", "count"),
        tasa_default_real=("default_90d", "mean"),
        pd_promedio=("pd_estimada", "mean"),
        score_promedio=("score", "mean")
    ).reset_index()

    print("=== MÉTRICAS DE VALIDACIÓN DE SCORECARD ===")
    print(f"TRAIN (n={len(train_df):,}) -> ROC-AUC: {train_metrics['roc_auc']} | Gini: {train_metrics['gini']} | KS: {train_metrics['ks']:.2%}")
    print(f"OOT   (n={len(oot_df):,}) -> ROC-AUC: {oot_metrics['roc_auc']} | Gini: {oot_metrics['gini']} | KS: {oot_metrics['ks']:.2%}")

    print("\n=== SEGMENTACIÓN POR BANDAS DE RIESGO EN OOT (20% TEMPORAL) ===")
    print(band_summary.to_string(index=False))

    # 5. Guardar artefactos para producción
    os.makedirs("models", exist_ok=True)
    artifact = {
        "binner": binner,
        "model": clf,
        "feature_cols": feature_cols,
        "selected_features": binner.selected_features_,
        "factor": factor,
        "offset": offset,
        "scorecard_table": scorecard_df,
        "band_summary": band_summary
    }
    joblib.dump(artifact, "models/scorecard_model.joblib")

    metrics_payload = {
        "train": train_metrics,
        "oot": oot_metrics,
        "iv_ranking": binner.iv_summary_.to_dict(orient="records"),
        "band_summary": band_summary.assign(
            banda_riesgo=band_summary["banda_riesgo"].astype(str)
        ).to_dict(orient="records")
    }
    with open("models/scorecard_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2, ensure_ascii=False)

    print("\nArtefactos guardados en models/scorecard_model.joblib y models/scorecard_metrics.json")


if __name__ == "__main__":
    train_and_evaluate()