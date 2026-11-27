import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class WOEBinner(BaseEstimator, TransformerMixin):
    """
    Transformador de discretización (Binning), Weight of Evidence (WOE)
    e Information Value (IV) para modelos de Credit Scoring.
    """

    def __init__(self, num_bins: int = 5, min_iv: float = 0.02, eps: float = 1e-6):
        self.num_bins = num_bins
        self.min_iv = min_iv
        self.eps = eps
        self.bin_edges_ = {}
        self.woe_maps_ = {}
        self.iv_summary_ = None
        self.selected_features_ = []

    def _compute_woe_table(self, series_binned: pd.Series, y: pd.Series) -> pd.DataFrame:
        df_tmp = pd.DataFrame({"bin": series_binned.astype(str), "target": y.values})
        total_bad = df_tmp["target"].sum()
        total_good = len(df_tmp) - total_bad

        grouped = df_tmp.groupby("bin", observed=False)["target"].agg(
            total="count",
            bad="sum"
        ).reset_index()
        grouped["good"] = grouped["total"] - grouped["bad"]
        grouped["bad_rate"] = grouped["bad"] / grouped["total"]

        dist_good = np.maximum(grouped["good"] / total_good, self.eps)
        dist_bad = np.maximum(grouped["bad"] / total_bad, self.eps)

        grouped["woe"] = np.log(dist_good / dist_bad)
        grouped["iv_bin"] = (dist_good - dist_bad) * grouped["woe"]
        return grouped

    def fit(self, X: pd.DataFrame, y: pd.Series):
        iv_records = []
        self.bin_edges_ = {}
        self.woe_maps_ = {}
        self.woe_tables_ = {}

        for col in X.columns:
            if pd.api.types.is_numeric_dtype(X[col]) and X[col].nunique() > self.num_bins:
                _, edges = pd.qcut(X[col], q=self.num_bins, retbins=True, duplicates="drop")
                edges[0] = -np.inf
                edges[-1] = np.inf
                self.bin_edges_[col] = edges
                binned = pd.cut(X[col], bins=edges, include_lowest=True)
            else:
                self.bin_edges_[col] = None
                binned = X[col].astype(str)

            table = self._compute_woe_table(binned, y)
            iv_total = table["iv_bin"].sum()
            self.woe_tables_[col] = table
            self.woe_maps_[col] = dict(zip(table["bin"], table["woe"]))

            strength = (
                "Fuerte" if iv_total >= 0.30
                else "Medio" if iv_total >= 0.10
                else "Débil" if iv_total >= 0.02
                else "Descartada"
            )
            iv_records.append({
                "variable": col,
                "iv": round(iv_total, 4),
                "poder_predictivo": strength,
                "num_bins": len(table)
            })

        self.iv_summary_ = pd.DataFrame(iv_records).sort_values("iv", ascending=False).reset_index(drop=True)
        self.selected_features_ = self.iv_summary_[self.iv_summary_["iv"] >= self.min_iv]["variable"].tolist()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_woe = pd.DataFrame(index=X.index)
        for col in self.selected_features_:
            edges = self.bin_edges_[col]
            if edges is not None:
                binned = pd.cut(X[col], bins=edges, include_lowest=True).astype(str)
            else:
                binned = X[col].astype(str)
            X_woe[f"{col}_woe"] = binned.map(self.woe_maps_[col]).fillna(0.0)
        return X_woe


if __name__ == "__main__":
    df = pd.read_csv("data/solicitudes_credito.csv")
    df = df.sort_values("fecha_solicitud").reset_index(drop=True)
    split_idx = int(len(df) * 0.8)

    feature_cols = [
        "edad", "antiguedad_laboral_meses", "ingreso_mensual_pen", "tipo_vivienda",
        "utilizacion_linea_tc", "dias_mora_max_12m", "consultas_buro_6m",
        "num_entidades_deuda", "monto_solicitado_pen", "plazo_meses", "ratio_cuota_ingreso"
    ]

    train_df = df.iloc[:split_idx]
    binner = WOEBinner(num_bins=5, min_iv=0.02)
    binner.fit(train_df[feature_cols], train_df["default_90d"])

    print("=== RANKING DE INFORMATION VALUE (IV) EN TRAIN (80% TEMPORAL) ===")
    print(binner.iv_summary_.to_string(index=False))
    print(f"\nVariables seleccionadas (IV >= 0.02): {len(binner.selected_features_)} de {len(feature_cols)}")