import os
import numpy as np
import pandas as pd

def generate_credit_data(n_samples: int = 40000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # 1. Variables sociodemográficas y laborales (en Soles - PEN)
    edad = rng.integers(21, 68, size=n_samples)
    antiguedad_laboral_meses = np.clip(
        rng.exponential(scale=36, size=n_samples).astype(int), 1, 360
    )
    ingreso_mensual_pen = np.round(
        np.clip(rng.lognormal(mean=7.95, sigma=0.55, size=n_samples), 1130, 25000), 2
    )
    tipo_vivienda = rng.choice(
        ["Propia", "Familiar", "Alquilada"], size=n_samples, p=[0.35, 0.40, 0.25]
    )

    # 2. Variables de comportamiento financiero y buró (Sentinel / SBS)
    utilizacion_linea_tc = np.round(rng.beta(a=2.2, b=3.0, size=n_samples), 4)
    dias_mora_max_12m = rng.choice(
        [0, 15, 30, 60, 90], size=n_samples, p=[0.68, 0.14, 0.09, 0.05, 0.04]
    )
    consultas_buro_6m = rng.poisson(lam=1.6, size=n_samples)
    num_entidades_deuda = rng.choice([1, 2, 3, 4, 5], size=n_samples, p=[0.35, 0.32, 0.18, 0.10, 0.05])

    # 3. Características de la operación solicitada
    monto_solicitado_pen = np.round(
        np.clip(ingreso_mensual_pen * rng.uniform(1.5, 8.0, size=n_samples), 1500, 80000), 2
    )
    plazo_meses = rng.choice([12, 18, 24, 36, 48], size=n_samples, p=[0.20, 0.20, 0.30, 0.20, 0.10])
    # Cuota mensual aproximada (TEA referencial ~28% -> TEM ~2.08%)
    tem = 0.0208
    cuota_estimada = monto_solicitado_pen * (tem * (1 + tem) ** plazo_meses) / ((1 + tem) ** plazo_meses - 1)
    ratio_cuota_ingreso = np.round(cuota_estimada / ingreso_mensual_pen, 4)

    # 4. Construcción del log-odds real de incumplimiento (Default > 90 días)
    logit = (
        -2.65
        + 0.022 * dias_mora_max_12m
        + 1.65 * utilizacion_linea_tc
        + 2.40 * np.maximum(0, ratio_cuota_ingreso - 0.30)
        + 0.24 * consultas_buro_6m
        + 0.18 * (num_entidades_deuda - 1)
        - 0.012 * np.minimum(antiguedad_laboral_meses, 120)
        - 0.015 * (edad - 21)
        + np.where(tipo_vivienda == "Alquilada", 0.28, np.where(tipo_vivienda == "Familiar", 0.10, -0.15))
        + rng.normal(0, 0.35, size=n_samples)
    )

    prob_default = 1 / (1 + np.exp(-logit))
    default_90d = rng.binomial(1, prob_default)

    # Fecha de solicitud (12 meses para validación Out-of-Time / OOT)
    fechas = pd.date_range("2025-01-01", "2025-12-31", freq="h")
    fecha_solicitud = np.sort(rng.choice(fechas, size=n_samples))

    df = pd.DataFrame({
        "solicitud_id": [f"SOL-{i:06d}" for i in range(1, n_samples + 1)],
        "fecha_solicitud": fecha_solicitud,
        "edad": edad,
        "antiguedad_laboral_meses": antiguedad_laboral_meses,
        "ingreso_mensual_pen": ingreso_mensual_pen,
        "tipo_vivienda": tipo_vivienda,
        "utilizacion_linea_tc": utilizacion_linea_tc,
        "dias_mora_max_12m": dias_mora_max_12m,
        "consultas_buro_6m": consultas_buro_6m,
        "num_entidades_deuda": num_entidades_deuda,
        "monto_solicitado_pen": monto_solicitado_pen,
        "plazo_meses": plazo_meses,
        "ratio_cuota_ingreso": ratio_cuota_ingreso,
        "default_90d": default_90d
    })

    os.makedirs("data", exist_ok=True)
    output_path = os.path.join("data", "solicitudes_credito.csv")
    df.to_csv(output_path, index=False)

    print(f"Dataset generado exitosamente en: {output_path}")
    print(f"Total registros: {len(df):,} | Tasa de Default (>90d): {df['default_90d'].mean():.2%}")
    return df

if __name__ == "__main__":
    generate_credit_data()