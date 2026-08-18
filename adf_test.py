"""Evalúa la estacionariedad de la serie `market_cap` con la prueba ADF.

Compara la serie original y su primera diferencia (d=1) usando la prueba
de Dickey-Fuller aumentada para ayudar a decidir si es necesario diferenciar
antes de ajustar modelos ARIMA.
"""

import pandas as pd
from statsmodels.tsa.stattools import adfuller

INPUT_PATH = 'src/data/sample_generated.csv'
ASSET_ID = 'case_alpha'
MARKET_CAP_FACTOR = 381.08
TRAIN_RATIO = 0.8


def print_adf_result(title, series):
    """Ejecuta ADF y muestra estadístico y p-valor con formato legible."""
    adf_statistic, p_value = adfuller(series)[:2]
    print(f"\n--- {title} ---")
    print(f"Estadístico ADF: {round(adf_statistic, 4)}")
    print(f"P-valor: {round(p_value, 6)}")


def main():
    # Cargar y filtrar el asset de interés
    df = pd.read_csv(INPUT_PATH)
    df = df[df['item_id'] == ASSET_ID].reset_index(drop=True)
    df['market_cap'] = df['price_usd'] * df['volume'] * MARKET_CAP_FACTOR

    # Usar solo la porción de train para el diagnóstico
    split_idx = int(len(df) * TRAIN_RATIO)
    train_data = df.iloc[:split_idx]

    print_adf_result('Serie Original', train_data['market_cap'])

    diff_series = train_data['market_cap'].diff().dropna()
    print_adf_result('Serie Transformada (d=1)', diff_series)


if __name__ == '__main__':
    main()
