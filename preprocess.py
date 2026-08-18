"""Preprocesa el dataset de mercado virtual: filtra, calcula market_cap y divide train/test.

Este script selecciona un `ASSET_ID` concreto del CSV generado por
`generate_sample.py`, calcula una métrica de capitalización de mercado
(`market_cap`) y realiza una división cronológica en train/test.
"""

import numpy as np
import pandas as pd

# Ruta de entrada con los datos sintéticos generados
INPUT_PATH = 'src/data/sample_generated.csv'
# Identificador del asset que se desea analizar
ASSET_ID = 'case_alpha'
# Factor arbitrario para escalar el producto price*volume a una "market cap"
MARKET_CAP_FACTOR = 381.08
# Proporción del dataset para entrenamiento (cronológico)
TRAIN_RATIO = 0.8


def get_train_test_data():
    """Carga y devuelve DataFrame completo, train y test.

    - Lee `INPUT_PATH` con pandas.
    - Filtra por `ASSET_ID` y calcula `market_cap` como price*volume*factor.
    - Realiza un split cronológico sin barajar: los primeros `TRAIN_RATIO`
      elementos son training, el resto son test.

    Retorna (df, train_data, test_data).
    """
    df = pd.read_csv(INPUT_PATH)

    # Filtrar por el asset de interés y resetear índices
    df = df[df['item_id'] == ASSET_ID].reset_index(drop=True)

    # Nueva columna con una métrica sintética de capitalización
    df['market_cap'] = df['price_usd'] * df['volume'] * MARKET_CAP_FACTOR

    # Split cronológico sin shuffle: 80% inicial para train, 20% final para test
    split_idx = int(len(df) * TRAIN_RATIO)
    train_data = df.iloc[:split_idx]
    test_data = df.iloc[split_idx:]

    return df, train_data, test_data


def main():
    """Ejecuta el preprocesado e imprime estadísticas básicas."""
    df, train_data, test_data = get_train_test_data()

    print(f"Longitud train_data: {len(train_data)}")
    print(f"Longitud test_data: {len(test_data)}")

    print("\nEstadísticos descriptivos de 'market_cap' (dataset completo):")
    print(f"min:  {np.min(df['market_cap']):.2f}")
    print(f"max:  {np.max(df['market_cap']):.2f}")
    print(f"mean: {np.mean(df['market_cap']):.2f}")
    print(f"std:  {np.std(df['market_cap']):.2f}")


if __name__ == '__main__':
    main()
