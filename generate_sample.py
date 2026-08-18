"""Genera un dataset sintético de precios de items de un mercado virtual.

Este módulo crea un CSV con observaciones diarias de varios items, su precio
estimado en USD, el volumen ficticio y una marca de evento en una fecha
específica. Está pensado para producir datos de ejemplo para experimentar
con modelos de series temporales y detección de choques.
"""

import csv
import os
from datetime import date, timedelta

# Fecha inicial de la serie temporal (primer día del dataset)
START_DATE = date(2018, 1, 1)
# Número total de días a generar (cubre varios años)
NUM_DAYS = 2923

# Precio base por item (valor inicial aproximado en USD)
BASE_PRICES = {
    'case_alpha': 0.45,
    'case_beta': 1.2,
    'sticker_tour': 10.0,
}

# Clasificación de rareza para cada item (atributo categórico)
RARITIES = {
    'case_alpha': 'common',
    'case_beta': 'uncommon',
    'sticker_tour': 'rare',
}

# Fecha en la que se introduce un 'evento' que provoca un choque en los precios
EVENT_DATE = date(2023, 9, 21)

# Ruta de salida relativa dentro del proyecto
OUTPUT_PATH = os.path.join('src', 'data', 'sample_generated.csv')



def generate_rows():

    rows = []
    for i in range(NUM_DAYS):
        current_date = START_DATE + timedelta(days=i)

        # indicador binario que marca el día del evento
        event = 1 if current_date == EVENT_DATE else 0

        # volumen sintético que varía periódicamente
        vol = 1000 + (i % 50) * 50

        for item_id, base_price in BASE_PRICES.items():
            # pequeño incremento anual simulado sobre el precio base
            p = base_price * (1 + (i % 365) / 1000)

            # Choque de volatilidad estructural en 'case_alpha' en la fecha del evento
            if event == 1 and item_id == 'case_alpha':
                p *= 3000

            rows.append([
                current_date.strftime('%Y-%m-%d'),
                item_id,
                round(p, 2),
                vol,
                event,
                RARITIES[item_id],
            ])
    return rows


def main():
    """Escribe el CSV de salida en `OUTPUT_PATH`.

    Crea el directorio destino si no existe y vuelca todas las filas generadas
    por `generate_rows()` con una cabecera adecuada.
    """
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    with open(OUTPUT_PATH, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['date', 'item_id', 'price_usd', 'volume', 'event_update', 'rarity'])
        writer.writerows(generate_rows())

    print(f"Dataset generado en: {OUTPUT_PATH}")


if __name__ == '__main__':
    main()
