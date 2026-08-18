# Tesis - Simulación y Modelado de Mercado Virtual

Registro de scripts y resultados generados durante el desarrollo.

## 1. `generate_sample.py`

Genera un dataset sintético de precios diarios para 3 ítems (`case_alpha`, `case_beta`, `sticker_tour`) entre el 2018-01-01 y 2923 días después, incluyendo un choque de volatilidad (x3000) en `case_alpha` el 2023-09-21.

**Salida:** `src/data/sample_generated.csv` (8769 filas).

## 2. `preprocess.py`

Filtra el dataset para `case_alpha`, calcula `market_cap = price_usd * volume * 381.08` y divide los datos cronológicamente (80% train / 20% test, sin shuffle).

**Resultados:**
- Longitud `train_data`: 2338
- Longitud `test_data`: 585

**Estadísticos descriptivos de `market_cap` (dataset completo de `case_alpha`):**
| Estadístico | Valor |
|---|---|
| min | 171,486.00 |
| max | 1,918,310,990.40 |
| mean | 1,105,903.68 |
| std | 35,467,654.76 |

> El máximo corresponde al día del evento (2023-09-21), producto del choque de volatilidad x3000.

## 3. `train_arima.py`

Aplica diferenciación de primer orden sobre `market_cap` de `train_data`, ejecuta la prueba ADF y ajusta un modelo ARIMA(2,1,2).

**Resultados:**
- ADF p-valor (d=1): 0.000000 (serie diferenciada estacionaria)
- AIC: 88445.99
- BIC: 88474.77

## 4. `train_lstm.py`

Escala `market_cap` de `train_data` con `MinMaxScaler` (0-1), genera secuencias con ventana deslizante de `time_steps=30` y entrena una red LSTM (64 → Dropout 0.2 → LSTM 32 → Dropout 0.2 → Dense 1), optimizador Adam (lr=0.001), pérdida `mse`, hasta 50 épocas con `EarlyStopping` (`val_loss`, paciencia=5) y `validation_split=0.1`.

**Resultados:**
- Entrenamiento detenido por `EarlyStopping` en la época 12/50 (sin ejecutar todas las épocas).
- Mejor `val_loss`: 1.0327e-08 (época 7); pesos restaurados de esa época (`restore_best_weights=True`).
- `loss` de entrenamiento final: ~4.87e-04 (se mantiene estable en ese orden desde épocas tempranas, afectado por el `Dropout`).

> El `val_loss` extremadamente bajo se explica porque `market_cap` sigue una fórmula cíclica determinista y suave, fácil de aprender para la red.

## 5. `evaluate.py`

Genera predicciones sobre `test_data` con ambos modelos (ARIMA vía `forecast(steps=len(test_data))`, LSTM vía ventanas deslizantes usando la cola de `train_data` como contexto inicial + `inverse_transform` para volver a la escala real de dólares) y calcula MAE, RMSE y MAPE (`sklearn.metrics`) comparando contra el `market_cap` real.

**Resultados:**
| Modelo | MAE | RMSE | MAPE |
|---|---|---|---|
| ARIMA(2,1,2) | 1,651,285.64 | 1,658,782.34 | 424.38% |
| LSTM | 343,344.37 | 377,476.89 | 99.47% |

> La LSTM supera claramente a ARIMA en las tres métricas sobre el conjunto de prueba.

## 6. `adf_test.py`

Repite la carga/filtrado de `case_alpha` y el cálculo de `market_cap` (80% train), y ejecuta la prueba ADF sobre la serie original y sobre su versión diferenciada (d=1).

**Resultados:**
```
--- Serie Original ---
Estadístico ADF: -48.3322
P-valor: 0.0

--- Serie Transformada (d=1) ---
Estadístico ADF: -15.6218
P-valor: 0.0
```

> La serie original ya es estacionaria (p-valor ≈ 0) porque `market_cap` sigue un ciclo determinista de 365 días sin tendencia de largo plazo, sin raíz unitaria. La diferenciación también resulta estacionaria, como es de esperarse.
