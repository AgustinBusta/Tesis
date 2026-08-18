"""Entrena un modelo ARIMA sobre la serie `market_cap` de `train_data`.

Este módulo ajusta un ARIMA con orden definido en `ARIMA_ORDER`, imprime
estadísticos del ajuste (AIC/BIC) y realiza una prueba ADF sobre la serie
diferenciada para comprobar estacionariedad.
"""

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller

from preprocess import get_train_test_data

# Orden (p,d,q) usado por ARIMA. Ajustar según diagnóstico de ACF/PACF.
ARIMA_ORDER = (2, 1, 2)


def get_fitted_arima():
    """Ajusta un modelo ARIMA sobre la serie de entrenamiento.

    Retorna el modelo ajustado y la serie usada para el ajuste.
    """
    _, train_data, _ = get_train_test_data()
    series = train_data['market_cap']

    model = ARIMA(series, order=ARIMA_ORDER)
    fitted_model = model.fit()

    return fitted_model, series


def main():
    fitted_model, series = get_fitted_arima()

    # Diferenciación de primer orden para evaluar estacionariedad
    diff_series = series.diff().dropna()
    adf_result = adfuller(diff_series)
    print(f"ADF p-valor (d=1): {adf_result[1]:.6f}")

    print(f"AIC: {fitted_model.aic:.2f}")
    print(f"BIC: {fitted_model.bic:.2f}")


if __name__ == '__main__':
    main()
