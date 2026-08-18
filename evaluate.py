"""Evalúa y compara las predicciones de ARIMA y LSTM sobre `test_data`.

Calcula métricas (MAE, RMSE, MAPE) para ambos modelos y exporta dos CSV
para visualización de la serie de train en 2023: `plot_2023.csv` y
`plot_2023_zoom.csv` (sin el día del evento para inspección local).
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error

from preprocess import get_train_test_data
from train_arima import get_fitted_arima
from train_lstm import TIME_STEPS, create_sequences, get_trained_lstm


def evaluate_arima(arima_model, test_data):
    """Genera predicciones con el modelo ARIMA para el conjunto de test.

    Devuelve un array numpy con la predicción por cada fila de `test_data`.
    """
    predictions = arima_model.forecast(steps=len(test_data))
    return np.asarray(predictions)


def evaluate_lstm(lstm_model, scaler, train_data, test_data):
    """Genera predicciones LSTM para `test_data`.

    Para predecir la primera ventana de test se concatena la cola de `train_data`
    como contexto. Se usan las mismas transformaciones inversas del `scaler`.
    """
    # Se usa la cola de train_data como contexto para predecir el primer valor de test_data
    combined = np.concatenate([train_data['market_cap'].values, test_data['market_cap'].values]).reshape(-1, 1)
    scaled_combined = scaler.transform(combined)

    X, _ = create_sequences(scaled_combined, TIME_STEPS)
    X_test = X[-len(test_data):]
    X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

    scaled_predictions = lstm_model.predict(X_test, verbose=0)
    predictions = scaler.inverse_transform(scaled_predictions)
    return predictions.flatten()


def print_metrics(model_name, y_true, y_pred):
    """Imprime MAE, RMSE y MAPE para las predicciones dadas."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100

    print(f"\n--- {model_name} ---")
    print(f"MAE:  {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"MAPE: {mape:.2f}%")


def main():
    """Ejecuta la evaluación completa y exporta CSVs para visualización."""
    _, train_data, test_data = get_train_test_data()
    y_true = test_data['market_cap'].values

    # Ajuste/entrenamiento de modelos
    arima_model, _ = get_fitted_arima()
    lstm_model, scaler = get_trained_lstm(verbose=0)

    # Evaluación sobre test
    arima_predictions = evaluate_arima(arima_model, test_data)
    print_metrics("ARIMA(2,1,2)", y_true, arima_predictions)

    lstm_predictions = evaluate_lstm(lstm_model, scaler, train_data, test_data)
    print_metrics("LSTM", y_true, lstm_predictions)

    # Predicciones in-sample sobre train_data, donde ocurrió el evento de septiembre 2023
    arima_train_predictions = arima_model.predict(start=0, end=len(train_data) - 1)

    scaled_train = scaler.transform(train_data['market_cap'].values.reshape(-1, 1))
    X_train, _ = create_sequences(scaled_train, TIME_STEPS)
    X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
    lstm_train_predictions = scaler.inverse_transform(lstm_model.predict(X_train, verbose=0)).flatten()

    # Las predicciones LSTM solo existen a partir del día TIME_STEPS; se alinean todas las series a ese recorte
    df_train_plot = pd.DataFrame({
        'Date': train_data['date'].iloc[TIME_STEPS:].values,
        'Actual_Market_Cap': train_data['market_cap'].iloc[TIME_STEPS:].values,
        'ARIMA_Prediction': arima_train_predictions.iloc[TIME_STEPS:].values,
        'LSTM_Prediction': lstm_train_predictions,
    })

    # Filtrar el año 2023 y exportar para graficar en herramientas externas
    mask = (df_train_plot['Date'] >= '2023-01-01') & (df_train_plot['Date'] <= '2023-12-31')
    df_plot_2023 = df_train_plot[mask].round(2)

    df_plot_2023.to_csv('src/data/plot_2023.csv', index=False, sep=';', decimal=',')

    # Version "zoom" sin el dia del evento, para ver el comportamiento normal sin que el pico de escala lo aplane
    df_plot_2023_zoom = df_plot_2023[df_plot_2023['Date'] != '2023-09-21']
    df_plot_2023_zoom.to_csv('src/data/plot_2023_zoom.csv', index=False, sep=';', decimal=',')


if __name__ == '__main__':
    main()
