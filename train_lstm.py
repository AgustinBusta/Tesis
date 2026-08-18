"""Entrena una red LSTM para predecir `market_cap` a partir de ventanas temporales.

El flujo principal es:
1. Cargar datos preprocesados usando `preprocess.get_train_test_data()`.
2. Normalizar la serie con `MinMaxScaler`.
3. Construir y entrenar una red LSTM con early stopping.
4. Guardar la curva de aprendizaje en `src/data/learning_curve.csv`.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

from preprocess import get_train_test_data

# Número de pasos de tiempo que la red observará para predecir el siguiente valor
TIME_STEPS = 30
# Épocas máximas de entrenamiento
EPOCHS = 50
# Paciencia para early stopping (número de épocas sin mejora)
PATIENCE = 5
# Fracción del conjunto de entrenamiento usada para validación durante fit()
VALIDATION_SPLIT = 0.1
# Tasa de aprendizaje del optimizador Adam
LEARNING_RATE = 0.001


def create_sequences(data, time_steps):
    """Convierte un array 1D normalizado en ventanas deslizantes (X, y).

    X tendrá forma (n_samples, time_steps, 1) tras el reshape requerido por Keras.
    y es el valor objetivo inmediatamente posterior a cada ventana.
    """
    X, y = [], []
    for i in range(len(data) - time_steps):
        X.append(data[i:i + time_steps])
        y.append(data[i + time_steps])
    return np.array(X), np.array(y)


def build_model(time_steps):
    """Construye y compila el modelo LSTM.

    Arquitectura simple de dos capas LSTM con Dropout y una salida densa.
    La función de pérdida usada es MSE, adecuada para regresión continua.
    """
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(time_steps, 1)),
        Dropout(0.2),
        LSTM(32, return_sequences=False),
        Dropout(0.2),
        Dense(1),
    ])
    model.compile(optimizer=Adam(learning_rate=LEARNING_RATE), loss='mse')
    return model


def get_trained_lstm(verbose=1):
    """Entrena el modelo LSTM sobre `market_cap` del conjunto de entrenamiento.

    Retorna el `model` entrenado y el `scaler` usado para normalizar los datos.
    """
    _, train_data, _ = get_train_test_data()
    values = train_data['market_cap'].values.reshape(-1, 1)

    # Normalizar la serie entre 0 y 1
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_values = scaler.fit_transform(values)

    # Crear secuencias X,y para alimentar la LSTM
    X, y = create_sequences(scaled_values, TIME_STEPS)
    X = X.reshape(X.shape[0], X.shape[1], 1)

    model = build_model(TIME_STEPS)
    if verbose:
        model.summary()

    early_stopping = EarlyStopping(monitor='val_loss', patience=PATIENCE, restore_best_weights=True)

    history = model.fit(
        X, y,
        epochs=EPOCHS,
        validation_split=VALIDATION_SPLIT,
        callbacks=[early_stopping],
        verbose=verbose,
    )

    # Guardar curva de aprendizaje para análisis posterior
    df_history = pd.DataFrame({
        'Epoch': np.arange(1, len(history.history['loss']) + 1),
        'Training_Loss': history.history['loss'],
        'Validation_Loss': history.history['val_loss'],
    })
    df_history.to_csv('src/data/learning_curve.csv', index=False, float_format='%.10f')

    return model, scaler


def main():
    get_trained_lstm()


if __name__ == '__main__':
    main()
