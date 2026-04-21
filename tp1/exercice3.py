import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

# =========================================================
# DATASET
# =========================================================
X = np.arange(0, 20).reshape(-1, 1)
y = (2 * X + 1).astype(float).ravel()

# NORMALISATION (IMPORTANT pour Keras)
scaler_x = StandardScaler()
scaler_y = StandardScaler()

X_norm = scaler_x.fit_transform(X)
y_norm = scaler_y.fit_transform(y.reshape(-1, 1)).ravel()

# =========================================================
# SCIKIT-LEARN
# =========================================================
model_sk = LinearRegression()
model_sk.fit(X, y)

y_pred_sk = model_sk.predict(X)

print("MSE SKLEARN:", mean_squared_error(y, y_pred_sk))


# =========================================================
# KERAS
# =========================================================
from keras.models import Sequential
from keras.layers import Dense, Input

model = Sequential()
model.add(Input(shape=(1,)))
model.add(Dense(1, activation='linear'))

model.compile(loss='mse', optimizer='adam')

model.fit(X_norm, y_norm, epochs=1000, verbose=0)

# prédiction + inverse transform
y_pred_keras = model.predict(X_norm, verbose=0)
y_pred_keras = scaler_y.inverse_transform(y_pred_keras).ravel()

print("MSE KERAS:", mean_squared_error(y, y_pred_keras))