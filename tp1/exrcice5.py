from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.linear_model import Perceptron
from sklearn.preprocessing import StandardScaler

import numpy as np

# DATASET
X, y = make_blobs(n_samples=300, centers=3, random_state=42)

# Normalisation
scaler = StandardScaler()
X = scaler.fit_transform(X)


# 1. SCIKIT-LEARN 
mask = (y < 2)  # classification binaire

Xb = X[mask]
yb = y[mask]

model = Perceptron()
model.fit(Xb, yb)

print("SKLEARN PERCEPTRON ACC:", model.score(Xb, yb))


# 2. KMEANS 
kmeans = KMeans(n_clusters=3, n_init=10, random_state=42)
labels = kmeans.fit_predict(X)

# 3. KERAS 
from keras.models import Sequential
from keras.layers import Dense

model = Sequential()
model.add(Dense(16, activation='relu', input_dim=2))
model.add(Dense(3, activation='softmax'))

model.compile(
    loss='sparse_categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

model.fit(X, y, epochs=100, verbose=0)

print("KERAS ACC:", model.evaluate(X, y, verbose=0)[1])