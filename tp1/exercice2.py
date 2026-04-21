from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Perceptron

import numpy as np

# DATASET
iris = load_iris()

X = iris.data[:, 2:4]   # pétales (longueur, largeur)
y = (iris.target == 0).astype(int)  # 1 = setosa, 0 = autres

# split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 1. SCIKIT-LEARN
m1 = Perceptron(max_iter=1000)
m1.fit(X_train, y_train)

print("SKLEARN ACC:", m1.score(X_test, y_test))


# 2. KERAS 
from keras.models import Sequential
from keras.layers import Dense, Input
from keras.optimizers import Adam

m2 = Sequential()
m2.add(Input(shape=(2,)))
m2.add(Dense(4, activation='relu'))
m2.add(Dense(1, activation='sigmoid'))

m2.compile(
    loss='binary_crossentropy',
    optimizer=Adam(learning_rate=0.01),
    metrics=['accuracy']
)

m2.fit(X_train, y_train, epochs=200, verbose=0)

loss, acc = m2.evaluate(X_test, y_test, verbose=0)

print("KERAS ACC:", acc)