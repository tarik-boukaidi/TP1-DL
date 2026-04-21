import numpy as np

# DATASET
X = np.array([[0,0],[0,1],[1,0],[1,1]])
y_and = np.array([0,0,0,1])
y_or  = np.array([0,1,1,1])


# 1. FROM SCRATCH
class Perceptron:
    def __init__(self, lr=0.1, epochs=20):
        self.w = np.zeros(2)
        self.b = 0
        self.lr = lr
        self.epochs = epochs

    def step(self, x):
        return 1 if x >= 0 else 0

    def fit(self, X, y):
        for _ in range(self.epochs):
            for i in range(len(X)):
                z = np.dot(X[i], self.w) + self.b
                pred = self.step(z)
                error = y[i] - pred

                self.w += self.lr * error * X[i]
                self.b += self.lr * error

    def predict(self, X):
        return [self.step(np.dot(x, self.w) + self.b) for x in X]


p = Perceptron()
p.fit(X, y_and)
print("FROM SCRATCH AND:", p.predict(X))


# 2. SCIKIT-LEARN
from sklearn.linear_model import Perceptron

model = Perceptron(max_iter=1000)
model.fit(X, y_and)

print("SKLEARN AND:", model.predict(X))



# 3. KERAS (CORRIGÉ STABLE)

from keras.models import Sequential
from keras.layers import Dense, Input

model = Sequential()
model.add(Input(shape=(2,)))
model.add(Dense(1, activation='sigmoid'))

model.compile(
    loss='binary_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

model.fit(X, y_and, epochs=500, verbose=0)

print("KERAS AND:", (model.predict(X) > 0.5).astype(int).reshape(-1))