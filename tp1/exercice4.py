from keras.datasets import mnist
from sklearn.linear_model import Perceptron

(X_train,y_train),(X_test,y_test)=mnist.load_data()

X_train = X_train.reshape(len(X_train),784)/255
X_test = X_test.reshape(len(X_test),784)/255

# SKLEARN
model = Perceptron(max_iter=100)
model.fit(X_train,y_train)

print("SKLEARN SCORE:", model.score(X_test,y_test))

# KERAS
from keras.models import Sequential
from keras.layers import Dense

model = Sequential()
model.add(Dense(64,activation='relu',input_dim=784))
model.add(Dense(10,activation='softmax'))

model.compile(loss='sparse_categorical_crossentropy',optimizer='adam',metrics=['accuracy'])
model.fit(X_train,y_train,epochs=5,verbose=0)

print("KERAS ACC:", model.evaluate(X_test,y_test,verbose=0)[1])