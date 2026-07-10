import numpy as np

class MyPerceptron:
    
    def __init__(self, learning_rate=0.1, n_iterations=1000):

        self.lr = learning_rate
        self.epochs = n_iterations
        self.weights = None
        self.bias = None

    def fit(self, X, y):

        self.weights = np.zeros(X.shape[1])
        self.bias = 0

        for epoch in range(self.epochs):

            for i in range(X.shape[0]):

                y_pred = self.activation_function(np.dot(self.weights, X[i]) + self.bias)
                #                                       (1,5)vector  (5,1)vector

                error = y[i] - y_pred
                #      [0, 1]  [0, 1]?? 

                self.weights = self.weights + self.lr * error * X[i]
                ##        [w1,w1,w3,w4,w5](vector)          [x1,x2,](vector)
                ##                                               (scalar)
                self.bias = self.bias + self.lr * error

        print("Training Complete")

        print(self.weights)
        print(self.bias)

    def activation_function(self, activation):

        if activation >= 0:
            return 1
        else:
            return 0

    def predict(self, X):

        y_pred = [] 

        for i in range(X.shape[0]):

            y_pred.append(self.activation_function(np.dot(self.weights, X[i]) + self.bias))

        return np.array(y_pred)

    

    