import numpy as np

# Sigmoid function
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Logistic Regression class
class LogisticRegressionScratch:
    def __init__(self, learning_rate=0.01, iterations=1000):
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        # number of samples and features
        n_samples, n_features = X.shape

        # initialize parameters
        self.weights = np.zeros(n_features)
        self.bias = 0

        # gradient descent
        for _ in range(self.iterations):
            # linear model
            linear_model = np.dot(X, self.weights) + self.bias
            # apply sigmoid
            y_predicted = sigmoid(linear_model)

            # gradients
            dw = (1 / n_samples) * np.dot(X.T, (y_predicted - y))
            db = (1 / n_samples) * np.sum(y_predicted - y)

            # update parameters
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

    def predict(self, X):
        linear_model = np.dot(X, self.weights) + self.bias
        y_predicted = sigmoid(linear_model)
        return [1 if i > 0.5 else 0 for i in y_predicted]


# ---------------- Example Usage ----------------

# Fake dataset (age, cholesterol) -> heart disease (0/1)
X = np.array([[25, 200],
              [35, 250],
              [45, 240],
              [50, 300],
              [60, 280]])
y = np.array([0, 0, 1, 1, 1])   # target labels

# Train model
model = LogisticRegressionScratch(learning_rate=0.01, iterations=1000)
model.fit(X, y)

# Predictions
predictions = model.predict(X)
print("Predictions:", predictions)
