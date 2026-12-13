import random, math

from Datasets import Dataset

class Neural_Network:
    def __init__(self, architecture, optimizer: str, activation_function="sigmoid", learning_rate=0.01):
        self.architecture = architecture
        self.optimizer = optimizer
        self.lr = learning_rate
        self.activation = activation_function
        self.weights = [[[random.uniform(-0.5, 0.5) for _ in range(architecture[l-1])] for _ in range(architecture[l])] for l in range(1, len(architecture))]
        self.biases = [[random.uniform(-0.5, 0.5) for _ in range(architecture[l])] for l in range(1, len(architecture))]
        if optimizer == "Adam":
            self.m_weights = [[[random.uniform(-0.5, 0.5) for _ in range(architecture[l-1])] for _ in range(architecture[l])] for l in range(1, len(architecture))]
            self.v_weights = [[[random.uniform(-0.5, 0.5) for _ in range(architecture[l-1])] for _ in range(architecture[l])] for l in range(1, len(architecture))]
            self.m_biases = [[random.uniform(-0.5, 0.5) for _ in range(architecture[l])] for l in range(1, len(architecture))]
            self.m_biases = [[random.uniform(-0.5, 0.5) for _ in range(architecture[l])] for l in range(1, len(architecture))]

    # Activation functions
    def activate(self, x):
        if self.activation == "sigmoid": return 1 / (1 + math.exp(-max(-500, min(500, x))))
        if self.activation == "tanh": return math.tanh(x)
        if self.activation == "relu": return max(0, x)
        if self.activation == "leaky_relu": return x if x > 0 else 0.01 * x
        if self.activation == "linear": return x
        raise ValueError("Unknown activation function")

    def derivative(self, x):
        if self.activation == "sigmoid": return x * (1 - x)
        if self.activation == "tanh": return 1 - x ** 2
        if self.activation == "relu": return 1.0 if x > 0 else 0.0
        if self.activation == "leaky_relu": return 1.0 if x > 0 else 0.01
        if self.activation == "linear": return 1.0

    # Forward propagation
    def forward(self, inputs):
        self.values = [inputs[:]]
        for l in range(len(self.weights)):
            current = [self.activate(sum(w * x for w, x in zip(neuron, self.values[-1])) + b) for neuron, b in zip(self.weights[l], self.biases[l])]
            self.values.append(current)
        return self.values[-1]

    # Mean squared error
    def loss(self, prediction, target):
        return sum((p - t) ** 2 for p, t in zip(prediction, target)) / len(target)

    # Backpropagation and gradient descent
    def backward(self, target):
        deltas = [[(p - t) * self.derivative(p) for p, t in zip(self.values[-1], target)]]
        for l in range(len(self.weights) - 1, 0, -1):
            next_delta = [self.derivative(a) * sum(self.weights[l][j][i] * deltas[0][j] for j in range(len(deltas[0]))) for i, a in enumerate(self.values[l])]
            deltas.insert(0, next_delta)
        for l in range(len(self.weights)):
            for j in range(len(self.weights[l])):
                for k in range(len(self.weights[l][j])):
                    self.weights[l][j][k] -= self.lr * deltas[l][j] * self.values[l][k]
                self.biases[l][j] -= self.lr * deltas[l][j]

    # Train on one sample
    def train(self, inputs, target):
        prediction = self.forward(inputs)
        error = self.loss(prediction, target)
        self.backward(target)
        return error

    # Train on complete dataset
    def fit(self, X, Y, epochs=1000, shuffle=True):
        for epoch in range(epochs):
            indices = list(range(len(X)))
            if shuffle: random.shuffle(indices)
            total_loss = 0
            for i in indices:
                total_loss += self.train(X[i], Y[i])
            if (epoch + 1) % 1 == 0: print(f"Epoch {epoch+1} | Loss: {total_loss / len(X):.6f}")

    # Predict
    def predict(self, inputs):
        return self.forward(inputs)


# Example
nn = Neural_Network([10, 64, 32, 16, 1], activation_function="tanh", learning_rate=0.1)

data = Dataset("diabetes")

X = data.x
Y = data.y

data.info()
data.describe()

nn.fit(X, Y, epochs=100)

print(X[1], "-> ", nn.predict(X[1]))
print(X[2], "-> ", nn.predict(X[2]))
print(X[3], "-> ", nn.predict(X[3]))