import math

class Activation:
    def __init__(self, activation="linear", alpha=0.01):
        self.activation = activation
        self.alpha = alpha

    def activate(self, x):
        if self.activation == "sigmoid":
            return 1 / (1 + math.exp(-max(-500, min(500, x))))
        
        if self.activation == "tanh":
            return math.tanh(x)
        
        if self.activation == "relu":
            return max(0, x)
        
        if self.activation == "leaky_relu":
            return x if x > 0 else self.alpha * x
        
        if self.activation == "elu":
            return x if x > 0 else self.alpha * (math.exp(max(-500, min(500, x))) - 1)
        
        if self.activation == "swish":
            s = 1 / (1 + math.exp(-max(-500, min(500, x))))
            return x * s
        
        if self.activation == "softplus":
            return math.log1p(math.exp(max(-500, min(500, x))))
        
        if self.activation == "linear":
            return x
        
        raise ValueError("Unknown activation function")

    def derivative(self, x):
        if self.activation == "sigmoid":
            return x * (1 - x)
        
        if self.activation == "tanh":
            return 1 - x ** 2
        
        if self.activation == "relu":
            return 1.0 if x > 0 else 0.0
        
        if self.activation == "leaky_relu":
            return 1.0 if x > 0 else self.alpha
        
        if self.activation == "elu":
            return 1.0 if x > 0 else x + self.alpha
        
        if self.activation == "swish":
            s = 1 / (1 + math.exp(-max(-500, min(500, x))))
            return s + x * s * (1 - s)
        
        if self.activation == "softplus":
            return 1 / (1 + math.exp(-max(-500, min(500, x))))
        
        if self.activation == "linear":
            return 1.0
        
        raise ValueError("Unknown activation function")