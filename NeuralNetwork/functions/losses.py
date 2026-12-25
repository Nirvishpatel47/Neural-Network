import math

class Loss:
    def __init__(self, loss="mse", delta=1.0):
        self.loss = loss
        self.delta = delta

    def compute(self, y_true, y_pred):
        d = y_pred - y_true

        if self.loss == "mse":
            return 0.5 * d * d
        
        if self.loss == "mae":
            return abs(d)
        
        if self.loss == "huber":
            ad = abs(d)
            return 0.5 * d * d if ad <= self.delta else self.delta * (ad - 0.5 * self.delta)
        
        if self.loss == "bce":
            p = max(1e-12, min(1.0 - 1e-12, y_pred))
            return -(y_true * math.log(p) + (1.0 - y_true) * math.log(1.0 - p))
        
        if self.loss == "hinge":
            return max(0.0, 1.0 - y_true * y_pred)
        
        raise ValueError(f"Unknown loss function: {self.loss}")

    def derivative(self, y_true, y_pred):
        d = y_pred - y_true

        if self.loss == "mse":
            return d
        
        if self.loss == "mae":
            return 0.0 if d == 0 else (1.0 if d > 0 else -1.0)
        
        if self.loss == "huber":
            return d if abs(d) <= self.delta else (self.delta if d > 0 else -self.delta)
        
        if self.loss == "bce":
            p = max(1e-12, min(1.0 - 1e-12, y_pred))
            return (p - y_true) / (p * (1.0 - p))
        
        if self.loss == "hinge":
            return -y_true if y_true * y_pred < 1.0 else 0.0
        
        raise ValueError(f"Unknown loss function: {self.loss}")
