w111 = w112 = w113 = w121 = w122 = w123 = w211 = w212 = w213 = 1

b11 = b12 = b13 = b21 = 0

lr = 0.001

epoch = 10

def Relu(x: float) -> float:
    return max(0, x)

def relu_derivative(x: float) -> float:
    return 1 if x > 0 else 0

def feedforward(x: float, y: float) -> tuple:
    z11 = x * w111 + y * w121 + b11
    h11 = Relu(z11)
    z12 = x * w112 + y * w122 + b12
    h12 = Relu(z12)
    z13 = x * w113 + y * w123 + b13
    h13 = Relu(z13)
    z21 = h11 * w211 + h12 * w212 + h13 * w213 + b21
    h21 = Relu(z21)

    return h21, z21, z11, z12, z13

def backprop(actual: float, pred: float, z21, z11, z12, z13, x, y):
    global b21, b11, b12, b13
    global w211, w212, w213
    global w111, w112, w113, w121, w122, w123

    loss = 2 * (pred - actual)

    delta21 = loss * relu_derivative(z21)
    delta11 = delta21 * relu_derivative(z11) * w211
    delta12 = delta21 * relu_derivative(z12) * w212
    delta13 = delta21 * relu_derivative(z13) * w213

    b21 = b21 - (lr * delta21)
    w211 = w211 - (lr * delta21 * Relu(z11))
    w212 = w212 - (lr * delta21 * Relu(z12))
    w213 = w213 - (lr * delta21 * Relu(z13))

    b11 = b11 - (lr * delta11)
    b12 = b12 - (lr * delta12)
    b13 = b13 - (lr * delta13)

    w111 = w111 - (lr * delta11 * x)
    w121 = w121 - (lr * delta11 * y)
    w112 = w112 - (lr * delta12 * x)
    w122 = w122 - (lr * delta12 * y)
    w113 = w113 - (lr * delta13 * x)
    w123 = w123 - (lr * delta13 * y)

    return True

def test():
    x = [1, 2, 3, 4, 5, 6, 7]
    y = [1, 2, 3, 4, 5, 6, 7]
    z = [1, 4, 6, 8, 10, 12, 14]

    for i in range(epoch):
        for x_, y_, z_ in zip(x, y, z):
            op, z21, z11, z12, z13 = feedforward(x_, y_)
            backprop(z_, op, z21, z11, z12, z13, x_, y_)

    print(feedforward(2, 2)[0])
    print(feedforward(4, 4)[0])
    print(feedforward(70, 70)[0])

test()