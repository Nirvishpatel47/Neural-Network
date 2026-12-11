w111 = w112 = w113 = w121 = w122 = w123 = w211 = w212 = w213 = 1

b11 = b12 = b13 = b21 = 0

m_w111 = m_w112 = m_w113 = m_w121 = m_w122 = m_w123 = m_w211 = m_w212 = m_w213 = 0
v_w111 = v_w112 = v_w113 = v_w121 = v_w122 = v_w123 = v_w211 = v_w212 = v_w213 = 0

m_b11 = m_b12 = m_b13 = m_b21 = 0
v_b11 = v_b12 = v_b13 = v_b21 = 0

lr = 0.001

epoch = 1000

t = 1

epsilon = 0.00000001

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


def backprop(actual: float, pred: float, z21, z11, z12, z13, x, y, t):
    global b21, b11, b12, b13
    global w211, w212, w213
    global w111, w112, w113, w121, w122, w123

    global m_w111, m_w112, m_w113
    global m_w121, m_w122, m_w123
    global m_w211, m_w212, m_w213

    global v_w111, v_w112, v_w113
    global v_w121, v_w122, v_w123
    global v_w211, v_w212, v_w213

    global m_b11, m_b12, m_b13, m_b21
    global v_b11, v_b12, v_b13, v_b21

    loss = 2 * (pred - actual)

    delta21 = loss * relu_derivative(z21)
    delta11 = delta21 * relu_derivative(z11) * w211
    delta12 = delta21 * relu_derivative(z12) * w212
    delta13 = delta21 * relu_derivative(z13) * w213

    # Momentums
    m_b21 = 0.9 * m_b21 + 0.1 * delta21

    m_w211 = 0.9 * m_w211 + 0.1 * (delta21 * Relu(z11))
    m_w212 = 0.9 * m_w212 + 0.1 * (delta21 * Relu(z12))
    m_w213 = 0.9 * m_w213 + 0.1 * (delta21 * Relu(z13))

    m_b11 = 0.9 * m_b11 + 0.1 * delta11
    m_b12 = 0.9 * m_b12 + 0.1 * delta12
    m_b13 = 0.9 * m_b13 + 0.1 * delta13

    m_w111 = 0.9 * m_w111 + 0.1 * (delta11 * x)
    m_w112 = 0.9 * m_w112 + 0.1 * (delta12 * x)
    m_w113 = 0.9 * m_w113 + 0.1 * (delta13 * x)

    m_w121 = 0.9 * m_w121 + 0.1 * (delta11 * y)
    m_w122 = 0.9 * m_w122 + 0.1 * (delta12 * y)
    m_w123 = 0.9 * m_w123 + 0.1 * (delta13 * y)

    # Velocity
    v_b21 = 0.999 * v_b21 + 0.001 * (delta21 ** 2)

    v_w211 = 0.999 * v_w211 + 0.001 * ((delta21 * Relu(z11)) ** 2)
    v_w212 = 0.999 * v_w212 + 0.001 * ((delta21 * Relu(z12)) ** 2)
    v_w213 = 0.999 * v_w213 + 0.001 * ((delta21 * Relu(z13)) ** 2)

    v_b11 = 0.999 * v_b11 + 0.001 * (delta11 ** 2)
    v_b12 = 0.999 * v_b12 + 0.001 * (delta12 ** 2)
    v_b13 = 0.999 * v_b13 + 0.001 * (delta13 ** 2)

    v_w111 = 0.999 * v_w111 + 0.001 * ((delta11 * x) ** 2)
    v_w112 = 0.999 * v_w112 + 0.001 * ((delta12 * x) ** 2)
    v_w113 = 0.999 * v_w113 + 0.001 * ((delta13 * x) ** 2)

    v_w121 = 0.999 * v_w121 + 0.001 * ((delta11 * y) ** 2)
    v_w122 = 0.999 * v_w122 + 0.001 * ((delta12 * y) ** 2)
    v_w123 = 0.999 * v_w123 + 0.001 * ((delta13 * y) ** 2)

    # Bias correction
    m_b21_hat = m_b21 / (1 - (0.9 ** t))

    m_w211_hat = m_w211 / (1 - (0.9 ** t))
    m_w212_hat = m_w212 / (1 - (0.9 ** t))
    m_w213_hat = m_w213 / (1 - (0.9 ** t))

    m_b11_hat = m_b11 / (1 - (0.9 ** t))
    m_b12_hat = m_b12 / (1 - (0.9 ** t))
    m_b13_hat = m_b13 / (1 - (0.9 ** t))

    m_w111_hat = m_w111 / (1 - (0.9 ** t))
    m_w112_hat = m_w112 / (1 - (0.9 ** t))
    m_w113_hat = m_w113 / (1 - (0.9 ** t))

    m_w121_hat = m_w121 / (1 - (0.9 ** t))
    m_w122_hat = m_w122 / (1 - (0.9 ** t))
    m_w123_hat = m_w123 / (1 - (0.9 ** t))

    v_b21_hat = v_b21 / (1 - (0.999 ** t))

    v_w211_hat = v_w211 / (1 - (0.999 ** t))
    v_w212_hat = v_w212 / (1 - (0.999 ** t))
    v_w213_hat = v_w213 / (1 - (0.999 ** t))

    v_b11_hat = v_b11 / (1 - (0.999 ** t))
    v_b12_hat = v_b12 / (1 - (0.999 ** t))
    v_b13_hat = v_b13 / (1 - (0.999 ** t))

    v_w111_hat = v_w111 / (1 - (0.999 ** t))
    v_w112_hat = v_w112 / (1 - (0.999 ** t))
    v_w113_hat = v_w113 / (1 - (0.999 ** t))

    v_w121_hat = v_w121 / (1 - (0.999 ** t))
    v_w122_hat = v_w122 / (1 - (0.999 ** t))
    v_w123_hat = v_w123 / (1 - (0.999 ** t))

    # Weight updates
    b21 = b21 - (lr * (m_b21_hat / ((v_b21_hat ** 0.5) + epsilon)))

    w211 = w211 - (lr * (m_w211_hat / ((v_w211_hat ** 0.5) + epsilon)))
    w212 = w212 - (lr * (m_w212_hat / ((v_w212_hat ** 0.5) + epsilon)))
    w213 = w213 - (lr * (m_w213_hat / ((v_w213_hat ** 0.5) + epsilon)))

    b11 = b11 - (lr * (m_b11_hat / ((v_b11_hat ** 0.5) + epsilon)))
    b12 = b12 - (lr * (m_b12_hat / ((v_b12_hat ** 0.5) + epsilon)))
    b13 = b13 - (lr * (m_b13_hat / ((v_b13_hat ** 0.5) + epsilon)))

    w111 = w111 - (lr * (m_w111_hat / ((v_w111_hat ** 0.5) + epsilon)))
    w121 = w121 - (lr * (m_w121_hat / ((v_w121_hat ** 0.5) + epsilon)))

    w112 = w112 - (lr * (m_w112_hat / ((v_w112_hat ** 0.5) + epsilon)))
    w122 = w122 - (lr * (m_w122_hat / ((v_w122_hat ** 0.5) + epsilon)))

    w113 = w113 - (lr * (m_w113_hat / ((v_w113_hat ** 0.5) + epsilon)))
    w123 = w123 - (lr * (m_w123_hat / ((v_w123_hat ** 0.5) + epsilon)))

    return True


def test():
    global t
    x = [1, 2, 3, 4, 5, 6, 7]
    y = [1, 2, 3, 4, 5, 6, 7]
    z = [1, 4, 6, 8, 10, 12, 14]

    for i in range(epoch):
        for x_, y_, z_ in zip(x, y, z):
            op, z21, z11, z12, z13 = feedforward(x_, y_)
            backprop(z_, op, z21, z11, z12, z13, x_, y_, t)
            t += 1

    print(feedforward(2, 2)[0])
    print(feedforward(4, 4)[0])
    print(feedforward(70, 70)[0])

test()