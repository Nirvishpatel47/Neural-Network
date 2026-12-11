
w111 = w112 = w121 = w122 = w211 = w212 = 1

b11 = b12 = b21 = 0

Prev_w111 = Prev_w112 = Prev_w121 = Prev_w122 = Prev_w211 = Prev_w212 = 1

Prev_b11 = Prev_b12 = Prev_b21 = 0

lr = 0.01

epoch = 10000

lam = 1


def Relu(x: float) -> float:
    return max(0, x)


def relu_derivative(x: float) -> float:
    return 1 if x > 0 else 0


def feedforward(x: float, y: float) -> tuple:

    z11 = x * w111 + y * w121 + b11
    h11 = Relu(z11)

    z12 = x * w112 + y * w122 + b12
    h12 = Relu(z12)

    z21 = h11 * w211 + h12 * w212 + b21
    h21 = z21

    return h21, z21, z11, z12


def backprop(actual: float, pred: float, z21, z11, z12, x, y):

    global b21, b11, b12
    global w211, w212
    global w111, w112, w121, w122

    loss = 2 * (pred - actual)

    delta21 = loss * relu_derivative(z21)

    delta11 = delta21 * relu_derivative(z11) * w211
    delta12 = delta21 * relu_derivative(z12) * w212

    ib21 = delta21 ** 2
    b21 = -lr * (delta21 + (lam * ib21 * (b21 - Prev_b12)))

    i_w211 = (delta21 * Relu(z11)) ** 2
    w211 = w211 - (lr * (delta21 * Relu(z11) + lam * i_w211 * (w211 - Prev_w211)))

    i_w212 = (delta21 * Relu(z12)) ** 2
    w212 = w212 - (lr * (delta21 * Relu(z12) + lam * i_w212 * (w212 - Prev_w212)))

    i_b11 = delta11 ** 2
    b11 = b11 - (lr * (delta11 + lam * i_b11 * (b11 - Prev_b11)))

    i_b12 = delta12 ** 2
    b12 = b12 - (lr * (delta12 + lam * i_b12 * (b12 - Prev_b12)))

    i_w111 = (delta11 * x) ** 2
    w111 = w111 - (lr * (delta11 * x + lam * i_w111 * (w111 - Prev_w111)))

    i_w121 = (delta11 * y) ** 2
    w121 = w121 - (lr * (delta11 * y + lam * i_w121 * (w121 - Prev_w121)))

    i_w112 = (delta12 * x) ** 2
    w112 = w112 - (lr * (delta12 * x + lam * i_w112 * (w112 - Prev_w112)))

    i_w122 = (delta12 * y) ** 2
    w122 = w122 - (lr * (delta12 * y + lam * i_w122 * (w122 - Prev_w122)))

    return True


def test():

    global Prev_w111, Prev_w112, Prev_w121, Prev_w122, Prev_w211, Prev_w212
    global Prev_b11, Prev_b12, Prev_b21

    x = [1, 2, 3, 4, 5, 6, 7]
    y = [1, 2, 3, 4, 5, 6, 7]
    z = [1, 4, 6, 8, 10, 12, 14]

    for i in range(epoch):
        for x_, y_, z_ in zip(x, y, z):
            op, z21, z11, z12 = feedforward(x_, y_)
            backprop(z_, op, z21, z11, z12, x_, y_)

    print("After Task A:")
    print(feedforward(2, 2)[0])
    print(feedforward(4, 4)[0])
    print(feedforward(70, 70)[0])

    Prev_w111, Prev_w112 = w111, w112
    Prev_w121, Prev_w122 = w121, w122
    Prev_w211, Prev_w212 = w211, w212

    Prev_b11, Prev_b12, Prev_b21 = b11, b12, b21

    x_new = [1, 2, 3, 4, 5, 6, 7]
    y_new = [2, 4, 6, 8, 10, 12, 14]
    z_new = [3, 6, 9, 12, 15, 18, 21]

    print("\nBefore Task B:")
    print("Old data prediction:", feedforward(2, 2)[0])

    for i in range(epoch):
        for x_, y_, z_ in zip(x_new, y_new, z_new):
            op, z21, z11, z12 = feedforward(x_, y_)
            backprop(z_, op, z21, z11, z12, x_, y_)

    print("\nAfter Task B:")
    print("Old data prediction:", feedforward(2, 2)[0])
    print("New data prediction:", feedforward(3, 3)[0])


test()