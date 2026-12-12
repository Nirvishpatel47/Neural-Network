import random

random.seed(42)

w111 = random.uniform(0.1, 1.0)
w112 = random.uniform(0.1, 1.0)
w121 = random.uniform(0.1, 1.0)
w122 = random.uniform(0.1, 1.0)
w211 = random.uniform(0.1, 1.0)
w212 = random.uniform(0.1, 1.0)

b11 = b12 = b21 = 0

Prev_w111 = Prev_w112 = Prev_w121 = Prev_w122 = Prev_w211 = Prev_w212 = 0

Prev_b11 = Prev_b12 = Prev_b21 = 0

lr = 0.0001

epoch = 20000

lam = 10

i_w111 = i_w112 = i_w121 = i_w122 = i_w211 = i_w212 = 0

i_b11 = i_b12 = i_b21 = 0

task_a = True


def Relu(x: float) -> float:
    return max(0.01 * x, x)


def relu_derivative(x: float) -> float:
    return 1 if x > 0 else 0.01


def feedforward(x: float, y: float) -> tuple:

    z11 = x * w111 + y * w121 + b11
    h11 = Relu(z11)

    z12 = x * w112 + y * w122 + b12
    h12 = Relu(z12)

    z21 = h11 * w211 + h12 * w212 + b21
    h21 = z21

    return h21, z21, z11, z12


def calculate_importance(x_data, y_data):

    global i_w111, i_w112, i_w121, i_w122, i_w211, i_w212
    global i_b11, i_b12, i_b21

    for x, y in zip(x_data, y_data):
        pred, z21, z11, z12 = feedforward(x, y)

        d11 = relu_derivative(z11) * w211
        d12 = relu_derivative(z12) * w212

        i_w111 += (d11 * x) ** 2
        i_w112 += (d12 * x) ** 2
        i_w121 += (d11 * y) ** 2
        i_w122 += (d12 * y) ** 2

        i_w211 += Relu(z11) ** 2
        i_w212 += Relu(z12) ** 2

        i_b11 += d11 ** 2
        i_b12 += d12 ** 2
        i_b21 += 1

    n = len(x_data)

    i_w111 /= n
    i_w112 /= n
    i_w121 /= n
    i_w122 /= n

    i_w211 /= n
    i_w212 /= n

    i_b11 /= n
    i_b12 /= n
    i_b21 /= n


def backprop(actual: float, pred: float, z21, z11, z12, x, y):

    global b21, b11, b12
    global w211, w212
    global w111, w112, w121, w122

    loss = 2 * (pred - actual)

    delta21 = loss

    delta11 = delta21 * relu_derivative(z11) * w211
    delta12 = delta21 * relu_derivative(z12) * w212

    g_b21 = delta21
    g_w211 = delta21 * Relu(z11)
    g_w212 = delta21 * Relu(z12)

    g_b11 = delta11
    g_b12 = delta12

    g_w111 = delta11 * x
    g_w121 = delta11 * y
    g_w112 = delta12 * x
    g_w122 = delta12 * y

    # EWC gradient penalty (Task B only)
    if not task_a:
        g_b21 += lam * i_b21 * (b21 - Prev_b21)

        g_w211 += lam * i_w211 * (w211 - Prev_w211)
        g_w212 += lam * i_w212 * (w212 - Prev_w212)

        g_b11 += lam * i_b11 * (b11 - Prev_b11)
        g_b12 += lam * i_b12 * (b12 - Prev_b12)

        g_w111 += lam * i_w111 * (w111 - Prev_w111)
        g_w121 += lam * i_w121 * (w121 - Prev_w121)
        g_w112 += lam * i_w112 * (w112 - Prev_w112)
        g_w122 += lam * i_w122 * (w122 - Prev_w122)

    # Normal gradient descent (both tasks)
    b21 -= lr * g_b21

    w211 -= lr * g_w211
    w212 -= lr * g_w212

    b11 -= lr * g_b11
    b12 -= lr * g_b12

    w111 -= lr * g_w111
    w121 -= lr * g_w121
    w112 -= lr * g_w112
    w122 -= lr * g_w122

    return True


def test():

    global Prev_w111, Prev_w112, Prev_w121, Prev_w122, Prev_w211, Prev_w212
    global Prev_b11, Prev_b12, Prev_b21
    global task_a

    x = [1, 2, 3, 4, 5, 6, 7]
    y = [1, 2, 3, 4, 5, 6, 7]
    z = [2, 4, 6, 8, 10, 12, 14]

    for i in range(epoch):
        for x_, y_, z_ in zip(x, y, z):
            op, z21, z11, z12 = feedforward(x_, y_)
            backprop(z_, op, z21, z11, z12, x_, y_)

    print("After Task A:")
    print("Input (2,2):", feedforward(2, 2)[0])
    print("Input (4,4):", feedforward(4, 4)[0])
    print("Input (7,7):", feedforward(7, 7)[0])

    calculate_importance(x, y)

    Prev_w111, Prev_w112 = w111, w112
    Prev_w121, Prev_w122 = w121, w122
    Prev_w211, Prev_w212 = w211, w212
    Prev_b11, Prev_b12, Prev_b21 = b11, b12, b21

    x_new = [1, 2, 3, 4, 5, 6, 7, 2, 3, 4, 5, 6, 7, 8]
    y_new = [2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7]
    z_new = [2 * x_ + y_ for x_, y_ in zip(x_new, y_new)]

    task_a = False

    print("Importance:")
    print(i_w111, i_w112, i_w121, i_w122)
    print(i_w211, i_w212)
    print(i_b11, i_b12, i_b21)

    print("Weights:", w111, w112, w121, w122, w211, w212)
    print("Biases:", b11, b12, b21)

    print("\nBefore Task B:")
    print("Old data prediction:", feedforward(2, 2)[0])

    for i in range(epoch):
        for x_, y_, z_ in zip(x_new, y_new, z_new):
            op, z21, z11, z12 = feedforward(x_, y_)
            backprop(z_, op, z21, z11, z12, x_, y_)

    print("\nAfter Task B:")
    print("Old data prediction:", feedforward(2, 2)[0])
    print("New data prediction:", feedforward(3, 6)[0])


test()