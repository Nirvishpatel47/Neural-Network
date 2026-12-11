import random

architecture = [2, 5, 6]

weights = [[[random.uniform(-0.5, 0.5) for _ in range(architecture[l-1])] for _ in range(architecture[l])] for l in range(1, len(architecture))]
biases = [[random.uniform(-0.5, 0.5) for _ in range(architecture[l])] for l in range(1, len(architecture))]

def relu(x):
    return x if x > 0 else 0

def forward(inputs):
    global values
    values = [inputs[:]]
    for l in range(len(weights)):
        current = [relu(sum(w * x for w, x in zip(neuron, values[-1])) + b) for neuron, b in zip(weights[l], biases[l])]
        values.append(current)
    print(values)
    return values[-1]

forward([0.1, 0.2])

target = [1, 0, 1, 1, 0, 0]

deltas = [[(p - t) * relu(p) for p, t in zip(values[-1], target)]]
for l in range(len(weights) - 1, 0, -1):
    next_delta = [relu(a) * sum(weights[l][j][i] * deltas[0][j] for j in range(len(deltas[0]))) for i, a in enumerate(values[l])]
    deltas.insert(0, next_delta)

print(deltas)