import numpy as np

########################   Models   ########################

def logistic(x, t):
    return [0.31*x*(1 - x/2)]

def lorenz_model(x, t):
    return [
        10 * (x[1] - x[0]),
        x[0] * (28 - x[2]) - x[1],
        x[0] * x[1] - 8 / 3 * x[2],
    ]

def MM_Kinetics(x, t):
    return [
        ((0.6 - 3 * x) / (1 + (10 * x / 3)))
    ]

def FHN_model(x, t):
    a, b, g, I = (0.8, 0.7, 1 / 25, 0.5)
    dx1 = x[0] - (x[0] ** 3) / 3 - x[1] + I
    dx2 = g * (x[0] + a - b * x[1])
    return np.array([dx1, dx2])

def linear_2D(x, t):
    return [
        -0.1 * x[0] + 2 * x[1],
        -2 * x[0] - 0.1 * x[1]
    ]

def cubic_2D(x, t):
    return [
        -0.1 * x[0] ** 3 + 2 * x[1] ** 3,
        -2 * x[0] ** 3 - 0.1 * x[1] ** 3,
    ]

def lotka_volterra(x, t):
    return [
        1.3 * x[0] - 0.9 * x[0] * x[1],
        - 1.8 * x[1] + 0.8 * x[0] * x[1],
    ]