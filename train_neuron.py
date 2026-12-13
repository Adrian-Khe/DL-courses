import numpy as np


def train_neuron(
    features: np.ndarray,
    labels: np.ndarray,
    initial_weights: np.ndarray,
    initial_bias: float,
    learning_rate: float,
    epochs: int,
) -> tuple[np.ndarray, float, list[float]]:
    weights = initial_weights.copy()
    bias = initial_bias
    mse_values: list[float] = []

    for _ in range(epochs):
        predictions = features @ weights + bias
        errors = predictions - labels
        mse_values.append(float(np.mean(errors ** 2)))

        m = len(labels)
        grad_w = (2.0 / m) * features.T @ errors
        grad_b = (2.0 / m) * float(np.sum(errors))

        weights -= learning_rate * grad_w
        bias -= learning_rate * grad_b

    return weights, bias, mse_values
