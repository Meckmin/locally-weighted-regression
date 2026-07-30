import numpy as np
from typing import List, Optional

class LogisticRegression:
    def __init__(self, alpha: float = 0.01) -> None:
        self.cost_history: List[float] = []
        self.alpha: float = alpha
        self.X_train: Optional[np.ndarray] = None
        self.y_train: Optional[np.ndarray] = None
        self.theta: Optional[np.ndarray] = None
        self.iterations: int = 1000

    def _add_bias_column(self, X: np.ndarray) -> np.ndarray:
        bias_column = np.ones([X.shape[0], 1])
        X_new = np.hstack([bias_column, X])
        return X_new

    def _sigmoid(self, z: np.ndarray) -> np.ndarray:
        z_clipped = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z_clipped))

    def compute_cost(self, X_biased: np.ndarray, y: np.ndarray) -> float:
        z = X_biased @ self.theta
        y_hat = self._sigmoid(z)
        y_hat_clipped = np.clip(y_hat, 1e-15, 1 - 1e-15)
        cost = -(y.transpose() @ np.log(y_hat_clipped) + (1 - y).transpose() @ np.log(1 - y_hat_clipped)) / X_biased.shape[0]
        return cost.item()

    def fit(self, X: np.ndarray, y: np.ndarray, iterations: Optional[int] = None) -> 'LogisticRegression':
        self.cost_history = []
        self.X_train = X
        self.y_train = y

        X_biased = self._add_bias_column(X)
        self.theta = np.zeros((X_biased.shape[1], 1))

        cost = self.compute_cost(X_biased, y)
        self.cost_history.append(cost)

        actual_iterations = iterations if iterations is not None else self.iterations
        for i in range(actual_iterations):
            z = X_biased @ self.theta
            y_hat = self._sigmoid(z)
            gradient = (X_biased.transpose() @ (y_hat - y)) / X_biased.shape[0]
            self.theta = self.theta - self.alpha * gradient
            cost = self.compute_cost(X_biased, y)
            self.cost_history.append(cost)

        return self

    def predict_probability(self, X_query: np.ndarray) -> np.ndarray:
        X_query_biased = self._add_bias_column(X_query)
        z = X_query_biased @ self.theta
        y_hat = self._sigmoid(z)

        return y_hat

    def predict(self, X_query: np.ndarray, threshold=0.5) -> np.ndarray:
        probability_vector = self.predict_probability(X_query)
        prediction_vector = (probability_vector >= threshold).astype(int)

        return prediction_vector.item()

    def get_cost_history(self) -> List[float]:
        return self.cost_history
