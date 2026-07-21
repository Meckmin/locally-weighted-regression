import numpy as np
from typing import List, Optional

class LinearRegression:
    def __init__(self, alpha: float = 0.1) -> None:
        self.cost_history: List[float] = []
        self.alpha: float = alpha
        self.X_train: Optional[np.ndarray] = None
        self.y_train: Optional[np.ndarray] = None
        self.iterations: int = 1000
        self.theta: Optional[np.ndarray] = None

    def _add_bias_column(self, X: np.ndarray) -> np.ndarray:
        bias_column = np.ones([X.shape[0],1])
        X_new = np.hstack([bias_column,X])
        return X_new

    def compute_cost(self, X_biased: np.ndarray, y: np.ndarray) -> float:
        error_vector = (X_biased @ self.theta) - y
        squared_errors = error_vector.transpose() @ error_vector
        cost = squared_errors.item() * 1 / (2 * X_biased.shape[0])
        return cost

    def fit(self, X: np.ndarray, y: np.ndarray, iterations: Optional[int] = None) -> 'LinearRegression':
        self.cost_history = []
        self.X_train = X
        self.y_train = y
        X_biased = self._add_bias_column(X)
        m = X_biased.shape[0]
        self.theta = np.zeros((X_biased.shape[1], 1))
        cost = self.compute_cost(X_biased, y)
        self.cost_history.append(cost)

        actual_iterations = iterations if iterations is not None else self.iterations
        for i in range(actual_iterations):
            error_vector = (X_biased @ self.theta) - y
            gradient = (X_biased.transpose() @ error_vector) / m
            self.theta = self.theta - self.alpha * gradient
            cost = self.compute_cost(X_biased, y)
            self.cost_history.append(cost)

        return self

    def predict(self, X_query: np.ndarray) -> float:
        X_query_biased = self._add_bias_column(X_query.transpose())
        prediction = X_query_biased @ self.theta
        return prediction.item()

    def get_cost_history(self) -> List[float]:
        return self.cost_history




