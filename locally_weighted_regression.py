import numpy as np
from typing import List, Optional

class LocallyWeightedRegression:
    def __init__(self, tau: float = 0.5, alpha: float = 0.1) -> None:
        self.cost_history: List[float] = []
        self.tau: float = tau
        self.alpha: float = alpha
        self.X_train: Optional[np.ndarray] = None
        self.y_train: Optional[np.ndarray] = None
        self.iterations: int = 1000

    def _add_bias_column(self, X: np.ndarray) -> np.ndarray:
        bias_column = np.ones([X.shape[0],1])
        X_new = np.hstack([bias_column,X])
        return X_new

    def _compute_weight(self, X: np.ndarray, X_query: np.ndarray) -> np.ndarray:
        distances = X - X_query.transpose()
        squared_distances = distances ** 2
        summed_rows = np.sum(squared_distances, axis=1)
        weights = np.exp(summed_rows / (-2 * (self.tau**2)))

        W = np.diag(weights)
        return W

    def compute_cost(self, X_biased: np.ndarray, W: np.ndarray, theta: np.ndarray, y: np.ndarray) -> float:
        error_vector = (X_biased @ theta) - y
        cost = (error_vector.transpose() @ W @ error_vector) / 2
        return cost.item()

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'LocallyWeightedRegression':
        self.X_train: np.ndarray = X
        self.y_train = y
        return self

    def predict(self, X_query: np.ndarray, iterations: Optional[int] = None) -> float:
        self.cost_history = []
        W = self._compute_weight(self.X_train, X_query)
        X_biased = self._add_bias_column(self.X_train)
        theta = np.zeros([X_biased.shape[1], 1])
        cost = self.compute_cost(X_biased, W, theta, self.y_train)
        self.cost_history.append(cost)

        actual_iterations = iterations if iterations is not None else self.iterations
        for i in range(actual_iterations):
            gradient = X_biased.transpose() @ W @ ((X_biased @ theta) - self.y_train)
            theta = theta - self.alpha * gradient
            cost = self.compute_cost(X_biased, W, theta, self.y_train)
            self.cost_history.append(cost)

        X_query_biased = self._add_bias_column(X_query.transpose())
        prediction = X_query_biased @ theta
        return prediction.item()

    def get_cost_history(self) -> List[float]:
        return self.cost_history










