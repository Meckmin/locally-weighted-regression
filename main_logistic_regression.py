import numpy as np
from logistic_regression import LogisticRegression

X = np.array([[2,1,3], [4,2,1], [5,3,4]])
X_query = np.array([[-10,4,1]])
y = np.array([[1],[0],[1]])

model = LogisticRegression(0.1)
model.fit(X, y)

print(f"Prediction Probability = {model.predict_probability(X_query).item()}")
print(f"Prediction = {model.predict(X_query)}")
print(f"Last 5 Costs = {model.get_cost_history()[-5:]}")
print(f"First 5 Costs = {model.get_cost_history()[:5]}")