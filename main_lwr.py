import numpy as np
from locally_weighted_regression import LocallyWeightedRegression

X = np.array([[2,1,3], [4,2,1], [5,3,4]])
X_query = np.array([[3], [4], [1]])
y = np.array([[5],[2],[3]])

model = LocallyWeightedRegression()
model.fit(X, y)

print(f"Prediction = {model.predict(X_query, 10000)}")
print(f"Last 5 Costs = {model.get_cost_history()[-5:]}")
print(f"First 5 Costs = {model.get_cost_history()[:5]}")