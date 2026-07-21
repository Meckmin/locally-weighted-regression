import numpy as np
from linear_regression import LinearRegression

X = np.array([[2,1,3], [4,2,1], [5,3,4]])
X_query = np.array([[3], [4], [1]])
y = np.array([[5],[2],[3]])

model = LinearRegression(0.01)
model.fit(X, y, 1000)

print(f"Prediction = {model.predict(X_query)}")
print(f"Last 5 Costs = {model.get_cost_history()[-5:]}")
print(f"First 5 Costs = {model.get_cost_history()[:5]}")