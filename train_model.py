import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error

# 1. Generate synthetic data
rng = np.random.default_rng(42)

distance = rng.integers(1, 31, 200)
packages = rng.integers(1, 11, 200)
noise = rng.integers(-3, 4, 200)

delivery_time = 5 + 3 * distance + 3 * packages + noise

df = pd.DataFrame({
    "distance": distance,
    "packages": packages,
    "delivery_time": delivery_time
})

# 2. Features and target
X = df[["distance", "packages"]].to_numpy()
y = df["delivery_time"].to_numpy()

# 3. Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Train the model
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Evaluate the model
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("Coefficients:", model.coef_)
print("Intercept:", model.intercept_)

print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))

# 6. Predict a new delivery
new_order = np.array([[10, 5]])

result = model.predict(new_order)

print("Predicted delivery time:", round(result[0], 2))
