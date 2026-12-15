import pandas as pd
import numpy as np

data = {
    "distance": [2, 4, 6, 8, 10],
    "packages": [1, 2, 3, 4, 5],
    "delivery_time": [14, 23, 32, 41, 50]
}

df = pd.DataFrame(data)

print("Pandas DataFrame:")
print(df)

X = df[["distance", "packages"]].to_numpy()

print("\nNumPy Array:")
print(X)

print("\nArray Shape:")
print(X.shape)

print("\nAverage Delivery Time:")
print(np.mean(df["delivery_time"]))
