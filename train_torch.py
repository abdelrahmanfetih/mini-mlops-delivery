import numpy as np
import torch
from torch import nn
from sklearn.model_selection import train_test_split

# 1. Generate the same dataset
rng = np.random.default_rng(42)

distance = rng.integers(1, 31, 200)
packages = rng.integers(1, 11, 200)
noise = rng.integers(-3, 4, 200)

X = np.column_stack((distance, packages))
y = 5 + 3 * distance + 3 * packages + noise

# 2. Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Convert data into scaled tensors
scale = torch.tensor([30.0, 10.0])

X_train = torch.tensor(X_train, dtype=torch.float32) / scale
X_test = torch.tensor(X_test, dtype=torch.float32) / scale

y_train = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1) / 100
y_test = torch.tensor(y_test, dtype=torch.float32).reshape(-1, 1)

# 4. Create the model
torch.manual_seed(42)

model = nn.Linear(2, 1)

loss_fn = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(), lr=0.05
)

# 5. Training loop
model.train()

for epoch in range(500):

    predictions = model(X_train)

    loss = loss_fn(predictions, y_train)

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    if (epoch + 1) % 100 == 0:
        print(f"Epoch {epoch + 1}, Loss: {loss.item():.6f}")

# 6. Evaluate the model
model.eval()

with torch.no_grad():

    predictions = model(X_test) * 100

    mae = torch.mean(torch.abs(y_test - predictions))

    rmse = torch.sqrt(torch.mean((y_test - predictions) ** 2))

    new_order = torch.tensor([[10.0, 5.0]]) / scale

    result = model(new_order) * 100

print("MAE:", round(mae.item(), 2))
print("RMSE:", round(rmse.item(), 2))
print("Predicted delivery time:", round(result.item(), 2))
