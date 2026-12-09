import torch
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn

data = np.load("prepared.npz")

# Keep the 3D shape (n, 168, 3) — do NOT flatten
X_train = data["X_train"]
X_val = data["X_val"]
X_test = data["X_test"]

Y_train = data["Y_train"]
Y_val = data["Y_val"]
Y_test = data["Y_test"]

X_train_t = torch.from_numpy(X_train.astype(np.float32))
Y_train_t = torch.from_numpy(Y_train.astype(np.float32))
X_val_t = torch.from_numpy(X_val.astype(np.float32))

print(X_train_t.shape, Y_train_t.shape)   # (27752, 168, 3) (27752,)

train_loader = DataLoader(TensorDataset(X_train_t, Y_train_t),
                          batch_size=128, shuffle=True)

torch.manual_seed(0)


class WetBulbLSTM(nn.Module):
    def __init__(self, n_features=3, hidden=32, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)          # (batch, 168, hidden)
        return self.head(out[:, -1, :])


model = WetBulbLSTM()
loss_fn = nn.MSELoss()
optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)

best_rmse, best_state = float("inf"), None

for epoch in range(30):
    model.train()
    for xb, yb in train_loader:
        optimiser.zero_grad()
        pred = model(xb).squeeze(1)
        loss = loss_fn(pred, yb)
        loss.backward()
        optimiser.step()

    model.eval()
    with torch.no_grad():
        val_pred = model(X_val_t).squeeze(1).numpy()

    val_rmse = np.sqrt(np.mean((val_pred - Y_val) ** 2))

    if val_rmse < best_rmse:
        best_rmse = val_rmse
        best_state = model.state_dict().copy()

model.load_state_dict(best_state)
print("Best Val RMSE:", best_rmse)
