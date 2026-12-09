import torch
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn

data = np.load("prepared.npz")


X_train = np.hstack([data["X_train"].reshape(len(data["X_train"]), -1),
                    data["S_train"]])
X_val = np.hstack([data["X_val"].reshape(len(data["X_val"]), -1),
                  data["S_val"]])
X_test = np.hstack([data["X_test"].reshape(len(data["X_test"]), -1),
                    data["S_test"]])

Y_train, Y_val, Y_test = data["Y_train"], data["Y_val"], data["Y_test"]

y_scaler = MinMaxScaler().fit(Y_train.reshape(-1, 1))
Y_train_s = y_scaler.transform(Y_train.reshape(-1, 1)).ravel()
Y_val_s = y_scaler.transform(Y_val.reshape(-1, 1)).ravel()

X_train_t = torch.from_numpy(X_train.astype(np.float32))
Y_train_t = torch.from_numpy(Y_train_s.astype(np.float32))
X_val_t = torch.from_numpy(X_val.astype(np.float32))
Y_val_t = torch.from_numpy(Y_val_s.astype(np.float32))

print(X_train_t.shape, Y_train_t.shape, X_train_t.dtype)
# torch.Size([27752, 506]) torch.Size([27752]) torch.float32

train_loader = DataLoader(TensorDataset(X_train_t, Y_train_t),
                          batch_size=128, shuffle=True)

torch.manual_seed(0)

model = nn.Sequential(
    nn.Linear(506, 64),
    nn.ReLU(),
    nn.Linear(64, 1),
)

loss_fn = nn.MSELoss()
optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)

xb, yb = next(iter(train_loader))
pred = model(xb)
print(xb.shape, yb.shape, pred.shape)
# torch.Size([128, 506]) torch.Size([128]) torch.Size([128, 1])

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
        val_pred_s = model(X_val_t).squeeze(1).numpy()
    val_pred = y_scaler.inverse_transform(val_pred_s.reshape(-1, 1)).ravel()
    val_rmse = np.sqrt(np.mean((val_pred - Y_val) ** 2))
    print(epoch, "Val RMSE:", val_rmse)
