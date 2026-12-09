import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.linear_model import Ridge

data = np.load("prepared.npz")

X_train = data["X_train"]
Y_train = data["Y_train"]
X_val = data["X_val"]
Y_val = data["Y_val"]
X_test = data["X_test"]
Y_test = data["Y_test"]
S_train = data["S_train"]
S_val = data["S_val"]
S_test = data["S_test"]

X_train_flat = np.hstack([X_train.reshape(len(X_train), -1), data["S_train"]])
X_val_flat = np.hstack([X_val.reshape(len(X_val), -1), data["S_val"]])
X_test_flat = np.hstack([X_test.reshape(len(X_test), -1), data["S_test"]])

lr = LinearRegression()
lr.fit(X_train_flat, Y_train)

pred_val = lr.predict(X_val_flat)
pred_test = lr.predict(X_test_flat)

print("Val  RMSE:", np.sqrt(mean_squared_error(pred_val, Y_val)),
      "MAE:", mean_absolute_error(pred_val, Y_val))

print("Val target std:", Y_val.std())
print("Predict-the-mean RMSE:",
      np.sqrt(mean_squared_error(Y_val, np.full_like(Y_val, Y_train.mean()))))


persist_true = Y_val[1:]    # tomorrow's max
persist_pred = Y_val[:-1]   # today's max

print("Persistence RMSE:", np.sqrt(mean_squared_error(persist_true,
                                                      persist_pred)),
      "MAE:", mean_absolute_error(persist_true, persist_pred))

for alpha in [0.01, 0.1, 1, 10, 100]:
    model = Ridge(alpha=alpha).fit(X_train_flat, Y_train)
    pred = model.predict(X_val_flat)
    print(alpha, np.sqrt(mean_squared_error(Y_val, pred)))
