import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

df = pd.read_csv('weather_data.csv')
df['time'] = pd.to_datetime(df['time'])
df['date'] = df['time'].dt.date

daily_wetbulb = df.groupby('date').agg(
    wetbulb_max=("wet_bulb_temperature", "max")
).reset_index()

feats = ['temperature', 'relative_humidity', 'surface_pressure']

train_df = df[df['time'] < '2016-01-01'].reset_index(drop=True)
val_df = df[(df['time'] >= '2016-01-01') &
            (df['time'] < '2020-01-01')].reset_index(drop=True)
test_df = df[df['time'] >= '2020-01-01'].reset_index(drop=True)

x_scaler = MinMaxScaler().fit(train_df[feats])
x_train = x_scaler.transform(train_df[feats])
daily_max = train_df.groupby('date')['wet_bulb_temperature'].max().to_numpy()


def make_windows(frame):
    x = x_scaler.transform(frame[feats])
    daily = frame.groupby('date')['wet_bulb_temperature'].max()
    daily_max = daily.to_numpy()
    dates = pd.to_datetime(daily.index)

    X, S, Y = [], [], []
    for i in range(len(frame)//24 - 7):
        X.append(x[24*i: 24*i + 7*24])
        doy = dates[i + 7].dayofyear
        S.append([np.sin(2*np.pi*doy/365.25), np.cos(2*np.pi*doy/365.25)])
        Y.append(daily_max[i + 7])
    return np.array(X), np.array(S), np.array(Y)


X_train, S_train, Y_train = make_windows(train_df)
X_val, S_val, Y_val = make_windows(val_df)
X_test, S_test, Y_test = make_windows(test_df)

print(X_train.shape, X_val.shape, X_test.shape)
print(len(train_df) % 24, len(val_df) % 24, len(test_df) % 24)   # want: 0 0 0
print(df['time'].diff().dropna().eq(pd.Timedelta('1h')).all())   # want: True

np.savez_compressed("prepared.npz",
                    X_train=X_train, Y_train=Y_train, S_train=S_train,
                    X_val=X_val,     Y_val=Y_val,     S_val=S_val,
                    X_test=X_test,   Y_test=Y_test,   S_test=S_test,
                    Y_val_c=Y_val, Y_test_c=Y_test,
                    y_min=np.array([Y_train.min()]),
                    y_max=np.array([Y_train.max()]),
                    )
