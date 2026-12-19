import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler


class SmallLSTM(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, 16, batch_first=True)
        self.fc = nn.Linear(16, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(-1)


class LSTMWrapper:
    def __init__(self, model, scaler):
        self.model = model
        self.scaler = scaler

    def predict(self, X):
        Xs = self.scaler.transform(X)
        Xt = torch.tensor(Xs, dtype=torch.float32).unsqueeze(1)
        with torch.no_grad():
            return self.model(Xt).numpy()