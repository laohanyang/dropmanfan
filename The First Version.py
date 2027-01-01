import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
# ====== 读取数据 ======
df = pd.read_csv("dataset.txt", sep=r"\s+|,", engine="python")

X = df.iloc[:, 0:5].values     # 五个物理参数
y = df.iloc[:, 5:6].values    # 寿命
# ====== 标准化 ======
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X = scaler_X.fit_transform(X)
y = scaler_y.fit_transform(y)
# ====== 训练 / 测试集划分 ======
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)
X_test  = torch.tensor(X_test,  dtype=torch.float32)
y_test  = torch.tensor(y_test,  dtype=torch.float32)
# ====== 模型定义=======
class SSAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(5, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU()
        )

    def forward(self, x):
        return self.encoder(x)
class FeatureAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attn = nn.Linear(dim, dim)

    def forward(self, z):
        weights = torch.softmax(self.attn(z), dim=1)
        z_att = weights * z
        return z_att, weights
# ====== 寿命预测模型 ======
class HollowCathodeLifetimeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.ssae = SSAE()
        self.attention = FeatureAttention(8)
        self.regressor = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        z = self.ssae(x)
        z_att, attn = self.attention(z)
        out = self.regressor(z_att)
        return out, attn
# ====== 模型预测 =======
model = HollowCathodeLifetimeModel()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss()

epochs = 500
train_losses = []

for epoch in range(epochs):
    model.train()

    pred, attn = model(X_train)
    loss = criterion(pred, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    train_losses.append(loss.item())

    if epoch % 50 == 0:
        print(f"Epoch {epoch}, Loss = {loss.item():.6f}")
# ====== 训练损失曲线 ======
plt.figure()
plt.plot(train_losses)
plt.xlabel("Epoch")
plt.ylabel("Training Loss (MSE)")
plt.title("Training Loss Curve")
plt.grid(True)
plt.show()
# ====== 模型测试与反归一化 ======
model.eval()
with torch.no_grad():
    pred_test, attn_test = model(X_test)

pred_test = scaler_y.inverse_transform(pred_test.numpy())
y_test_true = scaler_y.inverse_transform(y_test.numpy())

# 预测性能评估
mae = mean_absolute_error(y_test_true, pred_test)
rmse = np.sqrt(mean_squared_error(y_test_true, pred_test))
r2 = r2_score(y_test_true, pred_test)

print(f"MAE  = {mae:.3f}")
print(f"RMSE = {rmse:.3f}")
print(f"R^2  = {r2:.3f}")
# 真实值和预测值散点图
plt.figure()
plt.scatter(y_test_true, pred_test)
plt.plot(
    [y_test_true.min(), y_test_true.max()],
    [y_test_true.min(), y_test_true.max()],
    linestyle='--'
)
plt.xlabel("True Lifetime")
plt.ylabel("Predicted Lifetime")
plt.title("True vs Predicted Lifetime")
plt.grid(True)
plt.show()
# 预测误差分布
errors = pred_test.flatten() - y_test_true.flatten()

plt.figure()
plt.hist(errors, bins=20)
plt.xlabel("Prediction Error")
plt.ylabel("Frequency")
plt.title("Prediction Error Distribution")
plt.grid(True)
plt.show()
#
mean_attn = attn_test.mean(dim=0).numpy()
latent_labels = [f"Latent-{i+1}" for i in range(8)]

plt.figure()
plt.bar(latent_labels, mean_attn)
plt.xlabel("Latent Features")
plt.ylabel("Attention Weight")
plt.title("Average Attention Weights")
plt.xticks(rotation=45)
plt.grid(True)
plt.show()
# 权重热力图
plt.figure()
plt.imshow(attn_test.numpy(), aspect='auto')
plt.colorbar(label="Attention Weight")
plt.xlabel("Latent Feature Index")
plt.ylabel("Sample Index")
plt.title("Attention Weight Distribution")
plt.show()
