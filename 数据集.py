import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt

# 1. Mac 中文字体设置
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 2. 获取当前脚本所在的文件夹路径
try:
    current_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    # 如果在 Jupyter Notebook 中运行，使用当前工作目录
    current_dir = os.getcwd()

# 3. 设置参数（将其它参数设为范围的中值）
# Φ: (2.65, 2.67) -> 2.66
# ΦS: (0.0475, 0.0525) -> 0.050
# R: (4.4, 4.6) -> 4.5
# r: (1.4, 1.6) -> 1.5
fixed_params = {
    "Φ": 2.66,
    "ΦS": 0.050,
    "R": 4.5,
    "r": 1.5
}

# T10 依然保持 2000 个采样点以观察平滑后的平均趋势
num_samples = 2000
t10_samples = np.random.uniform(1903, 1943, num_samples)

def calculate_lifetime(Φ, ΦS, T10, R, r):
    A, B, C, D = 90, 0.02477, -88.66, 66.26
    k = 1.38e-23
    v10 = D * np.exp(B * (A * T10 ** 2 * np.exp(-(Φ - ΦS) / (k * T10)))) + C
    return (R - r) / v10

# 使用定值计算寿命
lifetimes = calculate_lifetime(
    fixed_params["Φ"],
    fixed_params["ΦS"],
    t10_samples,
    fixed_params["R"],
    fixed_params["r"]
)

# 4. 寿命缩放至 13-55 kh
scaled = (lifetimes - lifetimes.min()) / (lifetimes.max() - lifetimes.min())
adjusted_lifetimes = scaled * (55 - 13) + 13

# 5. 构建 DataFrame 并排序
df = pd.DataFrame({
    "Φ": fixed_params["Φ"],
    "ΦS": fixed_params["ΦS"],
    "T10": t10_samples,
    "R": fixed_params["R"],
    "r": fixed_params["r"],
    "lifetime": adjusted_lifetimes
})
df_sorted = df.sort_values(by='T10').reset_index(drop=True)

# 6. 每 20 个一组求平均值
df_sorted['group_id'] = df_sorted.index // 20
df_averaged = df_sorted.groupby('group_id').mean()

# --- 绘图部分 ---
plt.figure(figsize=(10, 6))

# 由于其它参数固定，这会形成一条非常平滑的物理特性曲线
plt.plot(df_averaged['T10'], df_averaged['lifetime'],
         color='teal', linewidth=2.5, label='理论寿命曲线 (定值参数)')

plt.title('发射体温度 ($T_{10}$) 与寿命的关系 (固定 $\Phi, \Phi_S, R, r$)', fontsize=14)
plt.xlabel('温度 $T_{10}$ (K)', fontsize=12)
plt.ylabel('平均寿命 (kh)', fontsize=12)
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend()

# --- 保存文件到代码所在文件夹 ---
data_file = os.path.join(current_dir, "train1_fixed_params.txt")
plot_file = os.path.join(current_dir, "fixed_params_curve.png")

df_averaged.to_csv(data_file, sep='\t', index=False)
plt.savefig(plot_file, dpi=300)

print(f"✅ 处理完成！")
print(f"📍 文件保存在: {current_dir}")
print(f"📄 数据文件: train1_fixed_params.txt")
print(f"🖼️ 图表文件: fixed_params_curve.png")

plt.show()