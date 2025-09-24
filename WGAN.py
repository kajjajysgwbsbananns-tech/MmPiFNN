import os
import numpy as np
import librosa
import soundfile as sf
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn import preprocessing

# ==================== 参数 ====================
sample_rate = 52734
fixed_len = sample_rate * 5
target_num = 6000
noise_dim = 100
batch_size = 64
n_epoch = 200
n_critic = 5

root_dir = os.path.join("..", "原始数据集的文件位置")
aug_root_dir = os.path.join("..", "增强后数据集的保存位置")
output_suffix = "aug"

os.makedirs(aug_root_dir, exist_ok=True)

# ==================== 数据集类 ====================
class WaveformDataset(Dataset):
    def __init__(self, waveforms):
        self.data = waveforms

    def __getitem__(self, idx):
        return torch.tensor(self.data[idx], dtype=torch.float32)

    def __len__(self):
        return len(self.data)

# ==================== 网络结构 ====================
class Generator(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 512), nn.ReLU(),
            nn.Linear(512, 1024), nn.ReLU(),
            nn.Linear(1024, output_dim), nn.Tanh()
        )

    def forward(self, z):
        return self.model(z)

class Discriminator(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 1024), nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(1024, 512), nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(512, 1)
        )

    def forward(self, x):
        return self.model(x)

# ==================== 主流程 ====================
for class_name in os.listdir(root_dir):
    class_dir = os.path.join(root_dir, class_name)
    if not os.path.isdir(class_dir):
        print(f" 跳过非目录：{class_name}")
        continue

    print(f"\n 处理类别：{class_name}")
    aug_class_dir = os.path.join(aug_root_dir, class_name)
    os.makedirs(aug_class_dir, exist_ok=True)

    # ====== 加载所有 wav 文件 ======
    waveforms = []
    filenames = []
    for fname in os.listdir(class_dir):
        if fname.lower().endswith('.wav'):
            try:
                y, sr = librosa.load(os.path.join(class_dir, fname), sr=sample_rate)
                y = y[:fixed_len] if len(y) > fixed_len else np.pad(y, (0, fixed_len - len(y)))
                waveforms.append(y)
                filenames.append(fname)
            except:
                print(f"无法读取: {fname}")
                continue

    if len(waveforms) == 0:
        print(f"空类别跳过：{class_name}")
        continue

    waveforms = np.stack(waveforms)
    print(f"加载样本数: {len(waveforms)}")

    # ====== 保存原始样本到新路径 ======
    for i, y in enumerate(waveforms):
        save_name = f"orig_{i:03d}.wav"
        sf.write(os.path.join(aug_class_dir, save_name), y, sample_rate)

    # ====== 判断是否需要增强 ======
    if len(waveforms) >= target_num:
        print("样本已足够，跳过增强")
        continue

    # ====== 数据归一化 ======
    scaler = preprocessing.MinMaxScaler((-1, 1)).fit(waveforms)
    waveforms_scaled = scaler.transform(waveforms)

    dataset = WaveformDataset(waveforms_scaled)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # ====== 模型训练 ======
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    G = Generator(noise_dim, fixed_len).to(device)
    D = Discriminator(fixed_len).to(device)
    opt_G = torch.optim.RMSprop(G.parameters(), lr=1e-4)
    opt_D = torch.optim.RMSprop(D.parameters(), lr=1e-4)

    print("开始训练 WGAN...")
    for epoch in range(n_epoch):
        for i, real_data in enumerate(dataloader):
            bs = real_data.size(0)
            real_data = real_data.to(device)
            z = torch.randn(bs, noise_dim).to(device)

            fake_data = G(z).detach()
            loss_D = -torch.mean(D(real_data)) + torch.mean(D(fake_data))
            opt_D.zero_grad()
            loss_D.backward()
            opt_D.step()

            if i % n_critic == 0:
                z = torch.randn(bs, noise_dim).to(device)
                fake_data = G(z)
                loss_G = -torch.mean(D(fake_data))
                opt_G.zero_grad()
                loss_G.backward()
                opt_G.step()

    print("WGAN 训练完成")

    # ====== 生成增强样本并保存到新目录 ======
    n_generate = target_num - len(waveforms)
    z = torch.randn(n_generate, noise_dim).to(device)
    G.eval()
    with torch.no_grad():
        fake_waveforms = G(z).cpu().numpy()
        fake_waveforms = scaler.inverse_transform(fake_waveforms)

    for i, y in enumerate(fake_waveforms):
        fname = f"{output_suffix}_{i:03d}.wav"
        out_path = os.path.join(aug_class_dir, fname)
        sf.write(out_path, y, sample_rate)

    print(f"增强完成，总样本数：{target_num}，已保存至：{aug_class_dir}")

print("\n 所有类别处理完成，增强数据集保存在：", aug_root_dir)
