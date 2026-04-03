import os
import argparse
from typing import List
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from config_utils import load_config
from tcn import TCN
from dataloader import TcnDataset

def compute_effective_history(num_levels: int, kernel_size: int) -> int:
    """计算 TCN 的有效感受野 (Effective History)"""
    # 每一层有两个卷积层，每层的 dilation 呈 2 的指数增长
    return 2 * (kernel_size - 1) * ((2 ** num_levels) - 1)

def get_args():
    parser = argparse.ArgumentParser(description="Train TCN for Exoskeleton Joint Moment Estimation")
    parser.add_argument("--config_path", type=str, default="configs.default_config", 
                        help="配置文件的路径 (例如 configs.default_config)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", 
                        help="训练使用的设备")
    
    # ==== 论文中的最佳超参数 (Stage 2 Selected Values) ====
    parser.add_argument("--num_channels", type=int, default=80, help="# of Filters per Layer")
    parser.add_argument("--num_levels", type=int, default=5, help="# of Residual Blocks")
    parser.add_argument("--kernel_size", type=int, default=5, help="Kernel Size")
    parser.add_argument("--activation", type=str, default="ReLU", help="Activation Function")
    parser.add_argument("--lr", type=float, default=5e-5, help="Learning Rate")
    parser.add_argument("--norm", type=str, default="weight_norm", help="Block Normalization")
    parser.add_argument("--spatial_dropout", action="store_true", default=True, help="Dropout Type: Spatial (default: True)")
    parser.add_argument("--dropout", type=float, default=0.15, help="Dropout Probability")
    
    # 训练超参数
    parser.add_argument("--epochs", type=int, default=100, help="训练的轮数")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch Size (批大小)")
    parser.add_argument("--save_path", type=str, default="models/my_trained_model.tar", help="模型保存路径")
    
    return parser.parse_args()


def train():
    args = get_args()
    print(f"Using device: {args.device}")

    # 1. 载入环境配置（数据路径、输入/输出节点名等）
    config = load_config(args.config_path)

    print("Loading data for both Right and Left sides to train a side-agnostic model...")
    # 2. 读取并准备数据
    # 读取右腿数据
    input_names_r = [name.replace("*", "r") for name in config.input_names]
    label_names_r = [name.replace("*", "r") for name in config.label_names]
    dataset_r = TcnDataset(data_dir=config.data_dir, input_names=input_names_r, label_names=label_names_r, 
                           side="r", participant_masses=config.participant_masses, device=torch.device('cpu'))
    input_data_r, label_data_r, trial_seq_lens_r = dataset_r[:]

    # 读取左腿数据
    input_names_l = [name.replace("*", "l") for name in config.input_names]
    label_names_l = [name.replace("*", "l") for name in config.label_names]
    dataset_l = TcnDataset(data_dir=config.data_dir, input_names=input_names_l, label_names=label_names_l, 
                           side="l", participant_masses=config.participant_masses, device=torch.device('cpu'))
    input_data_l, label_data_l, trial_seq_lens_l = dataset_l[:]

    # 将左右腿数据在 Batch 维度进行拼接 (Batch Size 扩大一倍！)
    input_data = torch.cat([input_data_r, input_data_l], dim=0).to(args.device)
    label_data = torch.cat([label_data_r, label_data_l], dim=0).to(args.device)
    trial_sequence_lengths = trial_seq_lens_r + trial_seq_lens_l
    
    # 计算统计信息进行输入归一化 (x - center) / scale
    center = torch.mean(input_data[~torch.isnan(input_data)]).item()
    scale = torch.std(input_data[~torch.isnan(input_data)]).item()
    if scale == 0: scale = 1.0

    # 3. 搭建模型
    # 注意这里模型输入依然保持单侧的特征数 (例如 16 维)，而不是 32 维
    input_size = len(config.input_names)
    output_size = len(config.label_names)
    channels_list = [args.num_channels] * args.num_levels # 例如 [80, 80, 80, 80, 80]
    eff_hist = compute_effective_history(args.num_levels, args.kernel_size)
    print(f"Model Receptive Field (Effective History): {eff_hist} frames")

    model = TCN(
        input_size=input_size,
        output_size=output_size,
        num_channels=channels_list,
        ksize=args.kernel_size,
        dropout=args.dropout,
        eff_hist=eff_hist,
        spatial_dropout=args.spatial_dropout,
        activation=args.activation,
        norm=args.norm,
        center=center,
        scale=scale
    ).to(args.device)

    # 4. 设置优化器与损失函数
    optimizer = optim.Adam(model.parameters(), lr=args.lr) # L1/L2 正则化在论文中选定为 0
    criterion = nn.MSELoss()

    # 5. 训练循环
    print("Starting training...")
    total_samples = input_data.shape[0]

    for epoch in range(1, args.epochs + 1):
        model.train()
        
        # 打乱数据集的索引以进行 mini-batch 训练
        permutation = torch.randperm(total_samples)
        epoch_total_loss = 0.0
        epoch_valid_pts = 0

        # 分批次循环
        for b_start in range(0, total_samples, args.batch_size):
            indices = permutation[b_start:b_start + args.batch_size]
            b_input = input_data[indices]
            b_labels = label_data[indices]
            b_seq_lens = [trial_sequence_lengths[idx] for idx in indices]

            optimizer.zero_grad()
            
            # 前向传播 (这一步中 TCN 内部的张量运算会自动匹配当前的 batch size，无论是 2，4 还是 64)
            outputs = model(b_input)
            
            # 由于序列存在 Padding, 需要依靠每个序列的真实长度进行误差计算
            batch_loss = 0.0
            batch_valid_pts = 0

            for b_idx in range(len(b_seq_lens)): # 遍历当前批次中的测试序列
                for j in range(output_size):     # 遍历每个预测维度 (如髋关节、膝关节)
                    
                    # 截取 effective_history 之后直到真实长度的数据
                    estimate = outputs[b_idx, j, eff_hist:b_seq_lens[b_idx]]
                    label = b_labels[b_idx, j, eff_hist:b_seq_lens[b_idx]]

                    # 修正模型预测延迟
                    delay = config.model_delays[j]
                    if delay != 0:
                        estimate = estimate[delay:]
                        label = label[:-delay]

                    # 过滤掉数据缺失点(NaN)
                    valid_mask = ~torch.isnan(estimate) & ~torch.isnan(label)
                    valid_est = estimate[valid_mask]
                    valid_label = label[valid_mask]

                    if valid_est.numel() > 0:
                        batch_loss += criterion(valid_est, valid_label) * valid_est.numel()
                        batch_valid_pts += valid_est.numel()

            # 计算平均 MSE 损失并更新本 Batch 的梯度
            if batch_valid_pts > 0:
                loss = batch_loss / batch_valid_pts
                loss.backward()
                optimizer.step()
                
                epoch_total_loss += batch_loss.item()
                epoch_valid_pts += batch_valid_pts

        if epoch % 10 == 0 or epoch == 1:
            avg_loss = epoch_total_loss / epoch_valid_pts if epoch_valid_pts > 0 else 0.0
            print(f"Epoch [{epoch}/{args.epochs}] | Loss (MSE): {avg_loss:.6f}")

    # 6. 保存模型
    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    
    # 拼装跟预训练一样的字典格式，使得 example.py 里的 load_model 兼容读取
    model_info = {
        "input_size": input_size,
        "output_size": output_size,
        "num_channels": channels_list,
        "ksize": args.kernel_size,
        "dropout": args.dropout,
        "eff_hist": eff_hist,
        "spatial_dropout": args.spatial_dropout,
        "activation": args.activation,
        "norm": args.norm,
        "center": center,
        "scale": scale,
        "state_dict": model.state_dict()
    }
    
    torch.save(model_info, args.save_path)
    print(f"Training completed! Model saved to {args.save_path}")


if __name__ == "__main__":
    train()