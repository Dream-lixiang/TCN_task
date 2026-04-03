import argparse
import os
import torch
import pandas as pd
import numpy as np

from config_utils import load_config
from tcn import TCN
from dataloader import TcnDataset

def load_model(config, device: torch.device):
    '''Creates TCN and loads pretrained weights.'''
    model_info = torch.load(config.model_path, map_location=device)
    state_dict = model_info["state_dict"]
    del model_info["state_dict"]
    tcn = TCN(**model_info).to(device)
    tcn.load_state_dict(state_dict)
    return tcn

def main():
    # 您可以直接在这里修改默认的配置和输出路径，避免每次在命令行输入过长的参数
    DEFAULT_CONFIG = "configs.sensor_selection.no_insole_or_footimu_config"
    DEFAULT_OUTPUT = "/home/dream.li/Dream/TCN_task//狐仙福地/reault/eval_001.csv"


    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", type=str, default=DEFAULT_CONFIG, help="File path to config file.")
    parser.add_argument("--device", type=str, default="cpu", help="Device to host model and data.")
    parser.add_argument("--output_csv", type=str, default=DEFAULT_OUTPUT, help="File path to save the output CSV.")
    args = parser.parse_args()

    print(f"Loading config from: {args.config_path}")
    config = load_config(args.config_path)

    # Load TCN
    device = torch.device(args.device)
    tcn = load_model(config, device)

    # Disable gradient tracking
    tcn.train(False)

    df_sides = []
    trial_mapping = []
    
    sides_to_eval = ["r", "l"]
    all_input_names = []
    all_label_names = []

    for side in sides_to_eval:
        print(f"Evaluating side: {side}...")
        
        # Load data after replacing * with desired side from config
        input_names = [name.replace("*", side) for name in config.input_names]
        label_names = [name.replace("*", side) for name in config.label_names]
        
        all_input_names.extend(input_names)
        all_label_names.extend(label_names)
        
        dataset = TcnDataset(data_dir=config.data_dir,
                             input_names=input_names,
                             label_names=label_names,
                             side=side,
                             participant_masses=config.participant_masses,
                             device=device)
        input_data, label_data, trial_sequence_lengths = dataset[:]

        print(f"Running model inference for side: {side}...")
        # Compute model estimates
        with torch.no_grad():
            estimates = tcn(input_data)
            
        labels = label_data
        model_history = tcn.get_effective_history()
        trial_names = dataset.get_trial_names()

        df_list = []
        for i, trial_name in enumerate(trial_names):
            if side == sides_to_eval[0]: # 仅在第一次遍历时记录 trial_id 映射
                trial_mapping.append(f"{i} -> {trial_name}")
            
            estimates_np = []
            labels_np = []

            for j, label_name in enumerate(label_names):
                estimate = estimates[i, j, model_history:trial_sequence_lengths[i]]
                label = labels[i, j, model_history:trial_sequence_lengths[i]]

                # Correct for any intentional delays in model estimates
                if config.model_delays[j] != 0:
                    estimate = estimate[config.model_delays[j]:]
                    label = label[:-config.model_delays[j]]

                estimates_np.append(estimate.cpu().numpy())
                labels_np.append(label.cpu().numpy())

            # 由于不同关节/不同腿可能存在不同的延迟 (delay)，找出最短的时间步长度进行截断对齐
            min_len = min([len(x) for x in estimates_np])
            
            df_dict = {
                "time_step": np.arange(min_len)
            }
            
            # 将该侧腿的 hip 和 knee 数据添加进去
            for j, label_name in enumerate(label_names):
                df_dict[f"{label_name}_estimate"] = estimates_np[j][:min_len]
                df_dict[f"{label_name}_ground_truth"] = labels_np[j][:min_len]

            # 将 trial_id 放到最后以便 merge
            df_dict["trial_id"] = int(i)

            df_temp = pd.DataFrame(df_dict)
            df_list.append(df_temp)

        # 合并当前侧腿的所有 dataframes
        df_sides.append(pd.concat(df_list, ignore_index=True))

    # 合并左腿和右腿的 dataframe，按照 trial_id 和 time_step 进行合并
    print("Merging left and right sides...")
    df_final = pd.merge(df_sides[0], df_sides[1], on=["trial_id", "time_step"], how="inner")
    
    # 调整列顺序，确保 time_step 在最前，trial_id 在最后
    cols = list(df_final.columns)
    cols.remove("time_step")
    cols.remove("trial_id")
    final_cols = ["time_step"] + cols + ["trial_id"]
    df_final = df_final[final_cols]
    
    # Check if target directory exists, otherwise create it
    out_dir = os.path.dirname(os.path.abspath(args.output_csv))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        
    # 额外：为了避免可视化时多任务数据“首尾相连”或“多条曲线重叠”的现象，我们将每个任务单独输出为一个CSV
    base_name = os.path.splitext(os.path.basename(args.output_csv))[0]
    trial_output_dir = os.path.join(out_dir, f"{base_name}_tasks")
    os.makedirs(trial_output_dir, exist_ok=True)
    
    for trial_id in df_final["trial_id"].unique():
        df_trial = df_final[df_final["trial_id"] == trial_id]
        trial_csv_path = os.path.join(trial_output_dir, f"task_{int(trial_id)}.csv")
        df_trial.to_csv(trial_csv_path, index=False)
    
    # Generate the info txt file
    txt_path = os.path.splitext(args.output_csv)[0] + "_info.txt"
    with open(txt_path, "w") as f:
        f.write("=== Evaluation Info ===\n")
        f.write(f"Config path: {args.config_path}\n")
        f.write(f"\nNOTE: The TCN model is side-agnostic (unilateral).\n")
        f.write(f"It takes exactly {len(input_names)} channels of ONE side and outputs {len(label_names)} channels for that ONE side.\n")
        
        # Format input shapes info
        input_shape = list(input_data.shape)
        output_shape = list(estimates.shape)
        f.write(f"Forward Pass Model Input shape (batch, channels, seq_len): {input_shape}\n")
        f.write(f"Forward Pass Model Output shape (batch, channels, seq_len): {output_shape}\n")
        f.write(f"To represent the full body, two forward passes were run (Left 'l' and Right 'r' separately) and merged into the outputs.\n\n")
        
        f.write(f"Observation Inputs Evaluated (Total Channels={len(all_input_names)}):\n")
        for in_name in all_input_names:
            f.write(f" - {in_name}\n")
            
        f.write(f"\nTarget Labels Evaluated (Total Channels={len(all_label_names)}):\n")
        for lbl_name in all_label_names:
            f.write(f" - {lbl_name}\n")
            
        f.write("\n=== Trial ID Map ===\n")
        for t_map in trial_mapping:
            f.write(t_map + "\n")
            
    print(f"Done! 任务数据生成完毕。")
    print(f"信息清单保存在: {txt_path}")
    print(f"为了方便可视化绘制单条平滑曲线，{len(df_final['trial_id'].unique())} 个独立任务已分别生成对应文件位于文件夹: {trial_output_dir}/")
    print(f"总数据形状: {df_final.shape}")

if __name__=="__main__":
    main()
