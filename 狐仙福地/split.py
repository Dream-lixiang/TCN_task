import os
import pandas as pd
import numpy as np

def split_and_map_data(input_csv, out_dir):
    print(f"正在读取原始日志文件: {input_csv} ...")
    try:
        df = pd.read_csv(input_csv)
    except Exception as e:
        print(f"读取失败：{e}")
        return

    # 创建保存目录
    os.makedirs(out_dir, exist_ok=True)

    exo_df = pd.DataFrame()
    joint_df = pd.DataFrame()

    # 1. 统一时间轴格式 (毫秒转为秒)
    if "timestamp_ms" in df.columns:
        time_sec = df["timestamp_ms"] / 1000.0
        exo_df["time"] = time_sec
        joint_df["time"] = time_sec
    else:
        # 如果没有，虚拟个 100Hz 的时间轴
        exo_df["time"] = np.arange(len(df)) * 0.01
        joint_df["time"] = np.arange(len(df)) * 0.01

    sides = ['l', 'r']

    # 2. 映射特征到 Exo.csv
    print("正在映射 Exo.csv 特征...")
    for side in sides:
        # 关节角度与角速度
        exo_df[f"hip_angle_{side}"] = df.get(f"motor_hip_{side}_motor_mech_angle", 0.0)
        exo_df[f"hip_angle_{side}_velocity_filt"] = df.get(f"motor_hip_{side}_motor_reduced_velocity", 0.0)
        exo_df[f"knee_angle_{side}"] = df.get(f"motor_knee_{side}_motor_mech_angle", 0.0)
        exo_df[f"knee_angle_{side}_velocity_filt"] = df.get(f"motor_knee_{side}_motor_reduced_velocity", 0.0)

        # 大腿 IMU (用系统里的 imu_hip 替代)
        for axis in ['x', 'y', 'z']:
            exo_df[f"thigh_imu_{side}_accel_{axis}"] = df.get(f"imu_hip_{side}_accel_{axis}", 0.0)
            exo_df[f"thigh_imu_{side}_gyro_{axis}"] = df.get(f"imu_hip_{side}_gyro_{axis}", 0.0)

        # 小腿 IMU (用系统里的 imu_knee 替代)
        for axis in ['x', 'y', 'z']:
            exo_df[f"shank_imu_{side}_accel_{axis}"] = df.get(f"imu_knee_{side}_accel_{axis}", 0.0)
            exo_df[f"shank_imu_{side}_gyro_{axis}"] = df.get(f"imu_knee_{side}_gyro_{axis}", 0.0)

        # 缺失：脚部 IMU (全填 0)
        for axis in ['x', 'y', 'z']:
            exo_df[f"foot_imu_{side}_accel_{axis}"] = 0.0
            exo_df[f"foot_imu_{side}_gyro_{axis}"] = 0.0

        # 缺失：鞋垫压力 (全填 0)
        exo_df[f"insole_{side}_force_y"] = 0.0
        exo_df[f"insole_{side}_cop_x"] = 0.0
        exo_df[f"insole_{side}_cop_z"] = 0.0

    # 3. 映射标签到 Joint_Moments_Filt.csv
    # 注意：原研究预测的是受试者的生物力矩。这里我们将设备记录的 "dp" 作为网络想学的 Y 标签。
    print("正在映射 Joint_Moments_Filt.csv 事实标签...")
    for side in sides:
        exo_df[f"hip_angle_{side}_torque_estimated"] = df.get(f"motor_hip_{side}_motor_current_vector", 0.0)
        exo_df[f"knee_angle_{side}_torque_estimated"] = df.get(f"motor_knee_{side}_motor_current_vector", 0.0)

        # 预测目标变量映射
        joint_df[f"hip_flexion_{side}_moment"] = df.get(f"dp_{side}_hip", 0.0)
        joint_df[f"knee_angle_{side}_moment"] = df.get(f"dp_{side}_knee", 0.0)

    # 4. 保存为标准格式
    exo_path = os.path.join(out_dir, "Exo.csv")
    joint_path = os.path.join(out_dir, "Joint_Moments_Filt.csv")

    exo_df.to_csv(exo_path, index=False)
    joint_df.to_csv(joint_path, index=False)

    print(f"\n✅ 拆分完成!")
    print(f"-> Exo.csv (包含全部网络需要的特征) 保存至: {exo_path}")
    print(f"-> Joint_Moments_Filt.csv (包含真值力矩标签) 保存至: {joint_path}")


if __name__ == "__main__":
    INPUT_CSV = "/home/dream.li/Dream/TCN_task/狐仙福地/log26-1_enc_decrypted(100hz).csv"
    OUT_DIR = "/home/dream.li/Dream/TCN_task/狐仙福地/Spilt"
    split_and_map_data(INPUT_CSV, OUT_DIR)