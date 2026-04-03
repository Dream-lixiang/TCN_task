import os
import argparse
import pandas as pd

def translate_column_name(col_name):
    """
    根据列名中的关键字自动生成中文翻译
    """
    if col_name.strip() == "time" or col_name.strip() == "timestamp_ms":
        return "时间戳"
        
    translation = col_name
    
    # 部位翻译
    if "hip" in translation: translation = translation.replace("hip", "髋关节")
    if "knee" in translation: translation = translation.replace("knee", "膝关节")
    if "thigh" in translation: translation = translation.replace("thigh", "大腿")
    if "shank" in translation: translation = translation.replace("shank", "小腿")
    if "foot" in translation: translation = translation.replace("foot", "脚部")
    if "insole" in translation: translation = translation.replace("insole", "鞋垫压力")
    
    # 左右侧翻译 (通常紧跟在部位后面, 如_l or _r)
    # 注意：为了防止误伤单词中间的 _r_（比如 reduced）, 进行精确替换
    if "_l_" in translation: translation = translation.replace("_l_", "(左)_")
    elif translation.endswith("_l"): translation = translation[:-2] + "(左)"
        
    if "_r_" in translation: translation = translation.replace("_r_", "(右)_")
    elif translation.endswith("_r"): translation = translation[:-2] + "(右)"
        
    # 电机/硬件相关翻译
    if "motor" in translation: translation = translation.replace("motor", "电机")
    if "mech" in translation: translation = translation.replace("mech", "机械")
    if "reduced" in translation: translation = translation.replace("reduced", "减速(输出轴)")
    if "current_vector" in translation: translation = translation.replace("current_vector", "电流矢量")
    if "current" in translation and "vector" not in translation: translation = translation.replace("current", "电流")
    if "bus" in translation: translation = translation.replace("bus", "母线")
    if "voltage" in translation: translation = translation.replace("voltage", "电压")
    if "temperature" in translation or "temp" in translation: 
        translation = translation.replace("temperature", "温度").replace("temp", "温度")
    if "esc" in translation: translation = translation.replace("esc", "电调(控制器)")
    if "mos" in translation: translation = translation.replace("mos", "MOS管")
    if "dc" in translation: translation = translation.replace("dc", "直流")
    
    # 提前翻译 ac 避免覆盖 feedback 里的 ac
    if "feedback" in translation: translation = translation.replace("feedback", "反馈")
    if "ac" in translation and "feedback" not in translation: translation = translation.replace("ac", "交流")
    
    if "connector" in translation: translation = translation.replace("connector", "连接器")
    if "control_instruction_feedback" in translation: translation = translation.replace("control_instruction_feedback", "控制指令反馈")
    if "control" in translation: translation = translation.replace("control", "控制")
    if "instruction" in translation: translation = translation.replace("instruction", "指令")
    
    if "cnt" in translation: translation = translation.replace("cnt", "计数器")
    if "cmd" in translation: translation = translation.replace("cmd", "命令")
    
    # 传感器物理量翻译
    if "angle" in translation: translation = translation.replace("angle", "角度")
    if "flexion" in translation: translation = translation.replace("flexion", "屈伸")
    if "velocity" in translation: translation = translation.replace("velocity", "角速度")
    if "moment" in translation: translation = translation.replace("moment", "力矩")
    if "torque" in translation: translation = translation.replace("torque", "力矩")
    if "imu" in translation: translation = translation.replace("imu", "IMU")
    if "accel" in translation: translation = translation.replace("accel", "加速度")
    if "gyro" in translation: translation = translation.replace("gyro", "陀螺仪")
    if "force" in translation: translation = translation.replace("force", "受力")
    if "cop" in translation: translation = translation.replace("cop", "压力中心(CoP)")
    
    # 修饰词翻译
    if "filt" in translation: translation = translation.replace("filt", "滤波后")
    if "estimated" in translation: translation = translation.replace("estimated", "估算值")
    if "desired" in translation: translation = translation.replace("desired", "期望值")
    if "measured" in translation: translation = translation.replace("measured", "测量值")
    if "interaction" in translation: translation = translation.replace("interaction", "交互")
    
    # 轴向翻译
    if "_x" in translation: translation = translation.replace("_x", "[X轴]")
    if "_y" in translation: translation = translation.replace("_y", "[Y轴]")
    if "_z" in translation: translation = translation.replace("_z", "[Z轴]")
    
    # 移除多余的下划线
    translation = translation.replace("_", "")
    
    return translation

def main():
    parser = argparse.ArgumentParser(description="查看分析 CSV 文件信息的工具")
    parser.add_argument("file_path", type=str, help="要查看的 .csv 文件的完整路径")
    args = parser.parse_args()

    if not os.path.exists(args.file_path):
        print(f"[-] 错误: 找不到文件 '{args.file_path}'")
        return

    try:
        # 读取头几行来获取基本信息，也可以全读，CSV不大的话全读即可
        df = pd.read_csv(args.file_path)
    except Exception as e:
        print(f"[-] 读取 CSV 文件失败: {e}")
        return

    num_rows, num_cols = df.shape
    columns = df.columns.tolist()

    # 计算帧数和时长 (假设包含 time 列)
    fps = "未知"
    duration = "未知"
    
    if "time" in columns and num_rows > 1:
        time_data = df["time"].values
        # 计算平均采样间隔 (秒)
        delta_t = time_data[1] - time_data[0]
        if delta_t > 0:
            fps = round(1.0 / delta_t)
            duration = round(time_data[-1] - time_data[0], 2)
    elif "timestamp_ms" in columns and num_rows > 1:
        fps = 100
        time_data = df["timestamp_ms"].values
        duration = round((time_data[-1] - time_data[0]) / 1000.0, 2)
        fps = f"{fps} (基于 timestamp_ms 定义)"
    elif num_rows > 1:
        # 如果没有时间列，就假定是用户提到的 200 Hz
        fps = 200
        duration = round(num_rows / 200.0, 2)
        fps = f"{fps} (默认推测)"

    # 收集输出信息
    output_lines = []
    output_lines.append("=" * 60)
    output_lines.append(f"🔹 文件路径: {args.file_path}")
    output_lines.append(f"🔹 数据形状: {num_rows} 行(数据帧), {num_cols} 列(数据维度)")
    output_lines.append(f"🔹 采样频率 (帧率): {fps} 帧/秒 (Hz)")
    output_lines.append(f"🔹 数据总时长: {duration} 秒")
    output_lines.append(f"🔹 有效数据列数: {num_cols} 种")
    output_lines.append("=" * 100)
    output_lines.append("🔹 列名及中文解析翻译:")
    output_lines.append(f"{'索引':<5} | {'原始列名':<45} | {'中文翻译猜测'}")
    output_lines.append("-" * 100)

    for i, col in enumerate(columns):
        cn_name = translate_column_name(col)
        output_lines.append(f"[{i:03d}] | {col:<45} | {cn_name}")
    
    output_lines.append("=" * 100)

    # 打印到终端
    for line in output_lines:
        print(line)

    # 保存到 TXT 文件
    script_dir = os.path.dirname(os.path.abspath(__file__)) # 获取 See.py 所在目录
    csv_filename = os.path.splitext(os.path.basename(args.file_path))[0]
    out_file_path = os.path.join(script_dir, f"{csv_filename}_分析结果.txt")
    
    try:
        with open(out_file_path, "w", encoding="utf-8") as f:
            f.write("\n".join(output_lines) + "\n")
        print(f"\n✅ 分析结果已自动保存至: {out_file_path}")
    except Exception as e:
        print(f"\n[-] 保存分析结果失败: {e}")

if __name__ == "__main__":
    main()