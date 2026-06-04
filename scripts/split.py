import numpy as np
import pandas as pd
import os
import glob
import re
from typing import Dict, Optional

# ==============================================================================
# 1. 全局配置（根据数据路径和格式修改）
# ==============================================================================
CONFIG = {
    #'input_dir': r'D:\2-研究课题\2-研究课题\myo\myo_data_recordings\滤波后',  # 原始数据目录
    # # 'output_root_dir': r'D:\2-研究课题\2-研究课题\myo\myo_data_recordings\分割后',  # 输出根目录
    # 'input_dir': r'D:\3-思知瑞臂环\串口助手\混合滤波后',  # 原始数据目录
    # 'output_root_dir': r'D:\3-思知瑞臂环\串口助手\混合分割后',  # 输出根目录
    # 'input_dir': r'D:\3-思知瑞臂环\串口助手\波动样本\滤波后',  # 原始数据目录
    # 'output_root_dir': r'D:\3-思知瑞臂环\串口助手\波动样本\分割后',  # 输出根目录
    'input_dir': r'D:\4-OYMotion\oym8CHWave_V1.1-2-g217108b\oym8CHWave_V1.1-2-g217108b\弯举样本\弯举滤波后',  # 原始数据目录
    'output_root_dir': r'D:\4-OYMotion\oym8CHWave_V1.1-2-g217108b\oym8CHWave_V1.1-2-g217108b\弯举样本\弯举分割后',  # 输出根目录
    # 'input_dir': r'D:\3-思知瑞臂环\串口助手\滤波后',  # 原始数据目录
    # 'output_root_dir': r'D:\3-思知瑞臂环\串口助手\分割后',  # 输出根目录
    'file_ext': 'csv',  # 数据格式（仅支持csv）
    'channel_cols': [f'emg{i}' for i in range(1, 9)],  # 8个EMG通道列名（emg1~emg8）
    'original_rpe_col': 'rpe_score',  # 原始疲劳指数列名
    'target_rpe_col': 'fatigue_rating',  # 目标疲劳指数列名（修改后）
    'timestamp_col': 'timestamp',  # 时间戳列名（用于数据验证，可选）
    'split_data_dir': 'split_data'  # 分割后的数据存储目录
}

# RPE等级范围（0-4，与需求一致）
RPE_MIN = 0
RPE_MAX = 4


# ==============================================================================
# 2. 基础工具函数：文件加载、数据验证、信息解析
# ==============================================================================
def load_single_file(file_path: str) -> pd.DataFrame:
    """加载单个CSV数据文件"""
    file_name = os.path.basename(file_path)
    try:
        # 仅支持CSV格式，优先utf-8编码，兼容gbk
        try:
            df = pd.read_csv(file_path, encoding='utf-8')
        except UnicodeDecodeError:
            df = pd.read_csv(file_path, encoding='gbk')

        if len(df) == 0:
            raise RuntimeError("文件无有效数据")

        #print(f"✅ 加载成功：{file_name}（样本数：{len(df)}）")
        return df

    except Exception as e:
        raise RuntimeError(f"加载 {file_name} 失败：{str(e)}")


def validate_file_data(df: pd.DataFrame, file_name: str) -> pd.DataFrame:
    """验证数据必要列，过滤无效样本，并重命名rpe_score列为fatigue_rating"""
    # 验证必要列：8通道 + 原始RPE列
    required_cols = CONFIG['channel_cols'] + [CONFIG['original_rpe_col']]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise RuntimeError(
            f"缺少必要列：{missing_cols}（需包含{CONFIG['channel_cols']}和{CONFIG['original_rpe_col']}（RPE列））")

    # 重命名RPE列为目标列名
    df.rename(columns={CONFIG['original_rpe_col']: CONFIG['target_rpe_col']}, inplace=True)
    #print(f"✅ 已将列名 '{CONFIG['original_rpe_col']}' 改为 '{CONFIG['target_rpe_col']}'")

    # 验证并清理疲劳等级列（仅保留0-4的整数，与需求一致）
    original_count = len(df)
    df[CONFIG['target_rpe_col']] = pd.to_numeric(df[CONFIG['target_rpe_col']], errors='coerce')
    df = df.dropna(subset=[CONFIG['target_rpe_col']])
    df[CONFIG['target_rpe_col']] = df[CONFIG['target_rpe_col']].astype(int)
    df = df[df[CONFIG['target_rpe_col']].between(RPE_MIN, RPE_MAX)]  # 限制RPE范围0-4

    filtered_count = original_count - len(df)
    if filtered_count > 0:
        print(f"⚠️ {file_name}：过滤 {filtered_count} 个无效疲劳等级样本（仅保留{RPE_MIN}-{RPE_MAX}的整数）")
    if len(df) == 0:
        raise RuntimeError("过滤后无有效样本，跳过文件")

    # 验证EMG通道数据（确保为数值型）
    for channel in CONFIG['channel_cols']:
        df[channel] = pd.to_numeric(df[channel], errors='coerce')
        # 删除通道数据全为NaN的样本
        df = df.dropna(subset=[channel])

    print(f"✅ {file_name} 数据验证完成，有效样本数：{len(df)}")
    return df


def parse_filename_info(file_name: str) -> Dict[str, str]:
    """解析输入文件名，提取关键信息：波动值（纯数字）、重量（如2.5）、动作（英文缩写，如a=弯举）"""
    # 输入文件名格式示例：emg_rpe_matched_myo_9_2.5kg_弯举_exp1_20251121_212711_波动01.csv
    file_prefix = os.path.splitext(file_name)[0]
    parts = file_prefix.split('_')  # 按下划线分割

    # 初始化默认值
    info = {
        'fluctuation': '1',  # 波动值（默认1，提取纯数字）
        'weight': '2.5',     # 重量（默认2.5）
        'action': 'a'        # 动作（默认a=弯举）
    }

    # 提取波动值（匹配含"波动"的部分，如波动01→01→1，波动2→2）
    for part in parts:
        if '波动' in part:
            # 提取波动部分中的纯数字
            fluctuation_num = re.findall(r'\d+', part)
            if fluctuation_num:
                info['fluctuation'] = fluctuation_num[0].lstrip('0')  # 去除前导零，如01→1
                if info['fluctuation'] == '':  # 处理00→0的情况
                    info['fluctuation'] = '0'
            break

    # 提取重量（匹配含kg的部分，如2.5kg→2.5）
    for part in parts:
        if 'kg' in part:
            weight_num = re.findall(r'[\d\.]+', part)
            if weight_num:
                info['weight'] = weight_num[0]
            break

    # 提取动作（中文动作名映射为英文缩写，可根据实际动作扩展）
    action_mapping = {
        '弯举': 'a',
        '握持': 'b',
        '混合': 'c',
    }
    chinese_parts = [p for p in parts if any('\u4e00' <= c <= '\u9fff' for c in p)]
    chinese_action = chinese_parts[0] if chinese_parts else '弯举'
    info['action'] = action_mapping.get(chinese_action, 'a')  # 默认为a（弯举）

    print(f"📊 解析文件名信息：波动={info['fluctuation']} | 重量={info['weight']} | 动作={info['action']}（{chinese_action}）")
    return info


# ==============================================================================
# 3. 核心功能：按RPE等级分割并保存数据（文件名中的数字为RPE值）
# ==============================================================================
def split_and_save_by_rpe(df: pd.DataFrame, file_name: str) -> None:
    """按RPE等级（0-4）分割数据，文件名中的数字为RPE值（如1_2.5_a_fatigue_0_data.csv中的0是RPE值）"""
    # 解析文件名关键信息
    file_info = parse_filename_info(file_name)
    fluctuation = file_info['fluctuation']  # 波动值（纯数字）
    weight = file_info['weight']            # 重量（如2.5）
    action = file_info['action']            # 动作缩写（如a=弯举）

    # 创建输出目录（格式：波动_重量_动作，如1_2.5_a）
    dir_name = f"{fluctuation}_{weight}_{action}"
    split_dir = os.path.join(CONFIG['output_root_dir'], CONFIG['split_data_dir'], dir_name)
    os.makedirs(split_dir, exist_ok=True)

    # 按RPE等级（0-4）分割并保存，每个RPE等级生成一个文件
    for rpe_value in range(RPE_MIN, RPE_MAX + 1):
        # 筛选当前RPE等级的数据
        rpe_data = df[df[CONFIG['target_rpe_col']] == rpe_value].copy().reset_index(drop=True)
        if rpe_data.empty:
            print(f"  ⚠️ RPE_{rpe_value}：无对应数据，跳过保存")
            continue

        # 自定义输出文件名（格式：波动_重量_动作_fatigue_RPE值_data.csv，如1_2.5_a_fatigue_0_data.csv）
        output_filename = f"{fluctuation}_{weight}_{action}_fatigue_{rpe_value}_data.csv"
        output_path = os.path.join(split_dir, output_filename)

        # 保存文件（已包含重命名后的fatigue_rating列）
        rpe_data.to_csv(output_path, index=False, encoding='gbk')  # gbk编码兼容中文
        print(f"  💾 保存成功：{output_filename}（样本数：{len(rpe_data)}）")

    # 统计分割结果
    has_data_rpe = [rpe for rpe in range(RPE_MIN, RPE_MAX + 1) if not df[df[CONFIG['target_rpe_col']] == rpe].empty]
    print(f"\n🎉 分割完成！有数据的RPE等级：{sorted(has_data_rpe)}（共{len(has_data_rpe)}个）")
    #print(f"📁 分割文件保存目录：{os.path.abspath(split_dir)}")


# ==============================================================================
# 4. 主函数：批量处理所有文件
# ==============================================================================
def main():
    print("=" * 80)
    print(f"EMG数据按RPE等级分割工具（RPE范围{RPE_MIN}-{RPE_MAX}）")
    print("目录格式：波动_重量_动作（如1_2.5_a） | 文件格式：波动_重量_动作_fatigue_RPE值_data.csv")
    print("文件名中的数字=RPE等级（如1_2.5_a_fatigue_0_data.csv中的0是RPE值）")
    print("=" * 80)
    for key, val in CONFIG.items():
        print(f"  {key}: {val}")
    print("=" * 80)

    try:
        # 查找所有CSV文件
        file_pattern = os.path.join(CONFIG['input_dir'], f"*.{CONFIG['file_ext']}")
        file_paths = glob.glob(file_pattern)

        if len(file_paths) == 0:
            raise RuntimeError(f"目录 {CONFIG['input_dir']} 中无 {CONFIG['file_ext']} 文件")

        print(f"\n📂 发现 {len(file_paths)} 个文件：{[os.path.basename(p) for p in file_paths]}")

        # 逐个文件处理
        for file_path in file_paths:
            file_name = os.path.basename(file_path)
            try:
                print(f"\n{'=' * 60}")
                print(f"开始处理文件：{file_name}")
                print(f"{'=' * 60}")

                # 步骤1：加载文件
                raw_df = load_single_file(file_path)
                # 步骤2：验证数据并修改列名
                valid_df = validate_file_data(raw_df, file_name)
                # 步骤3：按RPE等级分割并保存（文件名中的数字为RPE值）
                split_and_save_by_rpe(valid_df, file_name)

            except Exception as e:
                print(f"\n❌ {file_name} 处理失败：{str(e)}，继续下一个文件")
                continue

        # 整体总结
        total_files = len(file_paths)
        print(f"\n" + "=" * 80)
        print(f"批量处理完成！共处理 {total_files} 个文件")
        print(f"📁 分割数据根目录：{os.path.abspath(os.path.join(CONFIG['output_root_dir'], CONFIG['split_data_dir']))}")
        print(f"📋 目录格式：波动_重量_动作（如1_2.5_a）")
        print(f"📋 文件格式：波动_重量_动作_fatigue_RPE值_data.csv（如1_2.5_a_fatigue_0_data.csv）")
        print(f"📋 文件名说明：最后的数字是RPE等级（{RPE_MIN}-{RPE_MAX}），对应原rpe_score列的值")
        print(f"📋 列名修改：rpe_score → fatigue_rating")
        print("=" * 80)

    except Exception as e:
        print(f"\n❌ 程序执行出错：{str(e)}")


if __name__ == "__main__":
    # 首次运行需安装依赖（取消注释执行）
    # import subprocess
    # import sys
    # subprocess.check_call([sys.executable, "-m", "pip", "install", "numpy", "pandas"])
    main()