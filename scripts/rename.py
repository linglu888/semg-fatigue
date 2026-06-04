import os
import re
import shutil
import csv
from pathlib import Path


# INPUT_FOLDER = r"D:\3-思知瑞臂环\串口助手\原始数据"
# OUTPUT_FOLDER = r"D:\3-思知瑞臂环\串口助手\混合样本"
INPUT_FOLDER = r"D:\4-OYMotion\oym8CHWave_V1.1-2-g217108b\oym8CHWave_V1.1-2-g217108b\emgdata"
OUTPUT_FOLDER = r"D:\4-OYMotion\oym8CHWave_V1.1-2-g217108b\oym8CHWave_V1.1-2-g217108b\弯举样本"
FILE_SUFFIX = ".csv"
# 是否保留原文件（True=复制并重命名，False=直接重命名）
KEEP_ORIGINAL_FILE = True

# 数字范围（支持0-99）
MIN_NUM = 0
MAX_NUM = 99

# 目标文件的完整匹配正则（仅处理完全符合该格式的文件）
# 匹配：emg_rpe_matched_si_数字_重量_动作.csv（数字0-99，重量支持小数，动作支持中文/字母）
# TARGET_FILE_PATTERN = r"^emg_rpe_matched_si_\d{1,2}_[\d\.]+_.+%s$" % FILE_SUFFIX
TARGET_FILE_PATTERN = r"^emg_rpe_matched_oy_\d{1,2}_[\d\.]+_.+%s$" % FILE_SUFFIX
# 指定仅处理的动作类型（精准匹配）
TARGET_ACTION = "弯举"


# -------------------------------------------------------------------------------
def convert_timestamp_unit(file_path):
    """
    将CSV文件中timestamp列的数值从毫秒(ms)转换为秒(s)，直接覆盖原列
    :param file_path: CSV文件路径
    """
    try:
        # 读取CSV并修改timestamp列
        rows = []
        header_idx = -1  # 记录timestamp列的索引
        with open(file_path, 'r', newline='', encoding='utf-8') as f:
            reader = csv.reader(f)
            for row_idx, row in enumerate(reader):
                if row_idx == 0:
                    # 查找timestamp列的索引
                    if "timestamp" in row:
                        header_idx = row.index("timestamp")
                        rows.append(row)  # 保留表头
                    else:
                        print(f"⚠️  文件{os.path.basename(file_path)}未找到timestamp列，跳过单位转换")
                        return False
                else:
                    # 处理数据行：timestamp列转秒（ms/1000）
                    if header_idx != -1 and len(row) > header_idx and row[header_idx].strip():
                        try:
                            # 转换为浮点数（保留足够精度）
                            ms_value = float(row[header_idx])
                            s_value = ms_value / 1000.0
                            row[header_idx] = s_value  # 直接覆盖原数据
                        except ValueError:
                            # 非数字值跳过（如空值）
                            pass
                    rows.append(row)

        # 将修改后的数据写回文件（覆盖原文件）
        with open(file_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerows(rows)

        print(f"✅ 时间戳单位转换完成：{os.path.basename(file_path)}（ms→s）")
        return True
    except Exception as e:
        print(f"❌ 时间戳单位转换失败：{os.path.basename(file_path)} → {str(e)}")
        return False


def get_file_info(old_filename):
    """
    解析旧文件名，提取关键信息：
    输入：emg_rpe_matched_si_0_2.5_弯举.csv
    输出：(数字部分, 重量值, 动作类型, 波动编号) → (0, "2.5", "弯举", "00")
    """
    # 移除文件后缀
    filename_no_ext = os.path.splitext(old_filename)[0]

    # 正则匹配核心字段：si_数字_重量_动作（数字支持0-99的两位数）
    #pattern = r"emg_rpe_matched_si_(\d{1,2})_([\d\.]+)_(.+)"
    pattern = r"emg_rpe_matched_oy_(\d{1,2})_([\d\.]+)_(.+)"
    match = re.search(pattern, filename_no_ext, re.IGNORECASE)
    # 此处无需再判断match，因为外层已做完全匹配校验
    num_part = int(match.group(1))  # 数字部分（0-99）
    weight_part = match.group(2)  # 重量值（如2.5、5.0、10）
    action_part = match.group(3)  # 动作类型（如弯举、深蹲）

    # 自动生成两位格式的波动编号（0→00，1→01，9→09，10→10，99→99）
    wave_num = f"{num_part:02d}"

    return num_part, weight_part, action_part, wave_num


def batch_rename_files():
    """批量重命名文件主函数"""
    # 创建输出目录
    Path(OUTPUT_FOLDER).mkdir(exist_ok=True)

    # 统计变量
    success_count = 0
    fail_count = 0
    skip_count = 0
    convert_success = 0
    convert_fail = 0
    fail_list = []
    skip_list = []
    converted_files = []  # 记录已重命名的文件路径，用于后续单位转换

    # 编译正则表达式（提升匹配效率）
    target_regex = re.compile(TARGET_FILE_PATTERN, re.IGNORECASE)

    # 遍历目录下所有文件
    for old_filename in os.listdir(INPUT_FOLDER):
        old_filepath = os.path.join(INPUT_FOLDER, old_filename)

        # 跳过文件夹（仅处理文件）
        if os.path.isdir(old_filepath):
            skip_list.append(f"[{old_filename}] - 是文件夹，跳过")
            skip_count += 1
            continue

        # 第一步：完全匹配目标文件格式，不匹配则直接跳过（不报错）
        if not target_regex.match(old_filename):
            skip_list.append(f"[{old_filename}] - 非目标格式文件，跳过")
            skip_count += 1
            continue

        try:
            # 解析旧文件名（自动生成波动编号）
            num_part, weight_part, action_part, wave_num = get_file_info(old_filename)

            # 新增：仅处理动作类型为「弯举」的文件，其他直接跳过
            if action_part != TARGET_ACTION:
                skip_list.append(f"[{old_filename}] - 动作类型为{action_part}，仅处理{TARGET_ACTION}，跳过")
                skip_count += 1
                continue

            # 生成新文件名
            new_filename = f"{weight_part}kg_{action_part}_波动{wave_num}{FILE_SUFFIX}"
            new_filepath = os.path.join(OUTPUT_FOLDER, new_filename)

            # 处理文件（复制/重命名）
            if KEEP_ORIGINAL_FILE:
                # 复制并重命名（保留原文件）
                shutil.copy2(old_filepath, new_filepath)
                print(f"✅ 复制并重命名成功：{old_filename} → {new_filename}")
            else:
                # 直接重命名（移动文件）
                os.rename(old_filepath, new_filepath)
                print(f"✅ 直接重命名成功：{old_filename} → {new_filename}")

            success_count += 1
            converted_files.append(new_filepath)  # 记录重命名后的文件路径

        except Exception as e:
            # 仅记录目标格式文件的处理失败（非目标文件已跳过）
            error_msg = f"❌ 处理失败：{old_filename} → {str(e)}"
            print(error_msg)
            fail_count += 1
            fail_list.append(error_msg)

    # # 新增：对重命名后的文件进行timestamp单位转换（ms→s）
    # print("\n" + "-" * 80)
    # print("开始转换timestamp列单位（ms→s）...")
    # for file_path in converted_files:
    #     if convert_timestamp_unit(file_path):
    #         convert_success += 1
    #     else:
    #         convert_fail += 1

    # 输出统计结果
    print("\n" + "=" * 80)
    print(f"EMG文件批量重命名完成！（仅处理动作类型：{TARGET_ACTION}）")
    print(f"总扫描文件数：{success_count + fail_count + skip_count}")
    print(f"重命名成功：{success_count} 个")
    print(f"重命名失败（目标格式但处理出错）：{fail_count} 个")
    print(f"跳过（非目标格式/非{TARGET_ACTION}动作/文件夹）：{skip_count} 个")
    # print(f"\n时间戳单位转换结果：")
    # print(f"转换成功：{convert_success} 个")
    # print(f"转换失败：{convert_fail} 个")

    # 可选：打印跳过的文件列表（如需查看可取消注释）
    # if skip_list:
    #     print(f"\n跳过的文件详情：")
    #     for msg in skip_list:
    #         print(f"  - {msg}")

    if fail_list:
        print(f"\n重命名失败详情：")
        for msg in fail_list:
            print(f"  - {msg}")
    print("=" * 80)


if __name__ == "__main__":
    # 打印配置信息
    print("=" * 80)
    # print(f"原文件目录：{INPUT_FOLDER}")
    # print(f"目标目录：{OUTPUT_FOLDER}")
    #print(f"仅处理格式：emg_rpe_matched_si_数字_重量_动作.csv（数字0-99，重量支持小数）")
    print(f"仅处理动作：{TARGET_ACTION}")  # 新增：打印指定动作
    #print(f"波动编号规则：数字0→00，1-9→01-09，10-99→10-99（自动生成）")
    print(f"处理方式：{'复制并重命名（保留原文件）' if KEEP_ORIGINAL_FILE else '直接重命名（移动文件）'}")
    #print(f"额外处理：timestamp列单位从毫秒(ms)转换为秒(s)，直接覆盖原数据")
    #print("=" * 80 + "\n")

    # 执行批量重命名
    batch_rename_files()