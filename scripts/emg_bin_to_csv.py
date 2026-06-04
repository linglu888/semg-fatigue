"""
将 8 通道 .bin EMG 原始数据批量转换为 .csv，并可按文件配置数据开始记录时间以生成绝对时间戳列。

用法:
    python scripts/emg_bin_to_csv.py

在下方 RECORDING_START_TIMES 或 recording_start_times.json 中为需要绝对时间的文件填写开始时间；
未配置的文件仅输出相对时间列 Time(sec)。
"""

from __future__ import annotations

import csv
import glob
import json
import os
from datetime import datetime, timedelta
from typing import Dict, Optional, Union

# 支持的绝对时间输入格式（按顺序尝试解析）
_DATETIME_FORMATS = (
    "%Y-%m-%d %H:%M:%S.%f",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S.%f",
    "%Y-%m-%dT%H:%M:%S",
    "%Y/%m/%d %H:%M:%S.%f",
    "%Y/%m/%d %H:%M:%S",
)


def parse_recording_start_time(time_str: str) -> datetime:
    """
    解析数据开始记录时间字符串。

    Args:
        time_str: 如 "2025-06-04 10:30:00" 或 "2025-06-04 10:30:00.123"

    Raises:
        ValueError: 无法解析
    """
    text = time_str.strip()
    for fmt in _DATETIME_FORMATS:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    raise ValueError(
        f"无法解析开始记录时间: {time_str!r}，"
        f"请使用例如 2025-06-04 10:30:00 或 2025-06-04 10:30:00.123"
    )


def load_recording_start_times(config_path: str) -> Dict[str, datetime]:
    """
    从 JSON 文件加载各 .bin 文件的开始记录时间。

    JSON 格式示例（键为 .bin 文件名，不含路径）:
    {
        "session_001.bin": "2025-06-04 10:30:00",
        "session_002.bin": "2025-06-04 14:15:30.500"
    }

    以 "_" 开头的键会被忽略（可用于注释字段）。
    """
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"开始时间配置文件不存在: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if not isinstance(raw, dict):
        raise ValueError("配置文件根节点必须是 JSON 对象")

    result: Dict[str, datetime] = {}
    for key, value in raw.items():
        if str(key).startswith("_"):
            continue
        if not isinstance(value, str):
            raise ValueError(f"键 {key!r} 的值必须是时间字符串")
        result[str(key)] = parse_recording_start_time(value)
    return result


def _lookup_start_time(
    bin_file: str,
    recording_start_times: Optional[Dict[str, datetime]],
) -> Optional[datetime]:
    """按 .bin 文件名（basename）查找开始记录时间。"""
    if not recording_start_times:
        return None

    basename = os.path.basename(bin_file)
    if basename in recording_start_times:
        return recording_start_times[basename]

    # 兼容仅写文件名主干（无 .bin 后缀）
    stem = os.path.splitext(basename)[0]
    for key, dt in recording_start_times.items():
        if os.path.splitext(key)[0] == stem:
            return dt
    return None


def read_8channel_bin_file(file_path: str) -> dict:
    """
    读取包含 8 个通道的 .bin 文件，每个通道为 8bit 无符号字节。

    Returns:
        dict: {0: [...], ..., 7: [...]}
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")

    if not file_path.lower().endswith(".bin"):
        print(f"警告: {file_path} 不是 .bin 后缀文件")

    channel_data = {i: [] for i in range(8)}

    try:
        with open(file_path, "rb") as f:
            while True:
                byte_group = f.read(8)
                if not byte_group:
                    break
                for channel_idx, byte_value in enumerate(byte_group):
                    channel_data[channel_idx].append(byte_value)
        return channel_data

    except PermissionError:
        raise PermissionError(f"无读取权限: {file_path}")
    except Exception as e:
        raise Exception(f"读取失败: {e}") from e


def save_emg_to_csv(
    channel_data: dict,
    output_csv_path: str,
    sample_rate: int = 1000,
    recording_start_time: Optional[datetime] = None,
) -> None:
    """
    将 8 通道 EMG 数据保存为 CSV。

    列说明:
        Time(sec)       — 相对时间（秒），从 0 起算
        Absolute_Time   — 仅当提供 recording_start_time 时写入，为墙钟时间 ISO 字符串
        emg1 .. emg8    — 各通道采样值

    Args:
        channel_data: 8 通道数据字典
        output_csv_path: 输出 CSV 路径
        sample_rate: 采样率 (Hz)
        recording_start_time: 该段数据开始记录的时刻；为 None 时不写绝对时间列
    """
    data_lengths = [len(channel_data[i]) for i in range(8)]
    if len(set(data_lengths)) > 1:
        raise ValueError(f"通道数据长度不一致: {data_lengths}")
    total_samples = data_lengths[0]

    time_step = 1.0 / sample_rate
    use_absolute = recording_start_time is not None

    fieldnames = ["Time(sec)"]
    if use_absolute:
        fieldnames.append("Absolute_Time")
    fieldnames.extend([f"emg{i + 1}" for i in range(8)])

    try:
        with open(output_csv_path, "w", newline="", encoding="utf-8") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()

            for sample_idx in range(total_samples):
                timestamp = round(sample_idx * time_step, 3)
                row_data: Dict[str, Union[float, int, str]] = {"Time(sec)": timestamp}

                if use_absolute:
                    assert recording_start_time is not None
                    abs_dt = recording_start_time + timedelta(seconds=timestamp)
                    # 毫秒精度，与相对时间 0.001s 步长一致
                    row_data["Absolute_Time"] = abs_dt.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

                for channel_idx in range(8):
                    row_data[f"emg{channel_idx + 1}"] = channel_data[channel_idx][sample_idx]

                writer.writerow(row_data)

        abs_note = ""
        if use_absolute:
            abs_note = f" | 开始记录: {recording_start_time.strftime('%Y-%m-%d %H:%M:%S')}"
        print(f"CSV 已保存: {output_csv_path}")
        print(f"   数据总点数: {total_samples} | 相对时间: 0 ~ {timestamp} 秒{abs_note}\n")

    except OSError as e:
        raise OSError(f"写入 CSV 文件失败: {e}") from e
    except Exception as e:
        raise Exception(f"处理数据时出错: {e}") from e


def batch_process_bin_files(
    input_dir: str,
    sample_rate: int = 1000,
    recording_start_times: Optional[Dict[str, datetime]] = None,
) -> tuple:
    """
    批量处理目录下所有 .bin 文件。

    Args:
        input_dir: 输入目录
        sample_rate: 采样率
        recording_start_times: 可选，键为 .bin 文件名 -> 开始记录 datetime；
                               未出现在映射中的文件不生成 Absolute_Time 列

    Returns:
        (成功数, 失败数)
    """
    if not os.path.isdir(input_dir):
        raise NotADirectoryError(f"指定的目录不存在: {input_dir}")

    bin_files = glob.glob(os.path.join(input_dir, "*.bin"))
    if not bin_files:
        print(f"在目录 {input_dir} 中未找到任何 .bin 文件")
        return (0, 0)

    success_count = 0
    fail_count = 0
    failed_files = []

    configured = len(recording_start_times) if recording_start_times else 0
    print(f"找到 {len(bin_files)} 个 .bin 文件，开始批量处理...")
    if configured:
        print(f"已配置开始记录时间的文件数: {configured}\n")
    else:
        print("未配置开始记录时间，所有 CSV 仅含相对时间列 Time(sec)\n")

    for bin_file in bin_files:
        try:
            name = os.path.basename(bin_file)
            print(f"正在处理: {name}")

            csv_file = os.path.splitext(bin_file)[0] + ".csv"
            emg_channels = read_8channel_bin_file(bin_file)
            start_time = _lookup_start_time(bin_file, recording_start_times)

            if start_time is not None:
                print(f"   -> 使用开始记录时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
            else:
                print("   -> 无开始记录时间配置，跳过 Absolute_Time 列")

            save_emg_to_csv(
                emg_channels,
                csv_file,
                sample_rate,
                recording_start_time=start_time,
            )
            success_count += 1

        except Exception as e:
            fail_count += 1
            failed_files.append((bin_file, str(e)))
            print(f"处理失败: {os.path.basename(bin_file)} | 错误: {e}\n")

    print("=" * 50)
    print("批量处理完成")
    print(f"   总文件数: {len(bin_files)}")
    print(f"   成功: {success_count} | 失败: {fail_count}")

    if failed_files:
        print("\n失败文件列表:")
        for file, error in failed_files:
            print(f"   - {os.path.basename(file)}: {error}")

    return (success_count, fail_count)


def merge_start_time_configs(
    inline: Optional[Dict[str, str]] = None,
    json_path: Optional[str] = None,
) -> Dict[str, datetime]:
    """合并代码内字典与 JSON 配置文件（JSON 中的项可覆盖 inline）。"""
    merged: Dict[str, datetime] = {}
    if inline:
        for name, time_str in inline.items():
            if str(name).startswith("_"):
                continue
            merged[str(name)] = parse_recording_start_time(time_str)
    if json_path and os.path.isfile(json_path):
        merged.update(load_recording_start_times(json_path))
    return merged


if __name__ == "__main__":
    # ---------- 批量处理目录 ----------
    INPUT_DIRECTORY = (
        r"D:\4-OYMotion\oym8CHWave_V1.1-2-g217108b"
        r"\oym8CHWave_V1.1-2-g217108b\emgdata"
    )
    SAMPLE_RATE = 1000

    # ---------- 方式一：在代码里为指定 .bin 填写开始记录时间（可选）----------
    # 键必须是 .bin 文件名（不含路径）；未列出的文件不写 Absolute_Time 列
    RECORDING_START_TIMES: Dict[str, str] = {
        # "example_session.bin": "2025-06-04 10:30:00",
        "emg_oy_13_1.5_弯举.bin": "2026-06-04 16:48:57",
    }

    # ---------- 方式二：JSON 配置文件（可选，与方式一合并，JSON 优先）----------
    # 可复制 recording_start_times.example.json 为 recording_start_times.json 后编辑
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    RECORDING_START_TIMES_JSON = os.path.join(SCRIPT_DIR, "recording_start_times.json")

    try:
        start_times = merge_start_time_configs(
            inline=RECORDING_START_TIMES or None,
            json_path=RECORDING_START_TIMES_JSON,
        )
        success, fail = batch_process_bin_files(
            INPUT_DIRECTORY,
            SAMPLE_RATE,
            recording_start_times=start_times if start_times else None,
        )
    except Exception as e:
        print(f"批量处理程序执行失败: {e}")
        raise SystemExit(1) from e

    raise SystemExit(0 if fail == 0 else 1)
