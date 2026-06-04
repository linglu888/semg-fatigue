import csv
import os
from datetime import datetime
from typing import List, Optional, Tuple

# EMG / RPE 绝对时间列名（按优先级）；相对时间列名固定
EMG_ABSOLUTE_TIME_COLUMNS = ("Absolute_Time", "绝对时间")
EMG_RELATIVE_TIME_COLUMN = "Time(sec)"
RPE_ABSOLUTE_TIME_COLUMNS = (
    "绝对时间戳",
    "绝对时间戳(ms)",
    "Absolute_Time",
    "绝对时间",
)
RPE_RELATIVE_TIME_COLUMN = "相对时间戳(ms)"

_ABSOLUTE_DATETIME_FORMATS = (
    "%Y-%m-%d %H:%M:%S.%f",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S.%f",
    "%Y-%m-%dT%H:%M:%S",
    "%Y/%m/%d %H:%M:%S.%f",
    "%Y/%m/%d %H:%M:%S",
)


def _pick_column(fieldnames: Optional[List[str]], candidates: Tuple[str, ...]) -> Optional[str]:
    if not fieldnames:
        return None
    for name in candidates:
        if name in fieldnames:
            return name
    return None


def parse_absolute_time_to_epoch_seconds(value) -> float:
    """将绝对时间（ISO 字符串或 Unix 毫秒/秒）转为 epoch 秒（float）。"""
    if value is None or (isinstance(value, str) and not value.strip()):
        raise ValueError("空绝对时间")

    text = str(value).strip()
    try:
        num = float(text)
        if num >= 1e12:
            return num / 1000.0
        if num >= 1e9:
            return num
    except ValueError:
        pass

    for fmt in _ABSOLUTE_DATETIME_FORMATS:
        try:
            return datetime.strptime(text, fmt).timestamp()
        except ValueError:
            continue
    raise ValueError(f"无法解析绝对时间: {value!r}")


def load_rpe_data(rpe_file_path):
    """
    读取 RPE 数据；同时解析相对时间戳与绝对时间戳（若列存在）。

    返回 (rpe_data, timestamp_mode)，timestamp_mode 表示是否具备绝对时间列。
    过滤边界由 compute_rpe_filter_bounds 在确定 match_mode 后计算。
    """
    rpe_data = []
    timestamp_mode = "relative"

    try:
        with open(rpe_file_path, 'r', encoding='gbk', errors='ignore') as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames or []
            abs_col = _pick_column(fieldnames, RPE_ABSOLUTE_TIME_COLUMNS)
            rel_col = RPE_RELATIVE_TIME_COLUMN

            if abs_col:
                timestamp_mode = "absolute"
                print(f"[信息] RPE 检测到绝对时间列: {abs_col}")
            if rel_col in fieldnames:
                print(f"[信息] RPE 相对时间列: {rel_col}")
            elif not abs_col:
                print(f"[错误] RPE 文件缺少时间戳列（需要绝对或 {rel_col}）")
                return None, "relative"

            for row in reader:
                if any(keyword in str(row.values()) for keyword in
                       ["记录开始", "记录结束", "RPE开始时间", "RPE结束时间"]):
                    continue

                try:
                    rpe_score = int(row["rpe_score"])
                except (KeyError, ValueError, TypeError):
                    print(f"[警告] 跳过无效RPE行: {row}")
                    continue

                rel_ts_s = None
                if rel_col in row and str(row.get(rel_col, "")).strip():
                    try:
                        rel_ts_ms = int(float(row[rel_col]))
                        rel_ts_s = rel_ts_ms / 1000.0
                    except (ValueError, TypeError):
                        pass

                abs_ts_s = None
                if abs_col and str(row.get(abs_col, "")).strip():
                    try:
                        abs_ts_s = parse_absolute_time_to_epoch_seconds(row[abs_col])
                    except ValueError:
                        print(f"[警告] RPE 绝对时间解析失败，该行仅用相对时间: {row.get(abs_col)}")

                if rel_ts_s is None and abs_ts_s is None:
                    print(f"[警告] 跳过无有效时间戳的RPE行: {row}")
                    continue

                rpe_data.append({
                    "relative_timestamp_s": rel_ts_s,
                    "absolute_timestamp_s": abs_ts_s,
                    "rpe_score": rpe_score,
                })

        if not rpe_data:
            return None, timestamp_mode

        return rpe_data, timestamp_mode

    except Exception as e:
        print(f"[错误] 读取RPE文件失败: {rpe_file_path} → {str(e)}")
        return None, "relative"


def _apply_rpe_match_timestamps(rpe_data, match_mode: str) -> None:
    """按匹配模式为每条 RPE 设置用于比较/排序的 timestamp_s，丢弃无有效时间的行。"""
    valid = []
    for rpe in rpe_data:
        if match_mode == "absolute":
            ts = rpe.get("absolute_timestamp_s")
        else:
            ts = rpe.get("relative_timestamp_s")
        if ts is not None:
            rpe["timestamp_s"] = ts
            valid.append(rpe)
    rpe_data[:] = valid
    rpe_data.sort(key=lambda x: x["timestamp_s"])


def compute_rpe_filter_bounds(rpe_data, rpe_file_path: str, match_mode: str):
    """按匹配模式计算过滤边界：第二个 0 分、最后一个 4 分（规则不变）。"""
    _apply_rpe_match_timestamps(rpe_data, match_mode)

    zero_timestamps = []
    four_timestamps = []
    for rpe in rpe_data:
        ts = rpe["timestamp_s"]
        if ts is None:
            continue
        if rpe["rpe_score"] == 0:
            zero_timestamps.append(ts)
        elif rpe["rpe_score"] == 4:
            four_timestamps.append(ts)

    filter_start_ts = None
    filter_end_ts = None

    if len(zero_timestamps) >= 2:
        zero_timestamps.sort()
        filter_start_ts = zero_timestamps[1]
        print(f"[信息] RPE过滤起始时间（{match_mode}，秒）: {filter_start_ts}")
    else:
        print(f"[警告] RPE文件{os.path.basename(rpe_file_path)}中0分数量不足2个，无法确定过滤起始点")

    if four_timestamps:
        four_timestamps.sort()
        filter_end_ts = four_timestamps[-1]
        print(f"[信息] RPE过滤结束时间（{match_mode}，秒）: {filter_end_ts}")
    else:
        print(f"[警告] RPE文件{os.path.basename(rpe_file_path)}中未找到4分，无法确定过滤结束点")

    return filter_start_ts, filter_end_ts


def load_emg_data(emg_file_path):
    """
    读取 EMG 数据：Time(sec) 重命名为 timestamp（用于输出）；
    匹配用 match_timestamp_s（有 Absolute_Time 等绝对列时优先，否则同相对秒）。

    返回 (emg_data, emg_headers, timestamp_mode)。
    """
    emg_data = []
    emg_headers = []
    timestamp_mode = "relative"

    try:
        with open(emg_file_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            emg_headers = list(reader.fieldnames or [])
            abs_col = _pick_column(emg_headers, EMG_ABSOLUTE_TIME_COLUMNS)
            has_relative = EMG_RELATIVE_TIME_COLUMN in emg_headers

            has_absolute = abs_col is not None
            if has_absolute:
                timestamp_mode = "absolute"
                print(f"[信息] EMG 检测到绝对时间列: {abs_col}")
            if not has_relative:
                print(f"[错误] EMG 文件缺少 {EMG_RELATIVE_TIME_COLUMN} 列")
                return None, None, "relative"

            if EMG_RELATIVE_TIME_COLUMN in emg_headers:
                ts_idx = emg_headers.index(EMG_RELATIVE_TIME_COLUMN)
                emg_headers[ts_idx] = "timestamp"

            for row in reader:
                if EMG_RELATIVE_TIME_COLUMN in row:
                    row["timestamp"] = row.pop(EMG_RELATIVE_TIME_COLUMN)

                try:
                    row["timestamp"] = float(row["timestamp"])
                except (ValueError, TypeError):
                    print(f"[警告] EMG行相对时间戳格式错误，跳过: {row}")
                    continue

                abs_ts_s = None
                if has_absolute and row.get(abs_col, "").strip():
                    try:
                        abs_ts_s = parse_absolute_time_to_epoch_seconds(row[abs_col])
                    except ValueError:
                        print(f"[警告] EMG行绝对时间解析失败: {row.get(abs_col)}")
                row["absolute_timestamp_s"] = abs_ts_s
                row["relative_timestamp_s"] = row["timestamp"]

                emg_data.append(row)

        print(f"[信息] 加载EMG数据: {len(emg_data)}条有效记录")
        if emg_data and emg_headers:
            return emg_data, emg_headers, timestamp_mode
        return None, None, "relative"

    except Exception as e:
        print(f"[错误] 读取EMG文件失败: {emg_file_path} → {str(e)}")
        return None, None, "relative"


def _resolve_match_mode(emg_mode: str, rpe_mode: str, rpe_data, emg_data) -> str:
    """两侧均有绝对时间列且数据可解析时用绝对时间，否则用相对时间。"""
    if emg_mode != "absolute" or rpe_mode != "absolute":
        if emg_mode == "absolute" or rpe_mode == "absolute":
            print("[信息] EMG/RPE 仅一侧有绝对时间列，匹配与过滤统一使用相对时间戳")
        return "relative"

    rpe_has_abs = any(r.get("absolute_timestamp_s") is not None for r in rpe_data)
    emg_has_abs = any(r.get("absolute_timestamp_s") is not None for r in emg_data)
    if rpe_has_abs and emg_has_abs:
        return "absolute"

    print("[信息] 绝对时间列存在但无有效数据，回退使用相对时间戳")
    return "relative"


def filter_emg_by_rpe_timestamps(
    emg_data, rpe_data, filter_start_ts, filter_end_ts, match_mode: str = "relative"
):
    """基于 RPE 时间戳范围过滤 EMG，并匹配 RPE 评分（绝对或相对时间域一致）。"""
    filtered_matched_data = []

    if filter_start_ts is None or filter_end_ts is None:
        print("[警告] 过滤关键时间戳不完整，跳过EMG数据过滤和匹配")
        return filtered_matched_data

    if not rpe_data:
        print("[警告] 无有效RPE数据，无法匹配")
        return filtered_matched_data

    print(f"[信息] 匹配时间模式: {match_mode}")

    for emg_row in emg_data:
        if match_mode == "absolute":
            emg_ts = emg_row.get("absolute_timestamp_s")
        else:
            emg_ts = emg_row.get("relative_timestamp_s")

        if emg_ts is None:
            continue

        if not (filter_start_ts <= emg_ts <= filter_end_ts):
            continue

        best_rpe = None
        for rpe in reversed(rpe_data):
            if rpe["timestamp_s"] <= emg_ts:
                best_rpe = rpe
                break

        if best_rpe:
            emg_row["rpe_score"] = str(best_rpe["rpe_score"])
            out_row = {
                k: v
                for k, v in emg_row.items()
                if k not in ("absolute_timestamp_s", "relative_timestamp_s")
            }
            filtered_matched_data.append(out_row)

    print(f"[信息] EMG数据处理完成：原始{len(emg_data)}条 → 过滤匹配后{len(filtered_matched_data)}条")
    return filtered_matched_data


def save_matched_data(matched_emg_data, emg_headers, emg_file_path, output_folder):
    """保存关联数据（GBK编码），仅新增rpe_score列"""
    try:
        # 生成输出文件名
        emg_filename = os.path.basename(emg_file_path)
        output_filename = emg_filename.replace("emg_", "emg_rpe_matched_")
        output_path = os.path.join(output_folder, output_filename)

        # 仅新增rpe_score列到表头末尾
        new_headers = emg_headers.copy()
        if "rpe_score" not in new_headers:
            new_headers.append("rpe_score")

        # 写入文件（将timestamp转回字符串，避免格式问题）
        with open(output_path, 'w', newline='', encoding='gbk', errors='ignore') as f:
            writer = csv.DictWriter(f, fieldnames=new_headers)
            writer.writeheader()
            # 写入前将timestamp转回字符串格式
            for row in matched_emg_data:
                row["timestamp"] = str(row["timestamp"])
                writer.writerow(row)

        print(f"[信息] 处理后文件已保存: {output_path}")
        return True

    except Exception as e:
        print(f"[错误] 保存文件失败: {str(e)}")
        return False


def find_matching_files(emg_folder, rpe_folder):
    """根据文件名匹配同组的EMG和RPE文件"""
    matched_pairs = []

    emg_files = [f for f in os.listdir(emg_folder) if f.startswith("emg_") and f.endswith(".csv")]
    rpe_files = [f for f in os.listdir(rpe_folder) if f.startswith("rpe_") and f.endswith(".csv")]

    if not emg_files:
        print(f"[错误] 在EMG文件夹中未找到符合条件的文件: {emg_folder}")
        return matched_pairs

    if not rpe_files:
        print(f"[错误] 在RPE文件夹中未找到符合条件的文件: {rpe_folder}")
        return matched_pairs

    # 按实验标识匹配
    for emg_file in emg_files:
        emg_core = emg_file.replace("emg_", "").replace(".csv", "")
        for rpe_file in rpe_files:
            rpe_core = rpe_file.replace("rpe_", "").replace(".csv", "")
            if emg_core == rpe_core:
                emg_path = os.path.join(emg_folder, emg_file)
                rpe_path = os.path.join(rpe_folder, rpe_file)
                matched_pairs.append((emg_path, rpe_path))
                break

    if not matched_pairs:
        print("[警告] 未找到匹配的EMG-RPE文件对")
    else:
        print(f"[信息] 共找到 {len(matched_pairs)} 组匹配文件")

    return matched_pairs


def main():
    # 固定路径设置
    emg_folder = os.path.abspath(EMG_FOLDER)
    rpe_folder = os.path.abspath(RPE_FOLDER)
    output_folder = os.path.abspath(OUTPUT_FOLDER)

    # 检查文件夹存在性
    if not os.path.isdir(emg_folder):
        print(f"[错误] EMG文件夹不存在: {emg_folder}")
        print("请检查脚本开头的固定路径设置是否正确！")
        return

    if not os.path.isdir(rpe_folder):
        print(f"[错误] RPE文件夹不存在: {rpe_folder}")
        print("请检查脚本开头的固定路径设置是否正确！")
        return

    # 创建输出文件夹
    os.makedirs(output_folder, exist_ok=True)

    # 打印程序信息
    print("=" * 60)
    print("EMG-RPE 数据关联处理工具（时间单位统一版）")
    print("=" * 60)
    print(f"EMG文件夹：{emg_folder}")
    print(f"RPE文件夹：{rpe_folder}")
    print(f"输出文件夹：{output_folder}")
    print("=" * 60)
    print("提示：1. EMG 的 Time(sec) 列重命名为 timestamp（输出仍用相对秒）")
    print("      2. EMG/RPE 均有绝对时间列时优先用绝对时间匹配与过滤")
    print("      3. 否则 RPE 相对时间戳(ms)/1000 与 EMG Time(sec) 匹配")
    print("      4. 过滤规则：保留 RPE 前两个 0 分之后、最后一个 4 分之前的 EMG 数据")
    print("      5. 仅新增 rpe_score 列，不添加任何时间戳相关列")
    print("=" * 60)

    # 查找匹配的文件对
    matched_pairs = find_matching_files(emg_folder, rpe_folder)
    if not matched_pairs:
        return

    # 批量处理每组文件
    total_processed = 0
    total_success = 0

    for idx, (emg_path, rpe_path) in enumerate(matched_pairs, 1):
        print(f"\n{'-' * 50}")
        print(f"处理第 {idx}/{len(matched_pairs)} 组文件：")
        print(f"EMG: {os.path.basename(emg_path)}")
        print(f"RPE: {os.path.basename(rpe_path)}")
        print('-' * 50)

        rpe_data, rpe_ts_mode = load_rpe_data(rpe_path)
        if not rpe_data:
            print(f"[跳过] 无有效RPE数据，跳过该组文件")
            continue

        emg_data, emg_headers, emg_ts_mode = load_emg_data(emg_path)
        if not emg_data or not emg_headers:
            print(f"[跳过] 无有效EMG数据，跳过该组文件")
            continue

        match_mode = _resolve_match_mode(emg_ts_mode, rpe_ts_mode, rpe_data, emg_data)
        filter_start_ts, filter_end_ts = compute_rpe_filter_bounds(
            rpe_data, rpe_path, match_mode
        )

        processed_emg_data = filter_emg_by_rpe_timestamps(
            emg_data, rpe_data, filter_start_ts, filter_end_ts, match_mode
        )
        if not processed_emg_data:
            print(f"[跳过] 处理后无有效EMG数据，跳过该组文件")
            continue

        # 4. 保存结果
        if save_matched_data(processed_emg_data, emg_headers, emg_path, output_folder):
            total_success += 1
        total_processed += 1

    # 输出处理总结
    print(f"\n{'=' * 60}")
    print("处理完成！")
    print(f"总处理文件组：{len(matched_pairs)}")
    print(f"成功处理：{total_success} 组")
    print(f"失败/跳过：{len(matched_pairs) - total_success} 组")
    print(f"输出文件夹：{output_folder}")
    print("=" * 60)


if __name__ == "__main__":
    # 配置文件路径（修改这里）
    EMG_FOLDER = r"D:\4-OYMotion\oym8CHWave_V1.1-2-g217108b\oym8CHWave_V1.1-2-g217108b\emgdata"
    RPE_FOLDER = r"D:\4-OYMotion\oym8CHWave_V1.1-2-g217108b\oym8CHWave_V1.1-2-g217108b\emgdata"
    OUTPUT_FOLDER = r"D:\4-OYMotion\oym8CHWave_V1.1-2-g217108b\oym8CHWave_V1.1-2-g217108b\emgdata"
    main()