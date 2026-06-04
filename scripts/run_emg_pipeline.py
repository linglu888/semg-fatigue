"""
EMG 数据处理一键流水线（按固定顺序串联 5 个脚本，不改变各脚本内部逻辑）。

顺序:
  1. emg_bin_to_csv   — .bin → .csv（输入/输出: emgdata）
  2. import_rpe_oy    — EMG 与 RPE 关联（输入/输出: emgdata）
  3. rename           — 规范命名并复制到弯举样本（emgdata → 弯举样本）
  4. filter2          — 滤波（弯举样本 → 弯举滤波后）
  5. split            — 按 RPE 分割（弯举滤波后 → 弯举分割后/split_data）

用法:
  python scripts/run_emg_pipeline.py
  python scripts/run_emg_pipeline.py --from-step 3   # 从第 3 步起执行（调试用）

路径与原先各脚本底部配置一致；仅在此处集中修改。
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, Optional

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

# ---------------------------------------------------------------------------
# 路径配置（与各脚本原有 INPUT/OUTPUT 保持一致）
# ---------------------------------------------------------------------------
_BASE = r"D:\4-OYMotion\oym8CHWave_V1.1-2-g217108b\oym8CHWave_V1.1-2-g217108b"

PIPELINE_PATHS = {
    # 最初输入：.bin / rpe_*.csv / emg_*.csv 所在目录
    "emgdata_dir": os.path.join(_BASE, "emgdata"),
    # 最后输出根目录：split.py 的 output_root_dir
    "split_output_dir": os.path.join(_BASE, "弯举样本", "弯举分割后"),
    # 中间目录（与各脚本一致）
    "sample_dir": os.path.join(_BASE, "弯举样本"),
    "filtered_dir": os.path.join(_BASE, "弯举样本", "弯举滤波后"),
}

# emg_bin_to_csv：采样率与开始记录时间（可选，与 emg_bin_to_csv.py 中配置等价）
SAMPLE_RATE = 1000
# 键为 .bin 文件名；也可使用 scripts/recording_start_times.json
PIPELINE_RECORDING_START_TIMES: Dict[str, str] = {
    # "emg_oy_23_2.5_弯举.bin": "2026-06-04 16:48:57",
}
RECORDING_START_TIMES_JSON = SCRIPT_DIR / "recording_start_times.json"

STEP_NAMES = (
    "emg_bin_to_csv",
    "import_rpe_oy",
    "rename",
    "filter2",
    "split",
)


def _banner(title: str, step_no: int, total: int) -> None:
    print("\n" + "=" * 80)
    print(f"[步骤 {step_no}/{total}] {title}")
    print("=" * 80)


def _ensure_dir(path: str, label: str) -> None:
    if not os.path.isdir(path):
        raise FileNotFoundError(f"{label} 不存在: {path}")


def step_emg_bin_to_csv(paths: Dict[str, str]) -> None:
    import emg_bin_to_csv as mod

    _ensure_dir(paths["emgdata_dir"], "emgdata 输入目录")

    start_times = mod.merge_start_time_configs(
        inline=PIPELINE_RECORDING_START_TIMES or None,
        json_path=str(RECORDING_START_TIMES_JSON)
        if RECORDING_START_TIMES_JSON.is_file()
        else None,
    )
    success, fail = mod.batch_process_bin_files(
        paths["emgdata_dir"],
        SAMPLE_RATE,
        recording_start_times=start_times if start_times else None,
    )
    if fail > 0:
        raise RuntimeError(f"bin→csv 有 {fail} 个文件失败（成功 {success} 个）")


def step_import_rpe_oy(paths: Dict[str, str]) -> None:
    import import_rpe_oy as mod

    emgdata = paths["emgdata_dir"]
    _ensure_dir(emgdata, "emgdata 目录")

    mod.EMG_FOLDER = emgdata
    mod.RPE_FOLDER = emgdata
    mod.OUTPUT_FOLDER = emgdata
    mod.main()


def step_rename(paths: Dict[str, str]) -> None:
    import rename as mod

    _ensure_dir(paths["emgdata_dir"], "rename 输入目录")
    mod.INPUT_FOLDER = paths["emgdata_dir"]
    mod.OUTPUT_FOLDER = paths["sample_dir"]
    Path(mod.OUTPUT_FOLDER).mkdir(parents=True, exist_ok=True)
    mod.batch_rename_files()


def step_filter2(paths: Dict[str, str]) -> None:
    import filter2 as mod

    _ensure_dir(paths["sample_dir"], "filter2 输入目录（弯举样本）")
    mod.RAW_FILE_FOLDER = paths["sample_dir"]
    mod.SAVE_FOLDER = paths["filtered_dir"]
    Path(mod.SAVE_FOLDER).mkdir(parents=True, exist_ok=True)
    mod.main()


def step_split(paths: Dict[str, str]) -> None:
    import split as mod

    _ensure_dir(paths["filtered_dir"], "split 输入目录（弯举滤波后）")
    mod.CONFIG["input_dir"] = paths["filtered_dir"]
    mod.CONFIG["output_root_dir"] = paths["split_output_dir"]
    Path(mod.CONFIG["output_root_dir"]).mkdir(parents=True, exist_ok=True)
    mod.main()


STEPS = (
    step_emg_bin_to_csv,
    step_import_rpe_oy,
    step_rename,
    step_filter2,
    step_split,
)


def run_pipeline(
    paths: Optional[Dict[str, str]] = None,
    from_step: int = 1,
    to_step: int = len(STEPS),
) -> None:
    paths = {k: os.path.abspath(v) for k, v in (paths or PIPELINE_PATHS).items()}

    print("=" * 80)
    print("EMG 一键处理流水线")
    print("=" * 80)
    print(f"  最初输入目录 (emgdata):     {paths['emgdata_dir']}")
    print(f"  弯举样本目录:               {paths['sample_dir']}")
    print(f"  弯举滤波后目录:             {paths['filtered_dir']}")
    print(f"  最终输出根目录 (分割后):    {paths['split_output_dir']}")
    print(f"  分割数据子目录:             {os.path.join(paths['split_output_dir'], 'split_data')}")
    print(f"  执行步骤: {from_step} ~ {to_step} / {len(STEPS)}")
    print("=" * 80)

    total = len(STEPS)
    for i, (name, fn) in enumerate(zip(STEP_NAMES, STEPS), start=1):
        if i < from_step or i > to_step:
            continue
        _banner(name, i, total)
        try:
            fn(paths)
        except Exception as exc:
            print(f"\n[失败] 步骤 {i} ({name}): {exc}")
            traceback.print_exc()
            raise SystemExit(1) from exc

    print("\n" + "=" * 80)
    print("流水线全部完成")
    print(f"  输入目录未变: {paths['emgdata_dir']}")
    print(f"  最终结果目录: {os.path.join(paths['split_output_dir'], 'split_data')}")
    print("=" * 80)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="串联 emg_bin_to_csv → import_rpe_oy → rename → filter2 → split")
    parser.add_argument(
        "--from-step",
        type=int,
        default=1,
        choices=range(1, len(STEPS) + 1),
        metavar="N",
        help=f"从第 N 步开始（1~{len(STEPS)}）",
    )
    parser.add_argument(
        "--to-step",
        type=int,
        default=len(STEPS),
        choices=range(1, len(STEPS) + 1),
        metavar="N",
        help=f"执行到第 N 步（1~{len(STEPS)}）",
    )
    parser.add_argument("--emgdata-dir", type=str, default=None, help="覆盖 emgdata 目录")
    parser.add_argument("--sample-dir", type=str, default=None, help="覆盖弯举样本目录")
    parser.add_argument("--filtered-dir", type=str, default=None, help="覆盖弯举滤波后目录")
    parser.add_argument(
        "--split-output-dir",
        type=str,
        default=None,
        help="覆盖弯举分割后输出根目录",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.from_step > args.to_step:
        print("[错误] --from-step 不能大于 --to-step")
        raise SystemExit(2)

    paths = dict(PIPELINE_PATHS)
    if args.emgdata_dir:
        paths["emgdata_dir"] = args.emgdata_dir
    if args.sample_dir:
        paths["sample_dir"] = args.sample_dir
    if args.filtered_dir:
        paths["filtered_dir"] = args.filtered_dir
    if args.split_output_dir:
        paths["split_output_dir"] = args.split_output_dir

    run_pipeline(paths=paths, from_step=args.from_step, to_step=args.to_step)
