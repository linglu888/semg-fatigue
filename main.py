"""

sEMG Fatigue Classification - One-click pipeline.



Runs the full workflow:

    data loading -> preprocessing -> windowing -> stratified split -> training -> evaluation



Usage:

    python main.py

    python main.py --config config.yaml

    python main.py --mode subject_independent --test_subject 9

    python main.py --no-bandpass          # 关闭带通滤波

    python main.py --no-notch --no-bandpass  # 关闭陷波与带通

"""



import argparse

import json

import sys

from pathlib import Path



import numpy as np

import torch

from torch.utils.data import DataLoader



from dataset import build_file_index

from dataset.split import (

    print_split_distribution,

    split_samples_loso,

    split_samples_stratified,

)

from evaluation.metrics import (

    evaluate_model,

    plot_confusion_matrix,

    plot_training_history,

    plot_window_rmf_distribution,

)

from model import build_model, describe_circular_fusion

from preprocessing.batch import (

    build_window_pool,

    normalize_sample_splits,

    save_preprocessed_cache,

    save_scaler_stats,

)

from preprocessing.dataset import PreprocessedSEMGFatigueDataset

from training.trainer import Trainer, compute_class_weights

from utils.config import load_config

from utils.sampling_rate import format_sampling_rate_banner, list_sampling_rate_configs

from utils.device import format_device, get_device

from utils.logger import get_logger

from utils.seed import set_seed





def _format_filter_status(enabled: bool, detail: str) -> str:
    """Format preprocessing step on/off status for console output."""
    return f"{'开启' if enabled else '关闭'} ({detail})" if enabled else "关闭"


def _apply_preprocessing_cli_overrides(config: dict, args) -> None:
    """Apply CLI flags that override bandpass/notch enabled state in config."""
    preproc = config.setdefault("preprocessing", {})
    if getattr(args, "no_bandpass", False):
        preproc.setdefault("bandpass", {})["enabled"] = False
    if getattr(args, "no_notch", False):
        preproc.setdefault("notch", {})["enabled"] = False
    if getattr(args, "bandpass", False):
        preproc.setdefault("bandpass", {})["enabled"] = True
    if getattr(args, "notch", False):
        preproc.setdefault("notch", {})["enabled"] = True


def preprocess_and_split(df, config, mode, test_subject=None):

    """

    Full data pipeline: filter -> window -> stratified split -> normalize.



    Normalization scaler is fitted on training windows only.

    """

    val_cfg = config["validation"]

    seed = config["training"]["seed"]

    balance = val_cfg.get("balance_classes", True)



    preproc_cfg = config["preprocessing"]
    bandpass_cfg = preproc_cfg.get("bandpass", {})
    notch_cfg = preproc_cfg.get("notch", {})
    bandpass_on = bandpass_cfg.get("enabled", True)
    notch_on = notch_cfg.get("enabled", True)

    print("      预处理流程:")

    print(f"        1. 异常值剔除: ±{preproc_cfg.get('outlier_removal', {}).get('n_std', 3)}σ")

    bandpass_detail = f"{bandpass_cfg.get('lowcut', 20)}-{bandpass_cfg.get('highcut', 495)} Hz"
    print(f"        2. 带通滤波  : {_format_filter_status(bandpass_on, bandpass_detail)}")

    notch_detail = f"{notch_cfg.get('freq', 50)} Hz"
    if notch_on and notch_cfg.get("optional_freq"):
        notch_detail += f", {notch_cfg['optional_freq']} Hz"
    print(f"        3. 陷波滤波  : {_format_filter_status(notch_on, notch_detail)}")

    print(f"        4. 全波整流  : {'开启' if preproc_cfg.get('rectification', True) else '关闭'}")

    subj_norm = preproc_cfg.get("subject_normalization", {})

    norm_mode = "按被试" if subj_norm.get("enabled", False) else "全局(训练集)"

    print(f"        5. 归一化    : {preproc_cfg.get('normalization', 'zscore')} ({norm_mode})")

    seg = config["segmentation"]

    print(f"        6. 滑动窗口  : {seg['window_length_ms']} ms, "

          f"重叠 {seg['overlap_ratio']*100:.0f}%")

    print(f"        7. 分层划分  : 滑窗后划分, 类别均衡={balance}")



    print("      全量滑窗...")

    all_windows = build_window_pool(df, config)

    print(f"      总窗口数: {len(all_windows)}")



    if mode == "subject_independent":

        subjects = sorted(df["subject_id"].unique())

        test_subject = test_subject or subjects[0]

        train_samples, val_samples, test_samples = split_samples_loso(

            all_windows,

            test_subject_id=test_subject,

            train_ratio=val_cfg["train_ratio"],

            val_ratio=val_cfg["val_ratio"],

            seed=seed,

            balance=balance,

        )

        loso_subject = test_subject

    else:

        train_samples, val_samples, test_samples = split_samples_stratified(

            all_windows,

            train_ratio=val_cfg["train_ratio"],

            val_ratio=val_cfg["val_ratio"],

            test_ratio=val_cfg["test_ratio"],

            seed=seed,

            balance=balance,

        )

        loso_subject = None



    print("      窗口级划分结果:")

    print_split_distribution(train_samples, val_samples, test_samples)



    subj_norm_on = config["preprocessing"].get("subject_normalization", {}).get("enabled", False)

    print(f"      拟合归一化参数 ({'按被试' if subj_norm_on else '全局, 仅训练集'})...")

    train_samples, val_samples, test_samples, scaler_stats = normalize_sample_splits(

        train_samples, val_samples, test_samples, config

    )



    return train_samples, val_samples, test_samples, scaler_stats, loso_subject, all_windows





def run_preprocessing_cache(

    train_samples, val_samples, test_samples, scaler_stats, output_dir

):

    """Cache preprocessed splits to disk."""

    cache_dir = output_dir / "preprocessed"

    save_preprocessed_cache("train", train_samples, output_dir)

    save_preprocessed_cache("val", val_samples, output_dir)

    save_preprocessed_cache("test", test_samples, output_dir)

    scaler_path = save_scaler_stats(scaler_stats, output_dir)

    print(f"      预处理缓存: {cache_dir}")

    print(f"      归一化参数: {scaler_path}")





def create_loaders(config, train_samples, val_samples, test_samples):

    """Build DataLoaders from preprocessed samples."""

    aug_enabled = config.get("training", {}).get("augmentation", {}).get("enabled", False)

    train_ds = PreprocessedSEMGFatigueDataset(train_samples, config, augment=True)

    val_ds = PreprocessedSEMGFatigueDataset(val_samples, config, augment=False)

    test_ds = PreprocessedSEMGFatigueDataset(test_samples, config, augment=False)

    if aug_enabled:

        print("      数据增强: 已开启 (仅训练集)")



    train_cfg = config["training"]

    loader_kwargs = {

        "batch_size": train_cfg["batch_size"],

        "num_workers": train_cfg["num_workers"],

    }



    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)

    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)

    test_loader = DataLoader(test_ds, shuffle=False, **loader_kwargs)



    return train_loader, val_loader, test_loader





def print_test_results(metrics, num_classes):

    """Print test set metrics to console."""

    print("\n" + "=" * 50)

    print("  测试集评估结果 (Test Set Results)")

    print("=" * 50)

    print(f"  正确率 (Accuracy) : {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")

    print(f"  召回率 (Recall)   : {metrics['recall']:.4f} ({metrics['recall']*100:.2f}%)")

    print(f"  精确率 (Precision): {metrics['precision']:.4f}")

    print(f"  F1 分数 (F1)      : {metrics['f1']:.4f}")

    if "auc" in metrics:

        print(f"  AUC               : {metrics['auc']:.4f}")



    cm = metrics["confusion_matrix"]

    print("\n  各类别召回率 (Per-class Recall):")

    for i in range(num_classes):

        total = cm[i].sum()

        recall_i = cm[i, i] / total if total > 0 else 0.0

        print(f"    疲劳等级 {i}: {recall_i:.4f} ({recall_i*100:.2f}%)")

    print("=" * 50 + "\n")





def run_pipeline(config, mode, test_subject=None):

    """Execute full pipeline: load -> window -> split -> train -> evaluate."""

    set_seed(config["training"]["seed"])

    logger = get_logger("main", config["paths"]["log_dir"])

    device = get_device(config)



    output_dir = Path(config["paths"]["output_dir"])

    checkpoint_path = Path(config["paths"]["best_model"])

    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)



    # ---- Step 1: Load dataset index ----

    print("[1/6] 加载数据集索引...")

    df = build_file_index(config["data"]["root_dir"])

    logger.info(f"Found {len(df)} files, {df['subject_id'].nunique()} subjects")

    print(f"      共 {len(df)} 个文件, {df['subject_id'].nunique()} 位受试者")



    index_path = output_dir / "file_index.csv"

    df.to_csv(index_path, index=False, encoding="utf-8-sig")

    print(f"      索引已保存: {index_path}")



    # ---- Step 2+3: Preprocess, window, stratified split, normalize ----

    print(f"[2/6] 数据预处理与窗口级划分 (mode={mode})...")

    train_samples, val_samples, test_samples, scaler_stats, loso_subject, all_windows = (

        preprocess_and_split(df, config, mode, test_subject)

    )

    if loso_subject is not None:

        print(f"      LOSO 测试受试者: {loso_subject}")

    dist_path = output_dir / "window_rmf_distribution.png"

    plot_window_rmf_distribution(

        all_windows,

        str(dist_path),

        num_classes=config["data"]["num_classes"],

    )

    print(f"      窗口-rmf 分布图已保存: {dist_path}")



    print("[3/6] 缓存预处理结果...")

    run_preprocessing_cache(

        train_samples, val_samples, test_samples, scaler_stats, output_dir

    )



    train_loader, val_loader, test_loader = create_loaders(

        config, train_samples, val_samples, test_samples

    )

    print(f"      训练样本 {len(train_loader.dataset)} | "

          f"验证样本 {len(val_loader.dataset)} | "

          f"测试样本 {len(test_loader.dataset)}")



    # ---- Step 4: Train ----

    print("[4/6] 开始训练...")

    model = build_model(config)

    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    print(f"      设备: {format_device(device)}, 参数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"      通道融合: {describe_circular_fusion(config)}")



    class_weights = None

    loss_type = config["training"].get("loss", {}).get("type", "cross_entropy")

    print(f"      损失函数: {loss_type}")

    if config["training"].get("use_class_weights", True):

        num_classes = config["data"]["num_classes"]

        class_weights = compute_class_weights(train_samples, num_classes)

        print(f"      类别权重: {[f'{w:.2f}' for w in class_weights.tolist()]}")



    trainer = Trainer(model, config, device, logger, class_weights=class_weights)

    history = trainer.fit(train_loader, val_loader)



    curve_path = output_dir / "training_curves.png"

    plot_training_history(history, str(curve_path))

    print(f"      训练曲线已保存: {curve_path}")



    with open(output_dir / "training_history.json", "w", encoding="utf-8") as f:

        json.dump(history, f, indent=2)



    # ---- Step 5: Evaluate on test set ----

    print("[5/6] 在测试集上评估...")

    if not checkpoint_path.exists():

        raise FileNotFoundError(

            f"未找到 checkpoint: {checkpoint_path}，训练过程中可能未保存任何模型。"

        )



    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    model.load_state_dict(checkpoint["model_state_dict"])

    model.to(device)

    print(

        f"      加载 checkpoint: epoch {checkpoint.get('epoch', '?')}, "

        f"val_acc={checkpoint.get('val_acc', 0):.4f}"

    )



    num_classes = config["data"]["num_classes"]

    metrics, y_true, y_pred, y_prob = evaluate_model(

        model, test_loader, device, num_classes

    )



    # ---- Step 6: Save confusion matrix & print results ----

    print("[6/6] 保存混淆矩阵...")

    class_names = [f"Fatigue {i}" for i in range(num_classes)]

    cm_path = output_dir / "confusion_matrix.png"

    plot_confusion_matrix(metrics["confusion_matrix"], str(cm_path), class_names)

    print(f"      混淆矩阵已保存: {cm_path}")



    serializable = {

        k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in metrics.items()

    }

    with open(output_dir / "test_metrics.json", "w", encoding="utf-8") as f:

        json.dump(serializable, f, indent=2, ensure_ascii=False)



    print_test_results(metrics, num_classes)



    logger.info(

        f"Pipeline complete. Accuracy={metrics['accuracy']:.4f}, "

        f"Recall={metrics['recall']:.4f}"

    )

    print(f"模型已保存: {checkpoint_path}")

    print(f"所有输出位于: {output_dir.resolve()}")



    return metrics





def main():

    parser = argparse.ArgumentParser(

        description="sEMG Fatigue Classification - One-click pipeline"

    )

    parser.add_argument("--config", type=str, default="config.yaml", help="配置文件路径")

    parser.add_argument(

        "--mode",

        type=str,

        default=None,

        choices=["subject_dependent", "subject_independent"],

        help="验证模式: subject_dependent 或 subject_independent (LOSO)",

    )

    parser.add_argument(

        "--test_subject",

        type=int,

        default=None,

        help="LOSO 模式下留出的测试受试者 ID",

    )

    parser.add_argument(
        "--no-bandpass",
        action="store_true",
        help="关闭带通滤波（覆盖 config.yaml 中 preprocessing.bandpass.enabled）",
    )
    parser.add_argument(
        "--no-notch",
        action="store_true",
        help="关闭陷波滤波（覆盖 config.yaml 中 preprocessing.notch.enabled）",
    )
    parser.add_argument(
        "--bandpass",
        action="store_true",
        help="强制开启带通滤波",
    )
    parser.add_argument(
        "--notch",
        action="store_true",
        help="强制开启陷波滤波",
    )
    parser.add_argument(
        "--sampling-rate",
        type=int,
        default=None,
        help="仅运行指定采样率 (Hz)，例如 200 / 500 / 1000",
    )
    args = parser.parse_args()

    try:
        config = load_config(args.config)
        _apply_preprocessing_cli_overrides(config, args)
        mode = args.mode or config["validation"]["mode"]

        jobs = list_sampling_rate_configs(config, filter_hz=args.sampling_rate)
        for hz, rate_config in jobs:
            print("\n" + "#" * 70)
            print(format_sampling_rate_banner(hz, rate_config))
            print("#" * 70)
            run_pipeline(rate_config, mode, args.test_subject)

    except FileNotFoundError as e:

        print(f"\n错误: {e}", file=sys.stderr)

        sys.exit(1)

    except ValueError as e:

        print(f"\n错误: {e}", file=sys.stderr)

        sys.exit(1)





if __name__ == "__main__":

    main()


