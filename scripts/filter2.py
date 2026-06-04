import numpy as np
import pandas as pd
import os
import warnings
import gc
import sys
from pathlib import Path
from scipy.signal import butter, filtfilt, welch  # 新增welch用于频谱分析

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
from utils.figure import plotly_image_scale

PLOTLY_IMAGE_SCALE = plotly_image_scale()


def _import_plotly_go():
    """仅在开启可视化时导入 plotly，避免批量滤波流程强依赖 plotly。"""
    try:
        import plotly.graph_objects as go
    except ImportError as exc:
        raise ImportError(
            "可视化需要 plotly，请执行: pip install plotly"
        ) from exc
    return go

# -------------------------- 基础配置（可根据需求修改） --------------------------
# RAW_FILE_FOLDER = r"D:\2-研究课题\2-研究课题\myo\myo_data_recordings\多样本"
# SAVE_FOLDER = r"D:\2-研究课题\2-研究课题\myo\myo_data_recordings\滤波后"
# SAMPLE_RATE = 200  #采样率
# BP_LOWCUT = 20  # 巴特沃斯带通低截止频率（Hz）
# BP_HIGHCUT = 95  # 巴特沃斯带通高截止频率（Hz）
# NOTCH_LOW = 48.0  # 陷波抑制低边界（Hz）
# NOTCH_HIGH = 52.0  # 陷波抑制高边界（Hz）
# SPECTRUM_FREQ_RANGE = [0, 100]  # 频谱显示范围（0-100Hz，聚焦工频和肌电主要频段）
# MOTION_START_SEC = 4.1799   # 动作开始时间
# MOTION_END_SEC   = 6.2859     # 动作结束时间
# MOTION_END2_SEC = 8.5959    #第二个周期结束时间

# RAW_FILE_FOLDER = r"D:\3-思知瑞臂环\串口助手\多样本"
# #RAW_FILE_FOLDER =r"D:\3-思知瑞臂环"
# SAVE_FOLDER = r"D:\3-思知瑞臂环\串口助手\滤波后"
# SAMPLE_RATE = 500  #采样率
# BP_LOWCUT = 20  # 巴特沃斯带通低截止频率（Hz）
# BP_HIGHCUT = 245  # 巴特沃斯带通高截止频率（Hz）
# NOTCH_LOW = 48.0  # 陷波抑制低边界（Hz）
# NOTCH_HIGH = 52.0  # 陷波抑制高边界（Hz）
# SPECTRUM_FREQ_RANGE = [0, 250]  # 频谱显示范围（0-100Hz，聚焦工频和肌电主要频段）
# MOTION_START_SEC = 97.825   # 动作开始时间
# MOTION_END_SEC   = 99.821     # 动作结束时间
# MOTION_END2_SEC = 101.772    #第二个周期结束时间


RAW_FILE_FOLDER = r"D:\4-OYMotion\oym8CHWave_V1.1-2-g217108b\oym8CHWave_V1.1-2-g217108b\弯举样本"
SAVE_FOLDER = r"D:\4-OYMotion\oym8CHWave_V1.1-2-g217108b\oym8CHWave_V1.1-2-g217108b\弯举样本\弯举滤波后"
SAMPLE_RATE = 1000  #采样率
BP_LOWCUT = 20  # 巴特沃斯带通低截止频率（Hz）
BP_HIGHCUT = 495  # 巴特沃斯带通高截止频率（Hz）
NOTCH_LOW = 48.0  # 陷波抑制低边界（Hz）
NOTCH_HIGH = 52.0  # 陷波抑制高边界（Hz）
SPECTRUM_FREQ_RANGE = [0, 500]  # 频谱显示范围（0-100Hz，聚焦工频和肌电主要频段）
MOTION_START_SEC = 11.377   # 动作开始时间
MOTION_END_SEC   = 13.217     # 动作结束时间
MOTION_END2_SEC = 15.180    #第二个周期结束时间

# RAW_FILE_FOLDER = r"D:\桌面\opensignals\弯举样本"
# SAVE_FOLDER = r"D:\桌面\opensignals\弯举滤波后"
# SAMPLE_RATE = 1000  #采样率
# BP_LOWCUT = 20  # 巴特沃斯带通低截止频率（Hz）
# BP_HIGHCUT = 495  # 巴特沃斯带通高截止频率（Hz）
# NOTCH_LOW = 48.0  # 陷波抑制低边界（Hz）
# NOTCH_HIGH = 52.0  # 陷波抑制高边界（Hz）
# SPECTRUM_FREQ_RANGE = [0, 500]  # 频谱显示范围（0-100Hz，聚焦工频和肌电主要频段）
# # MOTION_START_SEC = 5.979   # 动作开始时间
# # MOTION_END_SEC   = 8.403     # 动作结束时间
# # MOTION_END2_SEC = 10.19    #第二个周期结束时间
# MOTION_START_SEC = 3.933   # 动作开始时间
# MOTION_END_SEC   = 5.822     # 动作结束时间
# MOTION_END2_SEC = 7.806    #第二个周期结束时间

BATCH_PROCESS = True  #批量处理
EMG_CHANNEL_PATTERNS = [f'emg{i}' for i in range(1, 9)]  # emg1~emg8
TIMESTAMP_COL = 'timestamp'  # 时间戳列名（保持原始数值）
FILTER_ORDER = 4  # 四阶巴特沃斯
DECIMAL_PLACES = 1  # EMG数据保留一位小数

PLOT_CHANNELS = [2,3,4]  # 0-7代表emg1-8
# 可视化配置
VISUALIZATION_MODE = 0  # 1=浏览器交互式，2=保存静态图，0=关闭
SIGNAL_START_SEC = 3.0        # 从文件第几秒开始显示 3
SIGNAL_DISPLAY_DURATION = 8.0  # 显示时长（秒）
PLOT_SAVE_FORMAT = "png"
PLOT_SPECTRUM = True  # 新增：是否绘制频谱图（True=绘制，False=仅绘制波形图）

# 弯举动作时间标注（单位：秒，按需修改）
# MOTION_START_SEC = 4.179   # 动作开始时间
# MOTION_END_SEC   = 6.285     # 动作结束时间
MOTION_HIGHLIGHT_ALPHA = 0.2  # 背景透明度（0~1）

# 绘图样式
COLORS = ['#FF0000', '#00FF00', '#0000FF', '#FFFF00',
          '#FF00FF', '#00FFFF', '#FFA500', '#800080']
LINE_WIDTH = 1.0

# 频谱分析配置（新增）
SPECTRUM_CHANNEL = 2  # 选择EMG通道绘制频谱（可改0-7），0-7代表emg1-8
# WELCH_NFFT = 1024  # FFT点数，越大频谱越精细
# WELCH_OVERLAP = 512  # 重叠点数，提升频谱平滑度
WELCH_NFFT = 256  # FFT点数，越大频谱越精细
WELCH_OVERLAP = 128  # 重叠点数，提升频谱平滑度


# -------------------------- 新增：已滤波文件频谱绘制配置 --------------------------
PLOT_FILTERED_SPECTRUM_ONLY = False  # True=仅绘制已滤波文件频谱，False=执行原有滤波流程
FILTERED_FILE_PATH = r"D:\4-OYMotion\oym8CHWave_V1.1-2-g217108b\oym8CHWave_V1.1-2-g217108b\弯举样本\弯举分割后\窗口1.0\1SlidWindow\17_fatigue_0_window_0.csv"  # 单个已滤波文件路径
# FILTERED_FOLDER_PATH = r"D:\2-研究课题\2-研究课题\myo\myo_data_recordings\滤波后"  # 批量绘制文件夹下所有已滤波文件
BATCH_PLOT_FILTERED = False  # True=批量绘制文件夹下所有已滤波文件，False=绘制单个文件
# -------------------------------------------------------------------------------

# 屏蔽无关警告
warnings.filterwarnings('ignore')
np.seterr(all='ignore')


def process_timestamp(timestamp_series):
    """
    处理重复时间戳：
    - 2个重复值：第二个值 = (当前值 + 下一个非重复值) / 2
    - 4个重复值：按3等分生成中间值（保持递增）
    - 其他重复数：按等分规则生成中间值
    """
    timestamp = timestamp_series.copy().values
    n = len(timestamp)
    i = 0

    while i < n - 1:
        # 找到当前重复序列的长度
        current_val = timestamp[i]
        repeat_len = 1
        while i + repeat_len < n and timestamp[i + repeat_len] == current_val:
            repeat_len += 1

        # 如果只有1个值，直接跳过
        if repeat_len == 1:
            i += 1
            continue

        # 找到下一个非重复值（如果是最后一个序列，用当前值+步长）
        if i + repeat_len < n:
            next_val = timestamp[i + repeat_len]
        else:
            # 最后一个序列，用前一个步长推算
            if i == 0:
                # 整个列都是同一个值，按采样率生成递增序列
                step = 1 / SAMPLE_RATE  # 按采样率计算步长
                next_val = current_val + step * repeat_len
            else:
                # 用前一个非重复区间的步长
                prev_step = timestamp[i] - timestamp[i - 1]
                next_val = current_val + prev_step * repeat_len

        # 生成等分中间值（保持递增）
        if repeat_len > 1:
            # 计算等分步长
            total_step = next_val - current_val
            step = total_step / repeat_len
            # 给重复值赋值（从第二个开始）
            for j in range(1, repeat_len):
                timestamp[i + j] = current_val + step * j

        # 移动到下一个非重复值
        i += repeat_len

    # 保留原始精度（不改变小数位数）
    return pd.Series(timestamp, index=timestamp_series.index)


def compute_spectrum(signal, fs, nfft=512, overlap=256):
    # 1. 统一分段参数
    nperseg = min(nfft, len(signal))
    if nperseg < 128:
        return np.array([]), np.array([]), np.nan, np.nan
    noverlap = nperseg // 2

    # 2. 计算功率谱
    f, psd = welch(
        signal,
        fs=fs,
        nperseg=nperseg,
        noverlap=noverlap,
        scaling='density'
    )

    # 3. 过滤20-495Hz（和第二段一致）
    mask = (f >= 20) & (f <= 495) & (f > 0)
    f_filtered = f[mask]
    psd_filtered = psd[mask]

    # 4. 空值校验
    if len(f_filtered) == 0 or np.sum(psd_filtered) <= 1e-10:
        return f, psd, np.nan, np.nan

    # 5. 计算MPF（和第二段一致）
    total_power = np.sum(psd_filtered)
    mpf = np.sum(f_filtered * psd_filtered) / total_power
    mpf = np.clip(mpf, 20, 495)

    # 6. 计算MDF（和第二段一致）
    freq_step = f_filtered[1] - f_filtered[0] if len(f_filtered) > 1 else 1
    psd_cumulative = np.cumsum(psd_filtered) * freq_step
    total_cum_power = psd_cumulative[-1]
    half_power = total_cum_power * 0.5
    median_mask = psd_cumulative >= half_power
    if np.any(median_mask):
        mdf = f_filtered[np.where(median_mask)[0][0]]
        mdf = np.clip(mdf, 20, 495)
    else:
        mdf = np.nan

    return f, psd, mpf, mdf

class MyoEMGFilter:
    def __init__(self):
        """初始化四阶巴特沃斯滤波器（带通+陷波）"""
        self.sample_rate = SAMPLE_RATE
        self.bp_lowcut = BP_LOWCUT
        self.bp_highcut = BP_HIGHCUT
        self.notch_low = NOTCH_LOW
        self.notch_high = NOTCH_HIGH
        self.order = FILTER_ORDER
        self.decimal_places = DECIMAL_PLACES  # EMG数据保留小数位数
        self.timestamp_col = TIMESTAMP_COL  # 时间戳列名

        # 频谱分析参数（新增）
        self.spectrum_channel = SPECTRUM_CHANNEL
        self.welch_nfft = WELCH_NFFT
        self.welch_overlap = WELCH_OVERLAP
        self.spectrum_freq_range = SPECTRUM_FREQ_RANGE

        self.bp_b, self.bp_a = self._design_butter_bandpass()  # 带通滤波器系数
        self.notch_b, self.notch_a = self._design_butter_notch()  # 陷波滤波器系数

    def _design_butter_bandpass(self):
        """设计四阶巴特沃斯带通滤波器"""
        nyquist = 0.5 * self.sample_rate
        low = self.bp_lowcut / nyquist
        high = self.bp_highcut / nyquist
        if low >= 1 or high >= 1 or low >= high:
            raise ValueError(f"带通频率异常：{self.bp_lowcut}Hz~{self.bp_highcut}Hz（采样率：{self.sample_rate}Hz）")
        b, a = butter(self.order, [low, high], btype='band')
        return b, a

    def _design_butter_notch(self):
        """设计四阶巴特沃斯陷波滤波器（抑制48-52Hz）"""
        nyquist = 0.5 * self.sample_rate
        low = self.notch_low / nyquist
        high = self.notch_high / nyquist
        if low >= 1 or high >= 1 or low >= high:
            raise ValueError(f"陷波频率异常：{self.notch_low}Hz~{self.notch_high}Hz（采样率：{self.sample_rate}Hz）")
        b, a = butter(self.order, [low, high], btype='bandstop')  # bandstop=陷波（阻带）
        return b, a

    def filter_signal(self, emg_signal):
        """滤波主流程：带通滤波→ 陷波滤波→ 保留一位小数"""
        # 数据校验
        if len(emg_signal.shape) != 2:
            raise ValueError(f"肌电信号维度异常：{emg_signal.shape}（需2D数组）")
        n_samples, n_channels = emg_signal.shape
        if n_samples == 0 or n_channels == 0:
            raise ValueError("肌电信号为空")

        filtered_signal = np.zeros_like(emg_signal, dtype=np.float64)

        for i in range(n_channels):
            # 预处理：强制转换+去NaN+去直流
            sig = emg_signal[:, i].astype(np.float64)
            sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)
            sig = sig - np.mean(sig)  # 去除直流分量
            #先陷波再带通
            sig = filtfilt(self.notch_b, self.notch_a, sig, axis=0)
            # 滤波：使用filtfilt（零相位滤波，避免信号失真）
            # 1. 四阶巴特沃斯带通滤波（20-495Hz）
            sig = filtfilt(self.bp_b, self.bp_a, sig, axis=0)
            # 2. 四阶巴特沃斯陷波滤波（48-52Hz抑制）
            #sig = filtfilt(self.notch_b, self.notch_a, sig, axis=0)

            # 保留指定小数位数（仅EMG数据）
            sig = np.round(sig, decimals=self.decimal_places)

            filtered_signal[:, i] = sig

        return filtered_signal

    def save_filtered_data(self, filtered_data, processed_df, emg_columns, save_path):
        """保存滤波后数据：仅EMG列保留1位小数，其他列（时间戳、rpe等）保持原始格式"""
        try:
            result_df = processed_df.copy()
            n_channels = min(len(emg_columns), filtered_data.shape[1])

            # 关键修复：用NumPy+Python原生方法处理EMG列格式（避免Pandas str方法冲突）
            for idx in range(n_channels):
                col = emg_columns[idx]
                if col in result_df.columns:
                    # 1. 四舍五入到1位小数（NumPy数组操作）
                    emg_rounded = np.round(filtered_data[:, idx], self.decimal_places)
                    # 2. 转换为字符串并确保1位小数格式（Python列表推导式）
                    emg_formatted = [f"{val:.{self.decimal_places}f}" for val in emg_rounded]
                    # 3. 赋值给DataFrame（保持字符串格式，确保保存后是X.1）
                    result_df[col] = emg_formatted

            # 其他列（时间戳、rpe等）保持原始数据类型和格式，不做任何格式化
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            # 保存时仅对字符串列（EMG列）加引号，避免格式错乱
            result_df.to_csv(save_path, index=False, encoding='gbk')

            print(f"✅ 保存成功：{os.path.basename(save_path)}（仅EMG列保留{self.decimal_places}位小数，其他列保持原始格式）")
        except Exception as e:
            print(f"❌ 保存失败：{os.path.basename(save_path)}，错误：{str(e)}")

    # -------------------------- 新增核心函数：绘制已滤波文件的频谱图 --------------------------
    def plot_signals_and_spectrum(self, raw_signal, filtered_signal, emg_columns, filename, processed_df):
        if VISUALIZATION_MODE == 0:
            return

        try:
            go = _import_plotly_go()
            n_samples, n_channels = raw_signal.shape
            time = processed_df[self.timestamp_col].values[:n_samples]

            start_idx = max(0, int(SIGNAL_START_SEC * self.sample_rate))
            end_idx = start_idx + int(SIGNAL_DISPLAY_DURATION * self.sample_rate)
            end_idx = min(end_idx, n_samples)
            if end_idx - start_idx < 10:
                print("⚠️ 信号片段过短，跳过可视化")
                return

            time_slice = time[start_idx:end_idx]
            raw_slice = raw_signal[start_idx:end_idx, :].astype(np.float64)
            filtered_slice = filtered_signal[start_idx:end_idx, :].astype(np.float64)

            # ===================== 【关键修改】 =====================
            # 1) 原始信号独立 y 轴范围
            all_raw = raw_slice.ravel()
            y_min_raw = np.percentile(all_raw, 2) - 0.1
            y_max_raw = np.percentile(all_raw, 98) + 0.1

            # 2) 滤波信号独立 y 轴范围（自适应0附近）
            all_filt = filtered_slice.ravel()
            y_min_filt = np.percentile(all_filt, 2) - 0.1
            y_max_filt = np.percentile(all_filt, 98) + 0.1
            # =======================================================

            # ===================== 1) 波形：raw 单独 figure =====================
            fig_wave_raw = go.Figure()
            for i in PLOT_CHANNELS:
                if i >= n_channels:
                    continue
                fig_wave_raw.add_trace(
                    go.Scatter(
                        x=time_slice,
                        y=raw_slice[:, i],
                        name=emg_columns[i],
                        line=dict(color=COLORS[i % len(COLORS)], width=LINE_WIDTH),
                    )
                )
            fig_wave_raw.update_yaxes(range=[y_min_raw, y_max_raw])  # 使用独立范围
            fig_wave_raw.update_xaxes(title_text="Time (s)")
            fig_wave_raw.update_layout(
                height=450, width=1100,
                legend=dict(
                    orientation="v",
                    x=0.99, y=0.99,
                    xanchor="right", yanchor="top",
                    bgcolor="rgba(255,255,255,0.6)",
                ),
                margin=dict(l=50, r=120, t=60, b=50),
            )

            # ========= 动作区域标注（双动作）=========
            ACTION1_START = MOTION_START_SEC
            ACTION1_END = MOTION_END_SEC
            ACTION2_END = MOTION_END2_SEC

            if ACTION1_START is not None and ACTION1_END is not None and ACTION2_END is not None:
                # 原始波形标注高度（独立计算）
                y_span_raw = y_max_raw - y_min_raw
                y_annot1_raw = y_max_raw + y_span_raw * 0.15
                y_annot2_raw = y_max_raw + y_span_raw * 0.35

                # Action1
                fig_wave_raw.add_vrect(
                    x0=ACTION1_START, x1=ACTION1_END,
                    fillcolor="#FFD700", opacity=MOTION_HIGHLIGHT_ALPHA,
                    layer="below", line_width=0
                )
                fig_wave_raw.add_annotation(
                    x=ACTION1_START, y=y_annot1_raw,
                    text="Action1 begins", showarrow=True,
                    arrowhead=1, ax=0, ay=-40,
                    font=dict(size=12, color="red")
                )
                fig_wave_raw.add_annotation(
                    x=ACTION1_END, y=y_annot1_raw,
                    text="Action1 completed", showarrow=True,
                    arrowhead=1, ax=0, ay=-40,
                    font=dict(size=12, color="blue")
                )

                # Action2
                fig_wave_raw.add_vrect(
                    x0=ACTION1_END, x1=ACTION2_END,
                    fillcolor="#90EE90", opacity=MOTION_HIGHLIGHT_ALPHA,
                    layer="below", line_width=0
                )
                fig_wave_raw.add_annotation(
                    x=ACTION1_END, y=y_annot2_raw,
                    text="Action2 begins", showarrow=True,
                    arrowhead=1, ax=0, ay=-40,
                    font=dict(size=12, color="green")
                )
                fig_wave_raw.add_annotation(
                    x=ACTION2_END, y=y_annot2_raw,
                    text="Action2 completed", showarrow=True,
                    arrowhead=1, ax=0, ay=-40,
                    font=dict(size=12, color="purple")
                )

            # ===================== 2) 波形：filtered 单独 figure =====================
            fig_wave_filtered = go.Figure()
            for i in PLOT_CHANNELS:
                if i >= n_channels:
                    continue
                fig_wave_filtered.add_trace(
                    go.Scatter(
                        x=time_slice,
                        y=filtered_slice[:, i],
                        name=emg_columns[i],
                        line=dict(color=COLORS[i % len(COLORS)], width=LINE_WIDTH),
                    )
                )
            fig_wave_filtered.update_yaxes(range=[y_min_filt, y_max_filt])  # 滤波独立范围
            fig_wave_filtered.update_xaxes(title_text="Time (s)")
            fig_wave_filtered.update_layout(
                height=450, width=1100,
                legend=dict(
                    orientation="v",
                    x=0.99, y=0.99,
                    xanchor="right", yanchor="top",
                    bgcolor="rgba(255,255,255,0.6)",
                ),
                margin=dict(l=50, r=120, t=60, b=50),
            )

            if ACTION1_START is not None and ACTION1_END is not None and ACTION2_END is not None:
                # ===================== 【核心修改】 =====================
                # 滤波波形标注高度（完全自适应0附近）
                y_span_filt = y_max_filt - y_min_filt
                y_annot1_filt = y_max_filt + y_span_filt * 0.15
                y_annot2_filt = y_max_filt + y_span_filt * 0.35

                # ======================================================

                # Action1
                fig_wave_filtered.add_vrect(
                    x0=ACTION1_START, x1=ACTION1_END,
                    fillcolor="#FFD700", opacity=MOTION_HIGHLIGHT_ALPHA,
                    layer="below", line_width=0
                )
                fig_wave_filtered.add_annotation(
                    x=ACTION1_START, y=y_annot1_filt,
                    text="Action1 begins", showarrow=True,
                    arrowhead=1, ax=0, ay=-40,
                    font=dict(size=12, color="red")
                )
                fig_wave_filtered.add_annotation(
                    x=ACTION1_END, y=y_annot1_filt,
                    text="Action1 completed", showarrow=True,
                    arrowhead=1, ax=0, ay=-40,
                    font=dict(size=12, color="blue")
                )

                # Action2
                fig_wave_filtered.add_vrect(
                    x0=ACTION1_END, x1=ACTION2_END,
                    fillcolor="#90EE90", opacity=MOTION_HIGHLIGHT_ALPHA,
                    layer="below", line_width=0
                )
                fig_wave_filtered.add_annotation(
                    x=ACTION1_END, y=y_annot2_filt,
                    text="Action2 begins", showarrow=True,
                    arrowhead=1, ax=0, ay=-40,
                    font=dict(size=12, color="green")
                )
                fig_wave_filtered.add_annotation(
                    x=ACTION2_END, y=y_annot2_filt,
                    text="Action2 completed", showarrow=True,
                    arrowhead=1, ax=0, ay=-40,
                    font=dict(size=12, color="purple")
                )

            # ===================== 3) 频谱：先算（raw/filtered） =====================
            raw_freq_show = raw_psd_show = raw_mpf = raw_mdf = None
            filtered_freq_show = filtered_psd_show = filtered_mpf = filtered_mdf = None

            if PLOT_SPECTRUM:
                raw_single_chan = raw_slice[:, self.spectrum_channel]
                filtered_single_chan = filtered_slice[:, self.spectrum_channel]

                raw_freq, raw_psd, raw_mpf, raw_mdf = compute_spectrum(
                    raw_single_chan, fs=self.sample_rate, nfft=self.welch_nfft, overlap=self.welch_overlap
                )
                filtered_freq, filtered_psd, filtered_mpf, filtered_mdf = compute_spectrum(
                    filtered_single_chan, fs=self.sample_rate, nfft=self.welch_nfft, overlap=self.welch_overlap
                )

                raw_mask = (raw_freq >= self.spectrum_freq_range[0]) & (raw_freq <= self.spectrum_freq_range[1])
                filtered_mask = (filtered_freq >= self.spectrum_freq_range[0]) & (
                        filtered_freq <= self.spectrum_freq_range[1])

                raw_freq_show = raw_freq[raw_mask]
                raw_psd_show = raw_psd[raw_mask]

                filtered_freq_show = filtered_freq[filtered_mask]
                filtered_psd_show = filtered_psd[filtered_mask]

            # ===================== 4) 频谱：raw 单独 figure =====================
            fig_spec_raw = None
            if PLOT_SPECTRUM:
                fig_spec_raw = go.Figure()
                fig_spec_raw.add_trace(
                    go.Scatter(
                        x=raw_freq_show, y=raw_psd_show,
                        name="Raw Spectrum",
                        line=dict(color="#FF0000", width=LINE_WIDTH),
                    )
                )

                raw_peak = float(np.max(raw_psd_show)) if raw_psd_show is not None and len(raw_psd_show) > 0 else 0.0
                if raw_mpf is not None and not (isinstance(raw_mpf, float) and np.isnan(raw_mpf)):
                    fig_spec_raw.add_vline(x=raw_mpf, line_dash="dash", line_color="black")
                    fig_spec_raw.add_annotation(
                        x=raw_mpf, y=raw_peak * 0.9,
                        text=f"MPF={raw_mpf:.1f}", showarrow=False, font=dict(size=11),
                    )
                if raw_mdf is not None and not (isinstance(raw_mdf, float) and np.isnan(raw_mdf)):
                    fig_spec_raw.add_vline(x=raw_mdf, line_dash="dot", line_color="gray")
                    fig_spec_raw.add_annotation(
                        x=raw_mdf, y=raw_peak * 0.75,
                        text=f"MDF={raw_mdf:.1f}", showarrow=False, font=dict(size=11),
                    )

                fig_spec_raw.update_xaxes(title_text="Frequency (Hz)", range=self.spectrum_freq_range)
                fig_spec_raw.update_yaxes(title_text="PSD")
                fig_spec_raw.update_layout(
                    height=450, width=1100,
                    legend=dict(
                        orientation="v",
                        x=0.99, y=0.99,
                        xanchor="right", yanchor="top",
                        bgcolor="rgba(255,255,255,0.6)",
                    ),
                    margin=dict(l=50, r=120, t=60, b=50),
                )

            # ===================== 5) 频谱：filtered 单独 figure =====================
            fig_spec_filtered = None
            if PLOT_SPECTRUM:
                fig_spec_filtered = go.Figure()
                fig_spec_filtered.add_trace(
                    go.Scatter(
                        x=filtered_freq_show, y=filtered_psd_show,
                        name="Filtered Spectrum",
                        line=dict(color="#0000FF", width=LINE_WIDTH),
                    )
                )

                filt_peak = float(np.max(filtered_psd_show)) if filtered_psd_show is not None and len(
                    filtered_psd_show) > 0 else 0.0
                if filtered_mpf is not None and not (isinstance(filtered_mpf, float) and np.isnan(filtered_mpf)):
                    fig_spec_filtered.add_vline(x=filtered_mpf, line_dash="dash", line_color="black")
                    fig_spec_filtered.add_annotation(
                        x=filtered_mpf, y=filt_peak * 0.9,
                        text=f"MPF={filtered_mpf:.1f}", showarrow=False, font=dict(size=11),
                    )
                if filtered_mdf is not None and not (isinstance(filtered_mdf, float) and np.isnan(filtered_mdf)):
                    fig_spec_filtered.add_vline(x=filtered_mdf, line_dash="dot", line_color="gray")
                    fig_spec_filtered.add_annotation(
                        x=filtered_mdf, y=filt_peak * 0.75,
                        text=f"MDF={filtered_mdf:.1f}", showarrow=False, font=dict(size=11),
                    )

                fig_spec_filtered.update_xaxes(title_text="Frequency (Hz)", range=self.spectrum_freq_range)
                fig_spec_filtered.update_yaxes(title_text="PSD")
                fig_spec_filtered.update_layout(
                    height=450, width=1100,
                    legend=dict(
                        orientation="v",
                        x=0.99, y=0.99,
                        xanchor="right", yanchor="top",
                        bgcolor="rgba(255,255,255,0.6)",
                    ),
                    margin=dict(l=50, r=120, t=60, b=50),
                )

            # ===================== show / save =====================
            if VISUALIZATION_MODE == 1:
                fig_wave_raw.show(renderer="browser")
                fig_wave_filtered.show(renderer="browser")
                if PLOT_SPECTRUM and fig_spec_raw is not None:
                    fig_spec_raw.show(renderer="browser")
                if PLOT_SPECTRUM and fig_spec_filtered is not None:
                    fig_spec_filtered.show(renderer="browser")

            elif VISUALIZATION_MODE == 2:
                name = os.path.splitext(os.path.basename(filename))[0]
                fig_wave_raw.write_image(os.path.join(SAVE_FOLDER, f"{name}_raw_wave.png"), scale=PLOTLY_IMAGE_SCALE)
                fig_wave_filtered.write_image(os.path.join(SAVE_FOLDER, f"{name}_filtered_wave.png"), scale=PLOTLY_IMAGE_SCALE)
                if PLOT_SPECTRUM and fig_spec_raw is not None:
                    fig_spec_raw.write_image(os.path.join(SAVE_FOLDER, f"{name}_raw_spectrum.png"), scale=PLOTLY_IMAGE_SCALE)
                if PLOT_SPECTRUM and fig_spec_filtered is not None:
                    fig_spec_filtered.write_image(os.path.join(SAVE_FOLDER, f"{name}_filtered_spectrum.png"), scale=PLOTLY_IMAGE_SCALE)
                print("✅ 图表已保存（raw/filtered 图例分开）")

            del fig_wave_raw
            del fig_wave_filtered
            if fig_spec_raw is not None:
                del fig_spec_raw
            if fig_spec_filtered is not None:
                del fig_spec_filtered
            gc.collect()

        except Exception as e:
            print(f"❌ 绘图失败：{str(e)}")
            gc.collect()


def find_emg_columns(df_columns):
    """查找emg1~emg8列（原逻辑不变）"""
    emg_columns = []
    for pattern in EMG_CHANNEL_PATTERNS:
        matched_cols = [col for col in df_columns if col.strip().lower() == pattern.lower()]
        if matched_cols:
            emg_columns.append(matched_cols[0])
    return emg_columns


def process_single_file(filter_instance, file_path, save_folder):
    """处理单个文件：先处理时间戳重复值 → 再滤波 → 最后保存+可视化"""
    try:
        # 步骤1：读取CSV（兼容多编码）
        encodings = ['gbk', 'utf-8-sig', 'latin-1']
        df = None
        for encoding in encodings:
            try:
                df = pd.read_csv(file_path, encoding=encoding, low_memory=False)
                break
            except:
                continue
        if df is None:
            print(f"❌ 读取失败：{os.path.basename(file_path)}（所有编码尝试失败）")
            return

        # 步骤2：识别肌电列
        emg_columns = find_emg_columns(df.columns.tolist())
        if len(emg_columns) == 0:
            print(f"❌ 跳过：{os.path.basename(file_path)}（未找到emg1~emg8列）")
            return

        # 步骤3：处理时间戳重复值
        processed_df = df.copy()
        if TIMESTAMP_COL in processed_df.columns:
            duplicate_count = processed_df[TIMESTAMP_COL].duplicated().sum()
            if duplicate_count > 0:
                processed_df[TIMESTAMP_COL] = process_timestamp(processed_df[TIMESTAMP_COL])
            else:
                print(f"ℹ️  检测到时间戳列 '{TIMESTAMP_COL}'，无重复值")
        else:
            print(f"⚠️  未检测到时间戳列 '{TIMESTAMP_COL}'，仅EMG列将保留{DECIMAL_PLACES}位小数")

        # 步骤4：提取并清理EMG数据
        emg_data = processed_df[emg_columns].values
        emg_data = pd.to_numeric(emg_data.ravel(), errors='coerce').reshape(emg_data.shape)
        emg_data = np.nan_to_num(emg_data, nan=0.0, posinf=0.0, neginf=0.0)
        print(f"📊 肌电数据维度：{emg_data.shape}")

        # 步骤5：滤波
        print(f"⏳ 开始对EMG数据进行滤波...")
        filtered_data = filter_instance.filter_signal(emg_data)

        # 步骤6：保存
        save_filename = os.path.basename(file_path)
        save_path = os.path.join(save_folder, save_filename)
        filter_instance.save_filtered_data(filtered_data, processed_df, emg_columns, save_path)

        # 步骤7：可视化（波形+频谱）
        if VISUALIZATION_MODE != 0:
            filter_instance.plot_signals_and_spectrum(emg_data, filtered_data, emg_columns, file_path, processed_df)

        # 释放内存
        del df, processed_df, emg_data, filtered_data
        gc.collect()

    except Exception as e:
        print(f"❌ 处理失败：{os.path.basename(file_path)}，错误：{str(e)}")
        gc.collect()


def batch_process_files(filter_instance, raw_folder, save_folder):
    """批量处理（原逻辑不变）"""
    os.makedirs(save_folder, exist_ok=True)
    csv_files = [f for f in os.listdir(raw_folder) if f.endswith('.csv')]
    if len(csv_files) == 0:
        print(f"⚠️  未在 {raw_folder} 中找到CSV文件")
        return

    print(f"🔍 找到 {len(csv_files)} 个CSV文件，开始批量处理：")
    for idx, filename in enumerate(csv_files, 1):
        file_path = os.path.join(raw_folder, filename)
        print(f"\n--- 第 {idx}/{len(csv_files)} 个文件 ---")
        process_single_file(filter_instance, file_path, save_folder)
        gc.collect()


# -------------------------- 新增：批量绘制已滤波文件频谱 --------------------------
def batch_plot_filtered_spectrum(filter_instance, filtered_folder):
    """批量绘制文件夹下所有已滤波CSV文件的频谱图"""
    os.makedirs(SAVE_FOLDER, exist_ok=True)
    csv_files = [f for f in os.listdir(filtered_folder) if f.endswith('.csv')]
    if len(csv_files) == 0:
        print(f"⚠️  未在 {filtered_folder} 中找到CSV文件")
        return

    print(f"🔍 找到 {len(csv_files)} 个已滤波CSV文件，开始批量绘制频谱：")
    for idx, filename in enumerate(csv_files, 1):
        file_path = os.path.join(filtered_folder, filename)
        print(f"\n--- 第 {idx}/{len(csv_files)} 个文件 ---")
        filter_instance.plot_filtered_file_spectrum(file_path)
        gc.collect()


def main():
    try:
        print("=" * 80)
        print(f"原始文件路径：{RAW_FILE_FOLDER}")
        print(f"保存文件路径：{SAVE_FOLDER}")
        print(f"滤波配置：四阶巴特沃斯带通（{BP_LOWCUT}Hz~{BP_HIGHCUT}Hz）+ 陷波（{NOTCH_LOW}Hz~{NOTCH_HIGH}Hz抑制）")
        print(f"频谱配置：Welch方法（NFFT={WELCH_NFFT}, Overlap={WELCH_OVERLAP}），显示范围{SPECTRUM_FREQ_RANGE}Hz")
        print(f"可视化模式：{'浏览器交互式' if VISUALIZATION_MODE == 1 else '保存静态图片' if VISUALIZATION_MODE == 2 else '关闭'}")
        print("处理流程：读取文件 → 时间戳去重 → EMG滤波 → 保存文件 → 绘制波形+频谱图")
        print("=" * 80)

        # 初始化滤波器
        emg_filter = MyoEMGFilter()

        # -------------------------- 新增：已滤波文件频谱绘制逻辑 --------------------------
        if PLOT_FILTERED_SPECTRUM_ONLY:
            print("\n📌 运行模式：仅绘制已滤波文件频谱")
            if BATCH_PLOT_FILTERED:
                # 批量绘制文件夹下所有已滤波文件
                batch_plot_filtered_spectrum(emg_filter, FILTERED_FOLDER_PATH)
            else:
                # 绘制单个已滤波文件
                if os.path.exists(FILTERED_FILE_PATH):
                    emg_filter.plot_filtered_file_spectrum(FILTERED_FILE_PATH)
                else:
                    print(f"❌ 单文件绘制失败：{FILTERED_FILE_PATH} 不存在")
        else:
            # 原有滤波流程
            if BATCH_PROCESS:
                batch_process_files(emg_filter, RAW_FILE_FOLDER, SAVE_FOLDER)
            else:
                single_file_path = os.path.join(RAW_FILE_FOLDER, "2.5kg_弯举_波动17.csv")
                #single_file_path = os.path.join(RAW_FILE_FOLDER, "opensignals_002108351886_2026-03-27_18-27-22.csv")
                #single_file_path = os.path.join(RAW_FILE_FOLDER, "opensignals_002108351886_2026-03-30_19-24-23.csv")
                if os.path.exists(single_file_path):
                    process_single_file(emg_filter, single_file_path, SAVE_FOLDER)
                else:
                    print(f"❌ 单文件演示失败：{single_file_path} 不存在")

        print("\n📋 所有文件处理完成！")
        gc.collect()
    except Exception as e:
        print(f"\n❌ 程序异常终止：{str(e)}")
        gc.collect()
        exit(1)


if __name__ == "__main__":
    main()