#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LOSO training/testing for PPG-DaLiA window dataset (npz)

+ Knowledge Distillation (KD) integrated based on:
"Replacing Attention with Modality-wise Convolution for Energy-Efficient PPG-based Heart Rate Estimation using Knowledge Distillation"

KD losses (paper Eq.10-13):
- LHard: MAE(student, y)
- LSoft: MAE(student, teacher)
- LRel : MSE(softmax(R_s), softmax(R_t)) where R is penultimate (relational) vector
- LKD  : gamma*(beta*LHard + (1-beta)*LSoft) + (1-gamma)*LRel

This script supports offline KD per LOSO fold:
- --kd_stage teacher_only : train teacher, save best_teacher.pt
- --kd_stage student_only : load teacher, train student with KD
- --kd_stage both         : train teacher then student in same run

Your original design kept:
- physiologically-safe augmentation (PPG+ACC)
- motion-aware attentive pooling
- HR=base(activity)+delta(signal), IBI head, consistency loss
- transition down-weighting + motion-weighted loss
- per-epoch TEST predictions saved to NPZ
- early stop by val smooth5 MAE

中文总说明（答辩时可以按这个顺序讲）：
1. 任务目标：
   代码用于基于 PPG 和 ACC 可穿戴传感器信号估计心率 HR。
   PPG 反映血容量变化，直接包含心率周期信息；ACC 反映运动状态，
   主要用于识别和抑制运动伪影。

2. 实验方式：
   使用 LOSO（Leave-One-Subject-Out）跨被试验证。每次留一个被试作为测试集，
   其余被试训练，并额外留一个被试做验证集。这样可以检验模型对“未见过的人”的泛化能力。

3. 模型思路：
   学生模型是最终希望使用的轻量模型：PPG/ACC 多尺度卷积编码 -> 融合 -> Mamba 时序建模
   -> 运动感知池化 -> 输出心率。教师模型在学生基础上加入 PPG-ACC 跨模态注意力，
   表达能力更强，但计算更重。

4. 知识蒸馏：
   先训练教师，再训练学生。学生不仅学习真实 HR 标签，还学习教师输出的软心率预测，
   以及教师中间层的关系向量 R。这样希望把教师较强的跨模态建模能力迁移到轻量学生模型中。
"""

from __future__ import annotations

import json
import math
import random
import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Union, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

try:
    from torch.cuda.amp import autocast, GradScaler
except Exception:
    autocast = None
    GradScaler = None


# =========================
# Paths
# =========================
# 这里是训练数据和模型输出的固定路径：
# WINDOWS_DIR 存放已经切好的 windows_S*.npz 窗口数据；
# SAVE_ROOT/SAVE_SPLIT 用来保存每个被试 LOSO 实验的 checkpoint、预测结果和汇总指标。
WINDOWS_DIR = Path("/home/featurize/work/PPG_FieldStudy/windows_out")
SAVE_ROOT = Path("/home/featurize/work/data_augment/record_model")
SAVE_SPLIT = "LOSO_LiteDual_AttnPool_Aug_V1_KD_PULSEStyle"


# =========================
# Logging helper
# =========================
def log_print(msg: str, verbose: bool = True):
    """统一控制日志输出；verbose=False 时可以减少训练过程打印。"""
    if verbose:
        print(msg, flush=True)


# =========================
# Repro
# =========================
def seed_everything(seed: int = 42):
    """固定 Python/Numpy/PyTorch 随机种子，尽量保证每次实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =========================
# Metrics & saving
# =========================
def mae_np(a: np.ndarray, b: np.ndarray) -> float:
    """普通 MAE，用于评价预测心率和真实心率的平均绝对误差。"""
    return float(np.mean(np.abs(a - b)))


def smooth_1d(x: np.ndarray, k: int = 5) -> np.ndarray:
    """对预测序列做 k 点滑动平均，减少单个窗口预测的抖动。"""
    if k <= 1:
        return x
    pad = k // 2
    x_pad = np.pad(x, (pad, pad), mode="edge")
    w = np.ones(k, dtype=np.float32) / k
    y = np.convolve(x_pad, w, mode="valid")
    return y.astype(np.float32)


def smooth5_mae(pred: np.ndarray, y: np.ndarray, t_center: np.ndarray) -> float:
    """先按时间排序，再对预测心率做 5 点平滑，最后计算 MAE。"""
    idx = np.argsort(t_center.astype(np.float64))
    pred_s = pred[idx]
    y_s = y[idx]
    pred_sm = smooth_1d(pred_s, k=5)
    return mae_np(pred_sm, y_s)


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def save_epoch_npz(
    test_sid: str,
    epoch: int,
    pred: np.ndarray,
    y: np.ndarray,
    t_center: np.ndarray,
    activity: np.ndarray,
    trans20: Optional[np.ndarray],
    extra: Dict,
):
    """把每一轮在测试被试上的预测保存下来，便于后续画图、复查最好 epoch。"""
    out_dir = SAVE_ROOT / SAVE_SPLIT / test_sid
    ensure_dir(out_dir)
    out_path = out_dir / f"epoch_{epoch:03d}.npz"
    payload = {
        "pred_hr": pred.astype(np.float32),
        "y_hr": y.astype(np.float32),
        "t_center": t_center.astype(np.float32),
        "activity": activity.astype(np.int32),
        "meta_json": np.array([json.dumps(extra, ensure_ascii=False)], dtype=object),
    }
    if trans20 is not None:
        payload["trans_20s"] = trans20.astype(bool)
    np.savez_compressed(out_path, **payload)
    return str(out_path)


def count_params_k(model: nn.Module) -> float:
    """统计模型参数量，单位是 K。答辩时可用于比较教师和学生模型规模。"""
    return float(sum(p.numel() for p in model.parameters()) / 1000.0)


# =========================
# Dataset
# =========================
class WindowsNPZDataset(Dataset):
    """
    Loads windows_S*.npz with keys:
      x_ppg: (N, L) float
      x_acc: (N, L, 3) float  [optional]
      y_hr:  (N,) float
      activity: (N,) int
      t_center: (N,) float
      trans_20s: (N,) bool    [optional]

    数据集类负责把离线切好的窗口数据转换成 PyTorch 训练样本。
    一个样本对应一个时间窗口，包含：
    - ppg：PPG 波形，形状 (L,)
    - acc：三轴加速度，形状 (L, 3)
    - y_hr：该窗口真实心率
    - activity：活动类别，用于估计不同活动状态下的心率基线
    - t_center：窗口中心时间，用于测试时按时间排序和平滑
    - trans20：是否处于活动转场附近，用于 loss 降权

    这里没有在 Dataset 中做复杂频域处理，而是保留时域信号，
    后面交给多尺度卷积和 Mamba 自动学习时序特征。
    """
    def __init__(
        self,
        npz_paths: List[Path],
        use_acc: bool = True,
        per_window_robust_norm: bool = True,
        training_aug: bool = False,
        aug_cfg: Optional[Dict] = None,
    ):
        # self.items 只保存 (被试编号, 窗口下标)，真正的数据放在 self.data 中；
        # 这样多个被试的数据可以统一组成一个 PyTorch Dataset。
        self.items: List[Tuple[str, int]] = []
        self.data: Dict[str, Dict] = {}
        self.use_acc = use_acc
        self.per_window_robust_norm = per_window_robust_norm
        self.training_aug = training_aug
        self.aug_cfg = aug_cfg or {}

        for p in npz_paths:
            # 每个 npz 对应一个被试，例如 windows_S1.npz -> sid="S1"。
            d = np.load(p, allow_pickle=True)
            sid = p.stem.replace("windows_", "")
            self.data[sid] = {
                "x_ppg": d["x_ppg"].astype(np.float32),
                "y_hr": d["y_hr"].astype(np.float32),
                "activity": d["activity"].astype(np.int32),
                "t_center": d["t_center"].astype(np.float32),
            }
            if use_acc and "x_acc" in d.files:
                self.data[sid]["x_acc"] = d["x_acc"].astype(np.float32)
            if "trans_20s" in d.files:
                self.data[sid]["trans_20s"] = d["trans_20s"].astype(bool)

            n = self.data[sid]["x_ppg"].shape[0]
            # 将每个窗口都登记为一个可索引样本。
            # 这样 DataLoader shuffle 的时候可以在多个被试、多个窗口之间打乱。
            for i in range(n):
                self.items.append((sid, i))

    @staticmethod
    def robust_norm_1d(x: np.ndarray) -> np.ndarray:
        """PPG 使用中位数和四分位距做鲁棒归一化，降低异常峰值影响。"""
        med = np.median(x)
        q1 = np.quantile(x, 0.25)
        q3 = np.quantile(x, 0.75)
        iqr = (q3 - q1) + 1e-6
        return ((x - med) / iqr).astype(np.float32)

    @staticmethod
    def zscore(x: np.ndarray) -> np.ndarray:
        """ACC 每个轴单独做 z-score 标准化。"""
        m = float(np.mean(x))
        s = float(np.std(x)) + 1e-6
        return ((x - m) / s).astype(np.float32)

    def _augment_ppg_acc(self, ppg: np.ndarray, acc: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fast, physiologically-safe augmentations (time-domain, stable).
        ppg: (L,), acc: (L,3)

        训练阶段的数据增强：
        - PPG：幅值缩放、基线漂移、高斯噪声、短片段遮挡、小范围平移；
        - ACC：整体幅值缩放、随机丢弃一个轴。
        这些增强只改变信号形态，不改变标签心率，目的是提高模型抗噪声和抗运动伪影能力。
        """
        L = ppg.shape[0]
        cfg = self.aug_cfg

        # probabilities
        # 以下 p_* 是每种增强被触发的概率；增强只在 training_aug=True 时使用，
        # 验证集和测试集保持原始信号，保证评价公平。
        p_amp   = float(cfg.get("p_amp", 0.8))
        p_base  = float(cfg.get("p_base", 0.5))
        p_noise = float(cfg.get("p_noise", 0.6))
        p_mask  = float(cfg.get("p_mask", 0.5))
        p_shift = float(cfg.get("p_shift", 0.3))
        p_acc_s = float(cfg.get("p_acc_scale", 0.7))
        p_acc_d = float(cfg.get("p_acc_drop", 0.3))

        # ranges
        # 以下参数控制增强幅度。范围设置较小，是为了模拟真实采集噪声，
        # 避免增强过强导致心率标签不再合理。
        amp_lo, amp_hi = cfg.get("amp_range", (0.85, 1.15))
        base_amp = cfg.get("base_amp", (0.02, 0.08))
        base_f   = cfg.get("base_freq", (0.2, 0.6))
        noise_s  = cfg.get("noise_sigma", (0.01, 0.03))
        mask_fr  = cfg.get("mask_frac", (0.05, 0.12))
        shift_rg = int(cfg.get("shift_rg", 3))
        acc_sc   = cfg.get("acc_scale", (0.9, 1.1))

        # --- PPG amplitude scaling
        # 幅值缩放：模拟佩戴松紧、皮肤接触、传感器增益差异导致的 PPG 幅度变化。
        if np.random.rand() < p_amp:
            ppg = ppg * np.random.uniform(amp_lo, amp_hi)

        # --- baseline wander (low-freq sine)
        # 基线漂移：模拟手腕运动或传感器接触变化带来的低频漂移。
        if np.random.rand() < p_base:
            t = np.linspace(0, 1, L, endpoint=False).astype(np.float32)
            freq = np.random.uniform(base_f[0], base_f[1])
            amp = np.random.uniform(base_amp[0], base_amp[1])
            phase = np.random.uniform(0, 2 * np.pi)
            ppg = ppg + amp * np.sin(2 * np.pi * freq * t + phase).astype(np.float32)

        # --- gaussian noise
        # 高斯噪声：模拟传感器随机噪声，提高模型对小扰动的鲁棒性。
        if np.random.rand() < p_noise:
            sigma = np.random.uniform(noise_s[0], noise_s[1])
            ppg = ppg + (np.random.randn(L).astype(np.float32) * sigma)

        # --- time mask
        # 时间遮挡：模拟某一小段信号质量变差或缺失，训练模型不要过度依赖单个局部片段。
        if np.random.rand() < p_mask:
            mmin = max(1, int(mask_fr[0] * L))
            mmax = max(mmin, int(mask_fr[1] * L))
            m = np.random.randint(mmin, mmax + 1)
            s = np.random.randint(0, L - m + 1)
            fill = float(np.median(ppg))
            ppg[s:s + m] = fill

        # --- small shift
        # 小范围平移：模拟窗口切分时边界略有偏差，但整体心率标签不变。
        if np.random.rand() < p_shift:
            shift = np.random.randint(-shift_rg, shift_rg + 1)
            if shift != 0:
                ppg = np.roll(ppg, shift)

        # --- ACC magnitude scaling
        # ACC 缩放：模拟不同佩戴者运动幅度、设备坐标系或传感器灵敏度差异。
        if np.random.rand() < p_acc_s:
            acc = acc * np.random.uniform(acc_sc[0], acc_sc[1])

        # --- ACC channel dropout
        # ACC 通道丢弃：让模型不要完全依赖某一个加速度轴，提高对姿态变化的适应性。
        if np.random.rand() < p_acc_d:
            c = np.random.randint(0, 3)
            acc[:, c] = 0.0

        return ppg.astype(np.float32), acc.astype(np.float32)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int):
        # 取出一个窗口样本，最终返回给 DataLoader 的都是 torch.Tensor。
        sid, i = self.items[idx]
        d = self.data[sid]

        ppg = d["x_ppg"][i]  # (L,)
        if self.use_acc and "x_acc" in d:
            acc = d["x_acc"][i]  # (L,3)
        else:
            acc = np.zeros((ppg.shape[0], 3), dtype=np.float32)

        # robust norm (per window)
        # 每个窗口单独归一化，而不是全数据集归一化：
        # 这样可以减少不同被试、不同佩戴状态造成的幅值分布差异。
        if self.per_window_robust_norm:
            ppg = self.robust_norm_1d(ppg)
            acc = np.stack([self.zscore(acc[:, c]) for c in range(3)], axis=-1)

        # augmentation (train only)
        # 只有训练集做增强；验证/测试阶段必须关闭增强，否则指标不稳定也不公平。
        if self.training_aug:
            ppg, acc = self._augment_ppg_acc(ppg, acc)

        y = float(d["y_hr"][i])
        act = int(d["activity"][i])
        t = float(d["t_center"][i])
        trans20_arr = d.get("trans_20s", None)
        trans20_i = bool(trans20_arr[i]) if trans20_arr is not None else False

        y_ibi = 60.0 / max(1e-3, y)
        # IBI（Inter-Beat Interval）和 HR 的关系是 IBI = 60 / HR。
        # 代码额外预测 IBI，是为了加入生理一致性约束：HR 和 IBI 不能互相矛盾。

        # motion intensity: RMS of ACC magnitude
        # 运动强度用于两处：
        # 1. attentive pooling 中降低高运动片段权重；
        # 2. loss 中对运动强的样本加权，让模型更关注困难样本。
        acc_t = torch.from_numpy(acc).float()  # (L,3)
        acc_mag = torch.sqrt(torch.clamp((acc_t ** 2).sum(dim=-1), min=1e-8))  # (L,)
        motion_rms = torch.sqrt(torch.mean(acc_mag ** 2))  # scalar

        return {
            "sid": sid,
            "ppg": torch.from_numpy(ppg).float(),          # (L,)
            "acc": acc_t,                                  # (L,3)
            "y_hr": torch.tensor(y, dtype=torch.float32),
            "y_ibi": torch.tensor(y_ibi, dtype=torch.float32),
            "activity": torch.tensor(act, dtype=torch.long),
            "t_center": torch.tensor(t, dtype=torch.float32),
            "trans20": torch.tensor(int(trans20_i), dtype=torch.long),
            "motion_rms": motion_rms.float(),               # ()
        }


# ======================================================================
# ✅ Mamba (inline) with FAST SCAN
# ======================================================================
def scan_linear_recurrence_fast(deltaA: torch.Tensor, BX: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """
    Fast vectorized scan for:
      h_t = deltaA_t * h_{t-1} + BX_t
    deltaA, BX: (B, L, ED, N) with deltaA > 0

    这是 Mamba/SSM 的核心递推计算。原始形式需要按时间步循环，
    这里用 cumprod + cumsum 做向量化扫描，加快长序列时序建模。

    答辩讲法：
    Mamba 属于状态空间模型，它会维护一个随时间更新的隐藏状态 h_t。
    递推公式 h_t = A_t * h_{t-1} + B_t * x_t 表示：
    - A_t 控制过去状态保留多少；
    - B_t * x_t 控制当前输入写入多少；
    - 最后再由 C_t 把隐藏状态读出为当前特征。
    这里的 fast scan 是工程实现，用来避免 Python for 循环带来的速度瓶颈。
    """
    if deltaA.ndim != 4 or BX.ndim != 4:
        raise ValueError(f"scan expects 4D tensors, got deltaA={deltaA.shape}, BX={BX.shape}")
    if deltaA.shape != BX.shape:
        raise ValueError(f"shape mismatch: deltaA={deltaA.shape}, BX={BX.shape}")

    a = deltaA.clamp(min=eps)
    P = torch.cumprod(a, dim=1)
    invP = 1.0 / (P + eps)
    S = torch.cumsum(BX * invP, dim=1)
    hs = P * S
    return hs


class _Chomp1d(nn.Module):
    """裁掉因因果卷积 padding 多出来的尾部，保持输出长度和输入长度一致。"""
    def __init__(self, chomp: int):
        super().__init__()
        self.chomp = int(chomp)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.chomp <= 0:
            return x
        return x[:, :, :-self.chomp].contiguous()


class TCN(nn.Module):
    """
        Minimal TCN:
        Accepts x in (B,L,C) or (B,C,L). Returns (B,L,output_size).

        这里的 TCN 用在 MambaBlock 前面，先用膨胀卷积捕捉局部时序模式，
        再交给 SSM/Mamba 建模更长的依赖。

        为什么要加 TCN：
        PPG 信号局部形态很重要，例如波峰、波谷、上升沿和下降沿。
        TCN 的卷积核可以先提取这些局部波形模式；Mamba 再在更长时间范围内
        建模心率周期变化和运动干扰的持续影响。
    """
    def __init__(
        self,
        input_size: int,
        output_size: int,
        num_channels: List[int],
        kernel_size: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.input_size = int(input_size)
        self.output_size = int(output_size)
        self.kernel_size = int(kernel_size)
        self.dropout = float(dropout)

        layers = []
        in_ch = self.input_size
        for i, out_ch in enumerate(num_channels):
            dilation = 2 ** i
            pad = (self.kernel_size - 1) * dilation
            layers.append(nn.Conv1d(in_ch, out_ch, kernel_size=self.kernel_size, dilation=dilation, padding=pad))
            layers.append(_Chomp1d(pad))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(self.dropout))
            in_ch = out_ch

        self.net = nn.Sequential(*layers) if layers else nn.Identity()
        self.proj = nn.Conv1d(in_ch, self.output_size, kernel_size=1) if in_ch != self.output_size else nn.Identity()
        self.res_proj = nn.Conv1d(self.input_size, self.output_size, kernel_size=1) if self.input_size != self.output_size else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"TCN expects 3D input, got {tuple(x.shape)}")

        if x.shape[-1] == self.input_size:
            x_bcl = x.transpose(1, 2).contiguous()
        elif x.shape[1] == self.input_size:
            x_bcl = x.contiguous()
        else:
            raise ValueError(f"TCN cannot infer layout for shape={tuple(x.shape)} with input_size={self.input_size}")

        y = self.net(x_bcl)
        y = self.proj(y)
        res = self.res_proj(x_bcl)
        out = y + res
        return out.transpose(1, 2).contiguous()


@dataclass
class MambaConfig:
    # Mamba 主干的超参数配置。d_model 是 token 特征维度，n_layers 是残差块层数。
    d_model: int
    n_layers: int
    dt_rank: Union[int, str] = "auto"
    d_state: int = 16
    expand_factor: float = 2.0
    d_conv: int = 4
    dropout: float = 0.2

    dt_min: float = 0.001
    dt_max: float = 0.1
    dt_init: str = "random"
    dt_scale: float = 1.0
    dt_init_floor: float = 1e-4

    rms_norm_eps: float = 1e-5
    bias: bool = False

    def __post_init__(self):
        # d_inner 是 Mamba 内部通道数；dt_rank="auto" 时按 d_model 自动给时间步参数降维。
        # 本代码保留原设计 d_inner = d_model // 2，目的是控制参数量和计算量。
        self.d_inner = self.d_model // 2  # keep your behavior: ED = D//2
        if self.dt_rank == "auto":
            self.dt_rank = math.ceil(self.d_model / 16)


class RMSNorm(nn.Module):
    """RMSNorm 比 LayerNorm 更轻量，用在每个 Mamba 残差块前稳定训练。"""
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return out * self.weight


class MambaBlock(nn.Module):
    """
    x: (B,L,D) -> (B,L,D)

    单个 Mamba 混合块：
    - in_proj 把输入拆成 x_branch 和 z_branch；
    - x_branch 经过 TCN + SSM，负责时序状态建模；
    - z_branch 经过 TCN，作为门控/辅助分支；
    - 两支拼接后投影回 d_model。

    可以理解为：
    x_branch 负责“真正的时序状态更新”，学习信号随时间的动态变化；
    z_branch 类似门控/辅助特征，保留另一部分输入信息；
    最后合并两路信息，既保留局部卷积特征，又获得长程时序建模能力。
    """
    def __init__(self, config: MambaConfig):
        super().__init__()
        self.config = config

        self.in_proj = nn.Linear(config.d_model, 2 * config.d_inner, bias=config.bias)
        self.x_proj = nn.Linear(config.d_inner, config.dt_rank + 2 * config.d_state, bias=False)
        self.dt_proj = nn.Linear(config.dt_rank, config.d_inner, bias=True)

        # dt init
        # delta 表示状态更新的时间步长。初始化到一个合理范围内，
        # 可以避免训练刚开始时状态更新过快或过慢。
        dt_init_std = (config.dt_rank ** -0.5) * config.dt_scale
        if config.dt_init == "constant":
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        elif config.dt_init == "random":
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        dt = torch.exp(
            torch.rand(config.d_inner) * (math.log(config.dt_max) - math.log(config.dt_min)) + math.log(config.dt_min)
        ).clamp(min=config.dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

        # S4D init
        # A_log 和 D 是状态空间模型中的可学习参数：
        # A 控制状态衰减，D 是跳连项，用来保留一部分当前输入。
        A = torch.arange(1, config.d_state + 1, dtype=torch.float32).repeat(config.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(config.d_inner))

        self.out_proj = nn.Linear(config.d_inner * 2, config.d_model, bias=config.bias)

        self.tcn = TCN(config.d_inner, config.d_inner, [config.d_inner], kernel_size=3, dropout=config.dropout)
        self.tcn_z = TCN(config.d_inner, config.d_inner, [config.d_inner], kernel_size=3, dropout=config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"MambaBlock expects (B,L,D), got {tuple(x.shape)}")

        # 输入 x 的形状是 (B, L, D)：
        # B=batch size，L=窗口长度，D=特征维度。
        # in_proj 后拆成两路，每一路维度都是 d_inner。
        xz = self.in_proj(x)
        x_branch, z_branch = xz.chunk(2, dim=-1)

        # x_branch 先过 TCN 提取局部波形，再进 SSM 做长序列动态建模。
        x_branch = F.silu(self.tcn(x_branch))
        y = self.ssm(x_branch)

        # z_branch 不进 SSM，只做卷积变换，作为补充信息和门控式特征。
        z_branch = F.silu(self.tcn_z(z_branch))
        out = torch.cat([y, z_branch], dim=-1)
        out = self.out_proj(out)
        return out

    def ssm(self, x: torch.Tensor) -> torch.Tensor:
        # SSM 部分实现选择性状态空间模型：
        # 根据当前输入动态生成 delta、B、C，再递推隐藏状态 h_t。
        x_f = x.float()

        A = (-torch.exp(self.A_log.float()))       # (ED,N)
        D = self.D.float()                         # (ED,)

        # x_proj 根据输入内容生成 delta、B、C，体现“选择性”：
        # 不同时间点、不同样本可以有不同的状态更新方式。
        deltaBC = self.x_proj(x_f)
        delta, B, C = torch.split(deltaBC, [self.config.dt_rank, self.config.d_state, self.config.d_state], dim=-1)

        # delta 经 softplus 保证为正，代表每个时间步的状态更新强度。
        delta = self.dt_proj.weight @ delta.transpose(1, 2)
        delta = delta.transpose(1, 2)
        delta = F.softplus(delta + self.dt_proj.bias.float())    # (B,L,ED)

        deltaA = torch.exp(delta.unsqueeze(-1) * A)              # (B,L,ED,N)
        deltaB = delta.unsqueeze(-1) * B.unsqueeze(2)            # (B,L,ED,N)
        BX = deltaB * x_f.unsqueeze(-1)                          # (B,L,ED,N)

        # hs 是所有时间步的隐藏状态；再用 C 读出，并加上 D*x 的直接通路。
        hs = scan_linear_recurrence_fast(deltaA, BX)
        y = (hs * C.unsqueeze(2)).sum(dim=-1)
        y = y + D * x_f
        return y.to(dtype=x.dtype)


class ResidualBlock(nn.Module):
    """标准残差结构：先归一化，再经过 MambaBlock，最后和原输入相加。"""
    def __init__(self, config: MambaConfig):
        super().__init__()
        self.norm = RMSNorm(config.d_model, config.rms_norm_eps) #这里就是先进行归一化， 之后再进入Mamba模块
        self.mixer = MambaBlock(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mixer(self.norm(x))


class Mamba(nn.Module):
    """把多个 ResidualBlock 串起来，形成完整的 Mamba 时序主干。"""
    def __init__(self, config: MambaConfig):
        super().__init__()
        self.layers = nn.ModuleList([ResidualBlock(config) for _ in range(config.n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


# =========================
# Encoders + Motion-aware attentive pooling
# =========================
class MultiScaleEncoder(nn.Module):
    """
    Multi-scale conv branches

    多尺度一维卷积编码器：
    3/7/15/31 四种卷积核同时提取短周期和较长周期的局部波形特征。
    PPG 和 ACC 都先经过这个编码器。

    答辩讲法：
    PPG 的有效信息不只在某一个固定尺度上。较小卷积核更关注尖锐变化，
    较大卷积核能覆盖更长的波形上下文。四个分支拼接后，相当于把不同时间尺度
    的局部模式融合起来，提高对不同心率、不同运动状态的适应性。
    """
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        if out_ch % 4 != 0:
            raise ValueError("out_ch must be divisible by 4")
        mid = out_ch // 4
        self.b1 = nn.Conv1d(in_ch, mid, 3, padding=1)
        self.b2 = nn.Conv1d(in_ch, mid, 7, padding=3)
        self.b3 = nn.Conv1d(in_ch, mid, 15, padding=7)
        self.b4 = nn.Conv1d(in_ch, mid, 31, padding=15)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 输入形状为 (B, C, L)，四个卷积分支输出在通道维拼接。
        x = torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1)
        return self.act(self.bn(x))


class AttentivePool(nn.Module):
    """
    feat = sum_t softmax(score(x_t) - gamma*motion_t) * x_t

    运动感知注意力池化：
    普通注意力会学习每个时间点的重要性，这里额外减去 gamma * motion_seq，
    让运动强、伪影可能更重的时间片段获得更低权重。

    为什么不用简单平均池化：
    一个窗口内不是所有时间点质量都一样。PPG 在剧烈运动时可能被污染，
    简单平均会把好片段和坏片段混在一起；注意力池化可以让模型自动选择
    更可信的时间片段。再引入 ACC 运动强度，相当于给注意力一个生理/运动先验。
    """
    def __init__(self, d_model: int):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )
        self.gamma = nn.Parameter(torch.tensor(1.0))

    def forward(self, x: torch.Tensor, motion_seq: torch.Tensor) -> torch.Tensor:
        # x: (B,L,D), motion_seq: (B,L)
        # score(x_t) 是模型学到的时间权重，motion_seq 是由 ACC 幅值算出的运动强度。
        s = self.score(x).squeeze(-1)  # (B,L)
        g = self.gamma.clamp(0.0, 5.0)
        # gamma 是可学习参数，表示运动强度对注意力分数的惩罚力度；
        # clamp 限制范围，避免训练中惩罚过大导致注意力退化。
        s = s - g * motion_seq
        w = torch.softmax(s, dim=1)   # (B,L)
        # w 是每个时间点的权重，所有时间点权重和为 1。
        feat = torch.sum(x * w.unsqueeze(-1), dim=1)  # (B,D)
        return feat


class LiteDualBaselineDelta(nn.Module):
    """
    STUDENT (your original):
    HR = base(activity) + delta(signal)
    PPG(3ch) + ACC(4ch: xyz+mag) -> encoders -> fuse(conv) -> Mamba -> attentive pool -> heads

    KD needs a "penultimate relational vector" R_hat for LRel.
    We add rel_head(feat)->R_hat (does NOT change hr head).

    学生模型特点：
    - 结构较轻，不使用显式的跨模态注意力；
    - PPG 和 ACC 分别编码后直接融合；
    - 预测心率拆成 activity base + signal delta，符合不同活动有不同心率基线的思路；
    - rel_head 只服务于知识蒸馏中的关系特征对齐，不直接参与心率输出。

    学生模型的数据流：
    1. ppg -> 构造 PPG/VPG/APG 三通道；
    2. acc -> 拼接三轴 ACC 和 ACC 模长，形成四通道；
    3. PPG 和 ACC 分别用多尺度卷积编码；
    4. 拼接并用 1x1 卷积融合成统一时序特征；
    5. Mamba 建模窗口内的时间依赖；
    6. 运动感知注意力池化得到窗口级特征 feat；
    7. HR = 活动基线 head_base(activity) + 信号偏移 head_delta(feat)；
    8. 同时输出 IBI 和 rel，用于生理约束和知识蒸馏。
    """
    def __init__(
        self,
        d_model: int = 128,
        n_activity: int = 9,
        dropout: float = 0.1,
        mamba_layers: int = 2,
        mamba_d_state: int = 16,
        rel_dim: int = 32,
    ):
        super().__init__()
        self.n_activity = n_activity
        self.rel_dim = int(rel_dim)

        self.ppg_enc = nn.Sequential(
            # PPG 输入不是单通道，而是 PPG + 一阶差分 VPG + 二阶差分 APG，
            # 让模型同时看到原始波形、上升/下降速度和加速度变化。
            MultiScaleEncoder(3, 64),
            nn.Conv1d(64, d_model, 1),
        )
        self.acc_enc = nn.Sequential(
            # ACC 输入为 x/y/z 三轴 + 合加速度模长，共 4 通道。
            MultiScaleEncoder(4, 64),
            nn.Conv1d(64, d_model, 1),
        )

        self.fuse = nn.Sequential(
            # 把 PPG 特征和 ACC 特征在通道维拼接后，用 1x1 卷积融合回 d_model。
            nn.Conv1d(2 * d_model, d_model, kernel_size=1),
            nn.BatchNorm1d(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

        self.backbone = Mamba(MambaConfig(
            d_model=d_model,
            n_layers=mamba_layers,
            d_state=mamba_d_state,
            dropout=dropout,
        ))

        self.pool = AttentivePool(d_model)

        self.act_embed = nn.Embedding(n_activity, d_model)
        # 活动类型 embedding 用于估计该活动下的心率基线 base(activity)。
        self.act_to_feat = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

        # Heads
        # head_base: 根据活动类型估计基础心率；
        # head_delta: 根据生理信号估计相对基础心率的偏移；
        # head_ibi: 额外预测 IBI，用于和 HR 做生理一致性约束。
        self.head_base = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, 1))
        self.head_delta = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        self.head_ibi = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
            nn.Softplus(),
        )

        # Penultimate relational vector for KD (paper's R_hat)
        # rel_head 输出的是学生的“关系向量” R_hat。
        # 它不是最终预测值，而是中间表示，用来和教师关系向量 R 对齐。
        # 这样学生学到的不只是教师最后给出的 HR 数字，还包括教师怎样组织特征。
        self.rel_head = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(256, self.rel_dim),
        )

    def forward(self, ppg: torch.Tensor, acc: torch.Tensor, activity: torch.Tensor, return_rel: bool = False):
        # ppg: (B,L), acc: (B,L,3)
        # 构造 VPG/APG：相当于给 PPG 增加速度和加速度信息。
        # VPG 是 PPG 的一阶差分，突出波形上升/下降速度；
        # APG 是二阶差分，突出波形弯曲变化。它们常用于脉搏波形分析。
        vpg = torch.diff(ppg, dim=-1, prepend=ppg[:, :1])
        apg = torch.diff(vpg, dim=-1, prepend=vpg[:, :1])
        ppg_in = torch.stack([ppg, vpg, apg], dim=1)  # (B,3,L)

        acc_mag = torch.sqrt(torch.clamp((acc ** 2).sum(dim=-1), min=1e-8))  # (B,L)
        # acc_mag 是三轴加速度模长，表示总体运动强度，不依赖具体坐标轴方向。
        acc4 = torch.cat([acc, acc_mag.unsqueeze(-1)], dim=-1)              # (B,L,4)

        x_ppg = self.ppg_enc(ppg_in)                 # (B,D,L)
        x_acc = self.acc_enc(acc4.transpose(1, 2))   # (B,D,L)

        x = self.fuse(torch.cat([x_ppg, x_acc], dim=1)).transpose(1, 2)  # (B,L,D)
        # Conv1d 输出是 (B,D,L)，Mamba 需要 (B,L,D)，所以这里转置。
        x = self.backbone(x)                         # (B,L,D)

        a = self.act_embed(torch.clamp(activity, 0, self.n_activity - 1))  # (B,D)
        a_feat = self.act_to_feat(a)                                       # (B,D)

        feat = self.pool(x, acc_mag)               # (B,D)
        # feat 是整个窗口的综合表示，后面的 HR delta、IBI、rel 都基于它得到。

        hr_base = self.head_base(a_feat).squeeze(-1)
        hr_delta = self.head_delta(feat).squeeze(-1)
        # 最终心率 = 活动基线 + 信号修正量。
        hr = hr_base + hr_delta

        ibi = self.head_ibi(feat).squeeze(-1) + 1e-4
        # Softplus 保证 IBI 为正，再加 1e-4 避免后面 60/IBI 出现除零。

        if return_rel:
            rel = self.rel_head(feat)  # (B,rel_dim)
            return hr, ibi, rel

        return hr, ibi


class TeacherMHCA(nn.Module):
    """
    TEACHER:
    Same encoders/backbone/pool/heads style, but adds a multi-head cross-attention
    between PPG sequence (query) and ACC sequence (key/value), to inject relational reasoning.

    Outputs penultimate relational vector R for KD (paper's R).

    教师模型特点：
    - 和学生模型保持大体相同的输入、主干和输出形式；
    - 额外加入 Multi-Head Cross-Attention，让 PPG token 去关注 ACC token；
    - 教师模型通常表达能力更强，训练好后用来给学生提供软标签和关系特征。

    和学生的关键区别：
    学生是“PPG 特征 + ACC 特征直接融合”，教师是“PPG token 通过多头注意力主动查询 ACC token”。
    也就是说，教师可以显式学习在每个时间位置上，运动信息如何影响 PPG 表征。
    这种跨模态关系是教师较强的地方，后面通过 rel 蒸馏迁移给学生。
    """
    def __init__(
        self,
        d_model: int = 128,
        n_activity: int = 9,
        dropout: float = 0.1,
        mamba_layers: int = 2,
        mamba_d_state: int = 16,
        rel_dim: int = 32,
        attn_heads: int = 4,
    ):
        super().__init__()
        self.n_activity = n_activity
        self.rel_dim = int(rel_dim)

        self.ppg_enc = nn.Sequential(
            MultiScaleEncoder(3, 64),
            nn.Conv1d(64, d_model, 1),
        )
        self.acc_enc = nn.Sequential(
            MultiScaleEncoder(4, 64),
            nn.Conv1d(64, d_model, 1),
        )

        # Feature-level / sequence-level MHCA (we use sequence-level tokens for stronger signal-motion correlation)
        # 多头跨模态注意力：query 来自 PPG，key/value 来自 ACC，
        # 让教师显式学习“PPG 心率信号”和“运动干扰信号”的对应关系。
        self.mhca = nn.MultiheadAttention(embed_dim=d_model, num_heads=int(attn_heads), dropout=dropout, batch_first=True)
        self.attn_ln = nn.LayerNorm(d_model)

        self.backbone = Mamba(MambaConfig(
            d_model=d_model,
            n_layers=mamba_layers,
            d_state=mamba_d_state,
            dropout=dropout,
        ))

        self.pool = AttentivePool(d_model)

        self.act_embed = nn.Embedding(n_activity, d_model)
        self.act_to_feat = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

        self.head_base = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, 1))
        self.head_delta = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        self.head_ibi = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
            nn.Softplus(),
        )

        # Penultimate relational vector for KD (paper's R)
        # 教师的 rel_head 输出 R，是学生 rel_head 的蒸馏目标。
        # 训练学生时教师参数冻结，rel_t 只作为目标，不反向更新教师。
        self.rel_head = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(256, self.rel_dim),
        )

    def forward(self, ppg: torch.Tensor, acc: torch.Tensor, activity: torch.Tensor, return_rel: bool = True):
        # 教师和学生使用相同的 PPG/ACC 输入构造方式，保证蒸馏时两者可对齐。
        vpg = torch.diff(ppg, dim=-1, prepend=ppg[:, :1])
        apg = torch.diff(vpg, dim=-1, prepend=vpg[:, :1])
        ppg_in = torch.stack([ppg, vpg, apg], dim=1)  # (B,3,L)

        acc_mag = torch.sqrt(torch.clamp((acc ** 2).sum(dim=-1), min=1e-8))  # (B,L)
        acc4 = torch.cat([acc, acc_mag.unsqueeze(-1)], dim=-1)              # (B,L,4)

        x_ppg = self.ppg_enc(ppg_in).transpose(1, 2)        # (B,L,D)
        x_acc = self.acc_enc(acc4.transpose(1, 2)).transpose(1, 2)  # (B,L,D)

        # Cross-attention: query=PPG, key/value=ACC
        # 教师先用 ACC 信息增强 PPG 表征，再进入 Mamba 主干。
        # query=PPG 表示“当前 PPG 片段需要从运动信号中查找哪些信息”；
        # key/value=ACC 表示运动信号提供检索依据和补充内容。
        attn_out, _ = self.mhca(query=x_ppg, key=x_acc, value=x_acc, need_weights=False)
        x = self.attn_ln(x_ppg + attn_out)   # (B,L,D)

        x = self.backbone(x)                 # (B,L,D)
        feat = self.pool(x, acc_mag)         # (B,D)

        a = self.act_embed(torch.clamp(activity, 0, self.n_activity - 1))  # (B,D)
        a_feat = self.act_to_feat(a)

        hr_base = self.head_base(a_feat).squeeze(-1)
        hr_delta = self.head_delta(feat).squeeze(-1)
        hr = hr_base + hr_delta

        ibi = self.head_ibi(feat).squeeze(-1) + 1e-4

        rel = self.rel_head(feat)  # (B,rel_dim)
        if return_rel:
            return hr, ibi, rel
        return hr, ibi


# =========================
# Loss (your original)
# =========================
@dataclass
class LossConfig:
    # 监督损失的权重配置：
    # HR 是主任务，IBI 是辅助任务，consistency 约束 HR 和 IBI 的物理关系。
    # Huber/SmoothL1 相比 MSE 对异常值更稳健，相比 MAE 又更平滑，适合有噪声的生理信号回归。
    huber_delta: float = 1.0
    lambda_ibi: float = 0.2           # IBI 辅助任务权重，避免辅助任务压过 HR 主任务。
    mu_consistency: float = 0.5       # HR-IBI 一致性约束权重。
    lambda_mae_mix: float = 0.05      # 少量直接 MAE，强化最终 HR 数值精度。
    trans_down: float = 0.4           # 活动转场窗口降权比例，降低标签不稳定窗口的影响。


class PhysioLossPerSample(nn.Module):
    """
    逐样本生理损失，返回 (B,) 而不是直接求均值，便于后面叠加样本权重。

    这个损失由三部分组成：
    1. HR 回归损失：保证心率预测接近真实心率；
    2. IBI 辅助损失：让模型学习心搏间期这一相关生理量；
    3. HR-IBI 一致性损失：因为 HR = 60 / IBI，两者预测结果要互相吻合。

    答辩时可以说：这里不是只做普通黑盒回归，而是在损失函数中加入了生理约束。
    """
    def __init__(self, cfg: LossConfig):
        super().__init__()
        self.cfg = cfg

    def forward(self, hr_pred, ibi_pred, hr_true, ibi_true):
        # loss_hr：预测心率和真实心率的 Huber 损失。
        loss_hr = F.smooth_l1_loss(hr_pred, hr_true, beta=self.cfg.huber_delta, reduction="none")
        # loss_ibi：预测 IBI 和由真实 HR 换算出的 IBI 的 Huber 损失。
        loss_ibi = F.smooth_l1_loss(ibi_pred, ibi_true, beta=self.cfg.huber_delta, reduction="none")
        # loss_cons：模型预测的 HR 应该和 60 / 预测 IBI 基本一致。
        hr_from_ibi = 60.0 / torch.clamp(ibi_pred, min=1e-3)
        loss_cons = F.smooth_l1_loss(hr_pred, hr_from_ibi, beta=self.cfg.huber_delta, reduction="none")
        # 总损失仍然以 HR 为主，IBI 和一致性是辅助正则项。
        per = loss_hr + self.cfg.lambda_ibi * loss_ibi + self.cfg.mu_consistency * loss_cons
        return per


# =========================
# KD (paper Eq.10-13 style)
# =========================
@dataclass
class KDConfig:
    # 知识蒸馏配置：
    # beta 控制 hard label 和 soft label 的比例；
    # gamma 控制心率输出蒸馏和关系特征蒸馏的比例。
    enabled: bool = False
    beta: float = 0.5          # beta 越大，越相信真实标签；越小，越相信教师软标签。
    gamma: float = 0.33        # gamma 越大，越重视 HR 输出层蒸馏；越小，越重视关系向量蒸馏。
    rel_softmax: bool = True   # 对关系向量做 softmax 后再对齐，训练更稳定。
    rel_weight: float = 1.0    # 关系蒸馏额外缩放系数，做消融或调参时可用。


def kd_loss_pulse_style(
    hard_loss: torch.Tensor,      # scalar
    hr_s: torch.Tensor,           # (B,)
    hr_t: torch.Tensor,           # (B,) teacher detached
    rel_s: torch.Tensor,          # (B,rel_dim)
    rel_t: torch.Tensor,          # (B,rel_dim) teacher detached
    w: Optional[torch.Tensor],    # (B,) optional sample weights for LSoft
    cfg: KDConfig,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    PULSE 风格知识蒸馏损失：
    - hard_loss：学生对真实标签的监督损失；
    - LSoft：学生心率预测向教师心率预测靠近；
    - LRel：学生关系向量 rel_s 向教师关系向量 rel_t 靠近；
    - LKD：按 beta/gamma 将三部分组合。

    公式对应关系：
    LHard = hard_loss
    LSoft = mean(|hr_t - hr_s|)
    LRel  = MSE(softmax(rel_s), softmax(rel_t))
    LKD   = gamma * (beta * LHard + (1-beta) * LSoft) + (1-gamma) * LRel

    设计含义：
    - hard label 防止学生被教师错误预测带偏；
    - soft label 让学生学习教师更平滑的输出趋势；
    - relational vector 让学生学习教师中间层的跨模态关系表达。
    """
    # LSoft = mean |yhat_t - yhat_s|
    if w is None:
        l_soft = torch.mean(torch.abs(hr_t - hr_s))
    else:
        # 这里沿用运动/转场样本权重，使困难样本在软标签蒸馏中也更受关注。
        l_soft = torch.mean(w * torch.abs(hr_t - hr_s))

    # LRel = mean (softmax(R) - softmax(Rhat))^2
    if cfg.rel_softmax:
        # 对关系向量先做 softmax，相当于对“各关系维度的重要性分布”做对齐。
        ps = torch.softmax(rel_s, dim=-1)
        pt = torch.softmax(rel_t, dim=-1)
    else:
        ps, pt = rel_s, rel_t
    l_rel = F.mse_loss(ps, pt, reduction="mean") * float(cfg.rel_weight)

    beta = float(cfg.beta)
    gamma = float(cfg.gamma)

    # 先用 beta 在 hard/soft 之间加权，再用 gamma 在“输出蒸馏”和“关系蒸馏”之间加权。
    l_kd = gamma * (beta * hard_loss + (1.0 - beta) * l_soft) + (1.0 - gamma) * l_rel
    stats = {
        "hard": float(hard_loss.detach().item()),
        "soft": float(l_soft.detach().item()),
        "rel": float(l_rel.detach().item()),
        "kd": float(l_kd.detach().item()),
    }
    return l_kd, stats


# =========================
# Eval
# =========================
@torch.no_grad()
def eval_loader(model, loader, device):
    """
    验证/测试阶段统一入口：只输出心率预测和必要的元信息，不计算梯度。

    注意这里不返回 IBI 和 rel，因为评价指标只看 HR 预测误差。
    t_center 会被保留下来，用于 smooth5_mae 按时间顺序做平滑评价。
    """
    model.eval()
    preds, ys, tcs, acts, trans20s = [], [], [], [], []
    for batch in loader:
        ppg = batch["ppg"].to(device)
        acc = batch["acc"].to(device)
        act = batch["activity"].to(device)
        y = batch["y_hr"].to(device)

        hr_pred, _ = model(ppg, acc, act)  # student/teacher both support this signature

        preds.append(hr_pred.detach().cpu().numpy())
        ys.append(y.detach().cpu().numpy())
        tcs.append(batch["t_center"].numpy())
        acts.append(batch["activity"].numpy())
        trans20s.append(batch["trans20"].numpy())

    pred = np.concatenate(preds, axis=0).astype(np.float32)
    y = np.concatenate(ys, axis=0).astype(np.float32)
    tc = np.concatenate(tcs, axis=0).astype(np.float32)
    act = np.concatenate(acts, axis=0).astype(np.int32)
    tr20 = np.concatenate(trans20s, axis=0).astype(np.int32)
    return {"pred": pred, "y": y, "t_center": tc, "activity": act, "trans20": tr20}


# =========================
# Helpers: checkpoint IO
# =========================
def save_ckpt(path: Path, payload: Dict):
    """保存 checkpoint，payload 中通常包含模型参数、最好 epoch 和实验配置。"""
    ensure_dir(path.parent)
    torch.save(payload, path)


def load_ckpt_strict(model: nn.Module, ckpt_path: Path, device: torch.device):
    """严格加载 checkpoint，结构不匹配会直接报错，避免误加载错误模型。"""
    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt.get("model_state", ckpt)
    model.load_state_dict(state, strict=True)
    return ckpt


# =========================
# Train: teacher (supervised only)
# =========================
def train_teacher_fold(
    test_sid: str,
    train_sids: List[str],
    val_sid: str,
    npz_map: Dict[str, Path],
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    patience: int,
    motion_k: float,
    per_window_robust_norm: bool,
    num_workers: int,
    log_every: int,
    use_amp: bool,
    mamba_layers: int,
    d_model: int,
    dropout: float,
    verbose: bool,
    teacher_heads: int,
    rel_dim: int,
) -> Path:
    """
    训练单个 LOSO fold 的教师模型。

    教师只用真实标签做监督训练，不使用 KD；
    每个 test_sid 都会训练/保存一个对应的 best_teacher.pt，
    后续学生训练时再加载该 fold 的教师进行蒸馏。

    为什么每个 LOSO fold 单独训练教师：
    因为当前 test_sid 必须完全不可见。如果所有 fold 共用一个教师，
    可能会出现教师训练时看过测试被试的风险。每个 fold 单独训练，
    可以保证教师和学生遵守相同的数据划分。
    """
    aug_cfg = {
        "p_amp": 0.80,
        "p_base": 0.50,
        "p_noise": 0.60,
        "p_mask": 0.50,
        "p_shift": 0.30,
        "p_acc_scale": 0.70,
        "p_acc_drop": 0.30,
        "amp_range": (0.85, 1.15),
        "base_amp": (0.02, 0.08),
        "base_freq": (0.2, 0.6),
        "noise_sigma": (0.01, 0.03),
        "mask_frac": (0.05, 0.12),
        "shift_rg": 3,
        "acc_scale": (0.9, 1.1),
    }

    ds_train = WindowsNPZDataset(
        # train_sids：除 test_sid 和 val_sid 之外的被试，用增强训练。
        [npz_map[s] for s in train_sids],
        use_acc=True,
        per_window_robust_norm=per_window_robust_norm,
        training_aug=True,
        aug_cfg=aug_cfg,
    )
    ds_val = WindowsNPZDataset(
        # val_sid：从训练被试中留出一个被试，用于 early stopping。
        [npz_map[val_sid]],
        use_acc=True,
        per_window_robust_norm=per_window_robust_norm,
        training_aug=False,
    )
    ds_test = WindowsNPZDataset(
        # test_sid：当前 LOSO 被留下来的测试被试，不参与训练。
        [npz_map[test_sid]],
        use_acc=True,
        per_window_robust_norm=per_window_robust_norm,
        training_aug=False,
    )

    dl_train = DataLoader(
        # drop_last=True 是为了保证每个 batch 尺寸稳定，尤其是 BatchNorm/AMP 训练更稳定。
        ds_train, batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=True, drop_last=True, persistent_workers=(num_workers > 0)
    )
    dl_val = DataLoader(
        ds_val, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=True, persistent_workers=(num_workers > 0)
    )
    dl_test = DataLoader(
        ds_test, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=True, persistent_workers=(num_workers > 0)
    )

    model = TeacherMHCA(
        # 教师模型比学生多 MHCA，用更强的跨模态关系建模能力提供蒸馏信号。
        d_model=d_model,
        n_activity=9,
        dropout=dropout,
        mamba_layers=mamba_layers,
        mamba_d_state=16,
        rel_dim=rel_dim,
        attn_heads=teacher_heads,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    # 余弦退火学习率：训练前期学习率较高便于收敛，后期逐渐降低便于精细调整。
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(10, epochs))

    loss_cfg = LossConfig()
    loss_fn = PhysioLossPerSample(loss_cfg).to(device)

    scaler = GradScaler(enabled=(use_amp and device.type == "cuda" and GradScaler is not None))
    # GradScaler 配合 autocast 做混合精度训练，可在 CUDA 上节省显存并加速。

    out_dir = SAVE_ROOT / SAVE_SPLIT / test_sid
    ensure_dir(out_dir)

    best_val = float("inf")
    best_epoch = -1
    bad = 0

    t0 = time.time()
    _b = next(iter(dl_train))
    log_print(
        f"[{test_sid}] (Teacher) ✅ first batch loaded in {time.time() - t0:.2f}s | "
        f"ppg={tuple(_b['ppg'].shape)} acc={tuple(_b['acc'].shape)} | params={count_params_k(model):.2f}K",
        verbose=verbose
    )

    for ep in range(1, epochs + 1):
        # 一个 epoch：遍历训练窗口 -> 反向传播 -> 验证/测试 -> 保存最好教师。
        model.train()
        losses: List[float] = []
        t_last = time.time()

        for step, batch in enumerate(dl_train, 1):
            ppg = batch["ppg"].to(device, non_blocking=True)
            acc = batch["acc"].to(device, non_blocking=True)
            act = batch["activity"].to(device, non_blocking=True)
            y_hr = batch["y_hr"].to(device, non_blocking=True)
            y_ibi = batch["y_ibi"].to(device, non_blocking=True)
            motion = batch["motion_rms"].to(device, non_blocking=True).view(-1)
            trans = batch["trans20"].to(device, non_blocking=True).float().view(-1)

            opt.zero_grad(set_to_none=True)
            # set_to_none=True 比把梯度清零更省显存，也更符合 PyTorch 推荐写法。

            if autocast is not None:
                with autocast(enabled=(use_amp and device.type == "cuda")):
                    hr_pred, ibi_pred, _ = model(ppg, acc, act, return_rel=True)
                    per = loss_fn(hr_pred, ibi_pred, y_hr, y_ibi)  # (B,)

                    # 根据 batch 内 ACC 运动强度生成权重：
                    # 运动越强，样本越难，w_motion 越大；转场窗口 trans20 则适当降权。
                    med = torch.quantile(motion, 0.50)
                    p90 = torch.quantile(motion, 0.90)
                    # 用当前 batch 的中位数和 90 分位数归一化运动强度：
                    # 低运动样本 m 接近 0，高运动样本 m 接近 1。
                    m = (motion - med) / (p90 - med + 1e-6)
                    m = torch.clamp(m, 0.0, 1.0)
                    w_motion = 1.0 + motion_k * m
                    w_trans = 1.0 - loss_cfg.trans_down * trans
                    w = w_motion * w_trans
                    # 总权重 = 运动权重 * 转场权重。
                    # 高运动样本更难，适当加权；转场附近 HR 标签可能不稳定，适当降权。

                    loss_main = (w * per).mean()
                    loss_mae = torch.mean(torch.abs(hr_pred - y_hr))
                    # 在生理损失之外混入少量普通 MAE，让 HR 主目标更稳定。
                    loss = loss_main + loss_cfg.lambda_mae_mix * loss_mae
            else:
                hr_pred, ibi_pred, _ = model(ppg, acc, act, return_rel=True)
                per = loss_fn(hr_pred, ibi_pred, y_hr, y_ibi)

                med = torch.quantile(motion, 0.50)
                p90 = torch.quantile(motion, 0.90)
                m = (motion - med) / (p90 - med + 1e-6)
                m = torch.clamp(m, 0.0, 1.0)
                w_motion = 1.0 + motion_k * m
                w_trans = 1.0 - loss_cfg.trans_down * trans
                w = w_motion * w_trans

                loss_main = (w * per).mean()
                loss_mae = torch.mean(torch.abs(hr_pred - y_hr))
                loss = loss_main + loss_cfg.lambda_mae_mix * loss_mae

            if scaler is not None and scaler.is_enabled():
                # 混合精度分支：先缩放 loss 再反传，避免半精度下梯度下溢。
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                # 梯度裁剪防止训练不稳定，特别是时序模型在个别 batch 上可能梯度较大。
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(opt)
                scaler.update()
            else:
                # 普通 FP32 训练分支。
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                opt.step()

            losses.append(float(loss.item()))

            if verbose and log_every > 0 and (step % log_every == 0):
                dt = time.time() - t_last
                t_last = time.time()
                log_print(
                    f"[{test_sid}] (Teacher) ep={ep:02d} step={step}/{len(dl_train)} loss={loss.item():.4f} dt={dt:.1f}s",
                    verbose=True
                )

        sched.step()
        # 每个 epoch 后更新一次学习率。

        # Eval
        # 每轮都在 val 和 test 上评估；early stopping 只看 val_smooth5，test 只用于记录。
        val_pack = eval_loader(model, dl_val, device)
        test_pack = eval_loader(model, dl_test, device)

        val_mae = mae_np(val_pack["pred"], val_pack["y"])
        val_s5 = smooth5_mae(val_pack["pred"], val_pack["y"], val_pack["t_center"])
        test_mae = mae_np(test_pack["pred"], test_pack["y"])
        test_s5 = smooth5_mae(test_pack["pred"], test_pack["y"], test_pack["t_center"])

        print(
            f"[{test_sid}] (Teacher) ep={ep:02d}/{epochs} lr={opt.param_groups[0]['lr']:.2e} "
            f"train={np.mean(losses):.4f} | val_mae={val_mae:.4f} val_s5={val_s5:.4f} | "
            f"test_mae={test_mae:.4f} test_s5={test_s5:.4f}",
            flush=True
        )

        crit = val_s5
        if crit < best_val - 1e-4:
            # val_smooth5 有提升时保存当前教师模型。
            # 使用 1e-4 作为最小提升阈值，避免由于浮点微小波动频繁覆盖 best checkpoint。
            best_val = crit
            best_epoch = ep
            bad = 0
            save_ckpt(
                out_dir / "best_teacher.pt",
                {
                    "model_state": model.state_dict(),
                    "test_sid": test_sid,
                    "train_sids": train_sids,
                    "val_sid": val_sid,
                    "best_epoch": best_epoch,
                    "best_val_smooth5": best_val,
                    "cfg": {
                        "teacher_heads": teacher_heads,
                        "mamba_layers": mamba_layers,
                        "d_model": d_model,
                        "dropout": dropout,
                        "rel_dim": rel_dim,
                    },
                },
            )
        else:
            bad += 1
            if bad >= patience:
                # 连续 patience 个 epoch 验证指标没有提升，就提前停止训练，减少过拟合和无效计算。
                print(
                    f"[{test_sid}] (Teacher) Early stop at ep={ep}, best_ep={best_epoch}, best_val_s5={best_val:.4f}",
                    flush=True
                )
                break

    if best_epoch <= 0:
        raise RuntimeError(f"[{test_sid}] teacher best_epoch not set; training may have failed.")

    return (SAVE_ROOT / SAVE_SPLIT / test_sid / "best_teacher.pt")


# =========================
# Train: student with optional KD
# =========================
def train_one_loso(
    test_sid: str,
    train_sids: List[str],
    val_sid: str,
    npz_map: Dict[str, Path],
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    patience: int,
    motion_k: float,
    per_window_robust_norm: bool,
    num_workers: int,
    log_every: int,
    use_amp: bool,
    mamba_layers: int,
    d_model: int,
    dropout: float,
    verbose: bool,
    # KD
    kd_cfg: KDConfig,
    kd_stage: str,
    teacher_epochs: int,
    teacher_heads: int,
    rel_dim: int,
):
    """
    训练单个 LOSO fold 的学生模型。

    如果开启 --kd：
    - kd_stage=teacher_only：只训练并保存教师；
    - kd_stage=student_only：加载已有教师，只训练学生；
    - kd_stage=both：先训练教师，再训练学生。

    如果不开启 --kd，则退化为普通学生监督训练。

    这一段是整个实验最核心的训练逻辑：
    - 无 KD：loss = hard_loss，只学习真实标签；
    - 有 KD：loss = LKD，同时学习真实标签、教师 HR 输出、教师关系向量。
    最终保存的是学生模型 best_model.pt，因为学生是最终对比和部署的模型。
    """
    aug_cfg = {
        "p_amp": 0.80,
        "p_base": 0.50,
        "p_noise": 0.60,
        "p_mask": 0.50,
        "p_shift": 0.30,
        "p_acc_scale": 0.70,
        "p_acc_drop": 0.30,
        "amp_range": (0.85, 1.15),
        "base_amp": (0.02, 0.08),
        "base_freq": (0.2, 0.6),
        "noise_sigma": (0.01, 0.03),
        "mask_frac": (0.05, 0.12),
        "shift_rg": 3,
        "acc_scale": (0.9, 1.1),
    }

    ds_train = WindowsNPZDataset(
        [npz_map[s] for s in train_sids],
        use_acc=True,
        per_window_robust_norm=per_window_robust_norm,
        training_aug=True,
        aug_cfg=aug_cfg,
    )
    ds_val = WindowsNPZDataset(
        [npz_map[val_sid]],
        use_acc=True,
        per_window_robust_norm=per_window_robust_norm,
        training_aug=False,
    )
    ds_test = WindowsNPZDataset(
        [npz_map[test_sid]],
        use_acc=True,
        per_window_robust_norm=per_window_robust_norm,
        training_aug=False,
    )

    dl_train = DataLoader(
        # 学生训练集同样启用 shuffle 和数据增强，使模型看到更多信号扰动形式。
        ds_train, batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=True, drop_last=True, persistent_workers=(num_workers > 0)
    )
    dl_val = DataLoader(
        ds_val, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=True, persistent_workers=(num_workers > 0)
    )
    dl_test = DataLoader(
        ds_test, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=True, persistent_workers=(num_workers > 0)
    )

    out_dir = SAVE_ROOT / SAVE_SPLIT / test_sid
    ensure_dir(out_dir)

    # ---------- KD: prepare teacher ----------
    # 开启 KD 时，先确保当前 test_sid 对应的教师模型存在并加载到 eval 模式。
    teacher = None
    teacher_ckpt = out_dir / "best_teacher.pt"
    if kd_cfg.enabled:
        # kd_stage 的三种模式方便分阶段实验：
        # teacher_only：只训练教师，适合先把所有 fold 教师预训练好；
        # student_only：复用已有教师，只跑学生，适合调学生/KD 参数；
        # both：一个脚本里先教师后学生，适合完整复现实验。
        if kd_stage not in ("teacher_only", "student_only", "both"):
            raise ValueError(f"kd_stage must be one of teacher_only/student_only/both, got {kd_stage}")

        if kd_stage in ("teacher_only", "both"):
            # both/teacher_only 会先跑教师训练，得到 best_teacher.pt。
            _ = train_teacher_fold(
                test_sid=test_sid,
                train_sids=train_sids,
                val_sid=val_sid,
                npz_map=npz_map,
                device=device,
                epochs=teacher_epochs,
                batch_size=batch_size,
                lr=lr,
                weight_decay=weight_decay,
                patience=patience,
                motion_k=motion_k,
                per_window_robust_norm=per_window_robust_norm,
                num_workers=num_workers,
                log_every=log_every,
                use_amp=use_amp,
                mamba_layers=mamba_layers,
                d_model=d_model,
                dropout=dropout,
                verbose=verbose,
                teacher_heads=teacher_heads,
                rel_dim=rel_dim,
            )

        if kd_stage == "teacher_only":
            # stop here
            # 只训练教师时不产生学生指标，因此测试指标填 nan，并用 note 标记。
            return {
                "test_sid": test_sid,
                "val_sid": val_sid,
                "best_epoch": -1,
                "best_test_mae": float("nan"),
                "best_test_smooth5_mae": float("nan"),
                "note": "teacher_only",
            }

        if not teacher_ckpt.exists():
            raise RuntimeError(f"[{test_sid}] KD enabled but teacher ckpt not found: {teacher_ckpt}")

        teacher = TeacherMHCA(
            # 学生训练时教师只前向推理，不更新参数。
            d_model=d_model,
            n_activity=9,
            dropout=dropout,
            mamba_layers=mamba_layers,
            mamba_d_state=16,
            rel_dim=rel_dim,
            attn_heads=teacher_heads,
        ).to(device)
        _tmeta = load_ckpt_strict(teacher, teacher_ckpt, device)
        teacher.eval()
        # 冻结教师模型：
        # 训练学生时教师只提供目标，不参与梯度更新，保证“知识来源”固定。
        for p in teacher.parameters():
            p.requires_grad_(False)

        log_print(
            f"[{test_sid}] KD teacher loaded: {teacher_ckpt.name} | params={count_params_k(teacher):.2f}K",
            verbose=True
        )

    # ---------- student ----------
    # 学生是最终要部署/比较的轻量模型。
    t0 = time.time()
    _b = next(iter(dl_train))
    log_print(
        f"[{test_sid}] ✅ first batch loaded in {time.time() - t0:.2f}s | "
        f"ppg={tuple(_b['ppg'].shape)} acc={tuple(_b['acc'].shape)}",
        verbose=verbose
    )

    model = LiteDualBaselineDelta(
        d_model=d_model,
        n_activity=9,
        dropout=dropout,
        mamba_layers=mamba_layers,
        mamba_d_state=16,
        rel_dim=rel_dim,
    ).to(device)

    log_print(f"[{test_sid}] Student params={count_params_k(model):.2f}K", verbose=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(10, epochs))

    loss_cfg = LossConfig()
    loss_fn = PhysioLossPerSample(loss_cfg).to(device)

    scaler = GradScaler(enabled=(use_amp and device.type == "cuda" and GradScaler is not None))

    best_val = float("inf")
    best_epoch = -1
    bad = 0
    # best_val/best_epoch/bad 三个变量共同实现 early stopping：
    # best_val 记录目前最好的验证 smooth5 MAE；
    # best_epoch 记录最好模型所在 epoch；
    # bad 记录连续多少轮没有提升。

    for ep in range(1, epochs + 1):
        # 学生训练主循环：监督损失 hard_loss 始终存在；开启 KD 时再叠加教师软监督和关系蒸馏。
        model.train()
        losses: List[float] = []
        kd_stats_last = None
        t_last = time.time()

        for step, batch in enumerate(dl_train, 1):
            ppg = batch["ppg"].to(device, non_blocking=True)
            acc = batch["acc"].to(device, non_blocking=True)
            act = batch["activity"].to(device, non_blocking=True)
            y_hr = batch["y_hr"].to(device, non_blocking=True)
            y_ibi = batch["y_ibi"].to(device, non_blocking=True)
            motion = batch["motion_rms"].to(device, non_blocking=True).view(-1)
            trans = batch["trans20"].to(device, non_blocking=True).float().view(-1)

            opt.zero_grad(set_to_none=True)

            # weights
            # 样本权重与教师训练保持一致：运动强样本加权，转场样本降权。
            med = torch.quantile(motion, 0.50)
            p90 = torch.quantile(motion, 0.90)
            m = (motion - med) / (p90 - med + 1e-6)
            m = torch.clamp(m, 0.0, 1.0)
            w_motion = 1.0 + motion_k * m
            w_trans = 1.0 - loss_cfg.trans_down * trans
            w = (w_motion * w_trans).detach()
            # detach 表示权重只作为样本系数，不需要参与梯度计算。

            if autocast is not None:
                with autocast(enabled=(use_amp and device.type == "cuda")):
                    # student forward
                    # return_rel=True 表示额外返回 rel_s，用于和教师 rel_t 做关系蒸馏。
                    hr_s, ibi_s, rel_s = model(ppg, acc, act, return_rel=True)
                    per = loss_fn(hr_s, ibi_s, y_hr, y_ibi)  # (B,)

                    hard_main = (w * per).mean()
                    hard_mae = torch.mean(torch.abs(hr_s - y_hr))
                    hard_loss = hard_main + loss_cfg.lambda_mae_mix * hard_mae
                    # hard_loss 是学生对真实标签的监督学习部分。
                    # 即使开启 KD，也保留 hard_loss，防止学生完全依赖教师。

                    if kd_cfg.enabled and teacher is not None:
                        with torch.no_grad():
                            # 教师输出不参与反向传播，只作为软标签和关系特征来源。
                            hr_t, _, rel_t = teacher(ppg, acc, act, return_rel=True)
                        kd_loss, kd_stats_last = kd_loss_pulse_style(
                            hard_loss=hard_loss,
                            hr_s=hr_s,
                            hr_t=hr_t.detach(),
                            rel_s=rel_s,
                            rel_t=rel_t.detach(),
                            w=w,
                            cfg=kd_cfg,
                        )
                        # 开启 KD 时，最终优化的是组合后的蒸馏损失。
                        loss = kd_loss
                    else:
                        # 未开启 KD 时，学生只用真实标签监督训练。
                        loss = hard_loss
            else:
                hr_s, ibi_s, rel_s = model(ppg, acc, act, return_rel=True)
                per = loss_fn(hr_s, ibi_s, y_hr, y_ibi)

                hard_main = (w * per).mean()
                hard_mae = torch.mean(torch.abs(hr_s - y_hr))
                hard_loss = hard_main + loss_cfg.lambda_mae_mix * hard_mae
                # 这里是没有 autocast 时的同样逻辑，保持 CPU 或非 AMP 环境也能训练。

                if kd_cfg.enabled and teacher is not None:
                    with torch.no_grad():
                        # no_grad 节省显存和计算，因为教师只是推理。
                        hr_t, _, rel_t = teacher(ppg, acc, act, return_rel=True)
                    kd_loss, kd_stats_last = kd_loss_pulse_style(
                        hard_loss=hard_loss,
                        hr_s=hr_s,
                        hr_t=hr_t.detach(),
                        rel_s=rel_s,
                        rel_t=rel_t.detach(),
                        w=w,
                        cfg=kd_cfg,
                    )
                    loss = kd_loss
                else:
                    loss = hard_loss

            if scaler is not None and scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                opt.step()

            losses.append(float(loss.item()))

            if verbose and log_every > 0 and (step % log_every == 0):
                dt = time.time() - t_last
                t_last = time.time()
                if kd_cfg.enabled and kd_stats_last is not None:
                    log_print(
                        f"[{test_sid}] ep={ep:02d} step={step}/{len(dl_train)} "
                        f"loss={loss.item():.4f} (hard={kd_stats_last['hard']:.4f} soft={kd_stats_last['soft']:.4f} rel={kd_stats_last['rel']:.4f}) "
                        f"dt={dt:.1f}s",
                        verbose=True
                    )
                else:
                    log_print(
                        f"[{test_sid}] ep={ep:02d} step={step}/{len(dl_train)} loss={loss.item():.4f} dt={dt:.1f}s",
                        verbose=True
                    )

        sched.step()

        # Eval
        # 每轮保存测试集预测 npz，最后可根据 best_epoch 找到最优预测文件。
        val_pack = eval_loader(model, dl_val, device)
        test_pack = eval_loader(model, dl_test, device)

        val_mae = mae_np(val_pack["pred"], val_pack["y"])
        val_s5 = smooth5_mae(val_pack["pred"], val_pack["y"], val_pack["t_center"])
        test_mae = mae_np(test_pack["pred"], test_pack["y"])
        test_s5 = smooth5_mae(test_pack["pred"], test_pack["y"], test_pack["t_center"])

        ep_file = save_epoch_npz(
            # 保存每一轮测试被试的预测结果，而不是只保存最好一轮：
            # 这样后面可以画 epoch 曲线，也能复查 early stopping 选择是否合理。
            test_sid=test_sid,
            epoch=ep,
            pred=test_pack["pred"],
            y=test_pack["y"],
            t_center=test_pack["t_center"],
            activity=test_pack["activity"],
            trans20=test_pack["trans20"],
            extra={
                "epoch": ep,
                "train_sids": train_sids,
                "val_sid": val_sid,
                "train_loss": float(np.mean(losses)) if losses else None,
                "val_mae": val_mae,
                "val_smooth5_mae": val_s5,
                "test_mae": test_mae,
                "test_smooth5_mae": test_s5,
                "motion_k": motion_k,
                "per_window_robust_norm": per_window_robust_norm,
                "num_workers": num_workers,
                "log_every": log_every,
                "use_amp": use_amp,
                "mamba_layers": mamba_layers,
                "d_model": d_model,
                "dropout": dropout,
                "aug_cfg": aug_cfg,
                "loss_cfg": loss_cfg.__dict__,
                "kd_cfg": kd_cfg.__dict__,
                # meta_json 中记录本轮所有关键配置，便于论文实验结果可追溯。
                "kd_stage": kd_stage if kd_cfg.enabled else "none",
                "teacher_heads": teacher_heads,
                "rel_dim": rel_dim,
            },
        )

        # ONE LINE PER EPOCH
        if kd_cfg.enabled and kd_stats_last is not None:
            # 日志里 h/s/r 分别表示 hard、soft、rel 三个损失，方便观察 KD 是否正常工作。
            kd_tag = f" | KD(h={kd_stats_last['hard']:.3f},s={kd_stats_last['soft']:.3f},r={kd_stats_last['rel']:.3f})"
        else:
            kd_tag = ""

        print(
            f"[{test_sid}] ep={ep:02d}/{epochs} lr={opt.param_groups[0]['lr']:.2e} "
            f"train={np.mean(losses):.4f}{kd_tag} | "
            f"val_mae={val_mae:.4f} val_s5={val_s5:.4f} | "
            f"test_mae={test_mae:.4f} test_s5={test_s5:.4f} | "
            f"saved={Path(ep_file).name}",
            flush=True
        )

        # Early stop by val_smooth5
        # 选择模型时只使用验证被试的 smooth5 MAE，避免直接用测试集挑模型。
        crit = val_s5
        if crit < best_val - 1e-4:
            best_val = crit
            best_epoch = ep
            bad = 0
            save_ckpt(
                # 这里保存的是学生最好模型，用于最终测试结果统计或后续部署。
                out_dir / "best_model.pt",
                {
                    "model_state": model.state_dict(),
                    "test_sid": test_sid,
                    "train_sids": train_sids,
                    "val_sid": val_sid,
                    "best_epoch": best_epoch,
                    "best_val_smooth5": best_val,
                    "cfg": {
                        "mamba_layers": mamba_layers,
                        "d_model": d_model,
                        "dropout": dropout,
                        "rel_dim": rel_dim,
                    },
                    "kd_cfg": kd_cfg.__dict__,
                },
            )
        else:
            bad += 1
            if bad >= patience:
                print(
                    f"[{test_sid}] Early stop at ep={ep}, best_ep={best_epoch}, best_val_s5={best_val:.4f}",
                    flush=True
                )
                break

    if best_epoch <= 0:
        raise RuntimeError(f"[{test_sid}] best_epoch not set; training may have failed.")

    best_npz = out_dir / f"epoch_{best_epoch:03d}.npz"
    # 根据 best_epoch 读取对应测试预测文件，重新计算该 fold 的最终测试指标。
    dd = np.load(best_npz, allow_pickle=True)
    pred = dd["pred_hr"].astype(np.float32)
    y = dd["y_hr"].astype(np.float32)
    tc = dd["t_center"].astype(np.float32)

    best_test_mae = mae_np(pred, y)
    best_test_s5 = smooth5_mae(pred, y, tc)

    return {
        "test_sid": test_sid,
        "val_sid": val_sid,
        "best_epoch": int(best_epoch),
        "best_test_mae": float(best_test_mae),
        "best_test_smooth5_mae": float(best_test_s5),
    }


# =========================
# Main
# =========================
def main():
    """
    程序入口：
    1. 读取命令行参数；
    2. 找到所有 windows_S*.npz；
    3. 按 LOSO 方式逐个被试作为测试集；
    4. 对每个 fold 训练教师/学生；
    5. 保存每个 fold 的最好结果和整体 summary。
    """
    parser = argparse.ArgumentParser()
    # 训练超参数
    # epochs 是学生训练轮数；teacher_epochs 是教师训练轮数，二者可以分开设置。
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--motion_k", type=float, default=3.0)
    # motion_k 越大，高运动样本的 loss 权重越高；如果过大可能导致模型过分关注运动强样本。
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--subjects", type=str, default="", help="comma list, e.g. S1,S5")
    parser.add_argument("--per_window_robust_norm", action="store_true", default=True)
    # per_window_robust_norm 默认开启，目的是缓解跨被试幅值差异。

    # speed / logging knobs
    # num_workers 控制 DataLoader 多进程读取；amp 控制 CUDA 混合精度训练。
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--log_every", type=int, default=0, help="step log interval (only if --verbose)")
    parser.add_argument("--verbose", action="store_true", default=False, help="print extra logs")
    parser.add_argument("--amp", action="store_true", default=True)

    # model knobs
    # 学生和教师共用的主干模型大小配置。
    # d_model/mamba_layers 越大，模型表达能力越强，但参数量和训练时间也增加。
    parser.add_argument("--mamba_layers", type=int, default=2)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)

    # KD knobs
    # 知识蒸馏相关参数：
    # kd_beta 控制 hard/soft 心率损失比例；
    # kd_gamma 控制心率输出蒸馏和 rel 关系蒸馏比例。
    parser.add_argument("--kd", action="store_true", default=False, help="enable offline teacher-student KD")
    parser.add_argument("--kd_stage", type=str, default="both", choices=["teacher_only", "student_only", "both"])
    parser.add_argument("--kd_beta", type=float, default=0.5)
    parser.add_argument("--kd_gamma", type=float, default=0.33)
    parser.add_argument("--kd_rel_softmax", action="store_true", default=True)
    parser.add_argument("--kd_rel_weight", type=float, default=1.0)

    parser.add_argument("--teacher_epochs", type=int, default=45)
    # teacher_heads 是教师跨模态多头注意力头数；rel_dim 是关系向量维度。
    parser.add_argument("--teacher_heads", type=int, default=4)
    parser.add_argument("--rel_dim", type=int, default=32)

    args, _ = parser.parse_known_args()
    # parse_known_args 允许 notebook 或平台额外传入未知参数时不报错。

    seed_everything(args.seed)

    # cudnn.benchmark 和 matmul_precision 用于在固定输入形状下提高 GPU 训练速度。
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 自动选择 GPU/CPU。若有 CUDA，则使用 GPU 训练。
    print("Device:", device, flush=True)

    npz_files = sorted(WINDOWS_DIR.glob("windows_S*.npz"))
    if not npz_files:
        raise RuntimeError(f"No windows_S*.npz found under {WINDOWS_DIR}")

    # npz_map: {"S1": Path("windows_S1.npz"), ...}
    npz_map = {p.stem.replace("windows_", ""): p for p in npz_files}
    all_subjects = sorted(npz_map.keys(), key=lambda x: (len(x), x))

    if args.subjects.strip():
        # 如果命令行指定 --subjects S1,S5，就只跑这些被试的 LOSO fold。
        # 这在调试时很有用，不必每次都跑完整 15 个被试。
        wanted = [s.strip() for s in args.subjects.split(",") if s.strip()]
        subjects = [s for s in all_subjects if s in set(wanted)]
    else:
        subjects = all_subjects

    print("Subjects:", subjects, flush=True)

    kd_cfg = KDConfig(
        # 把命令行中的 KD 参数整理成 dataclass，后面训练函数统一读取。
        enabled=bool(args.kd),
        beta=float(args.kd_beta),
        gamma=float(args.kd_gamma),
        rel_softmax=bool(args.kd_rel_softmax),
        rel_weight=float(args.kd_rel_weight),
    )

    summary = []
    for test_sid in subjects:
        # LOSO: Leave-One-Subject-Out。
        # 当前 test_sid 完全不参与训练；剩余被试中最后一个作为 val_sid；
        # 再剩下的 train_sids2 用来训练。
        train_sids = [s for s in all_subjects if s != test_sid]
        val_sid = train_sids[-1]
        train_sids2 = [s for s in train_sids if s != val_sid]

        print("\n" + "=" * 70, flush=True)
        print(f"LOSO: test={test_sid} | val={val_sid} | train={train_sids2}", flush=True)
        # 这里打印当前 fold 的 train/val/test 被试划分，便于检查是否发生数据泄漏。

        res = train_one_loso(
            test_sid=test_sid,
            train_sids=train_sids2,
            val_sid=val_sid,
            npz_map=npz_map,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            patience=args.patience,
            motion_k=args.motion_k,
            per_window_robust_norm=args.per_window_robust_norm,
            num_workers=args.num_workers,
            log_every=args.log_every,
            use_amp=(args.amp and device.type == "cuda"),
            mamba_layers=args.mamba_layers,
            d_model=args.d_model,
            dropout=args.dropout,
            verbose=args.verbose,
            kd_cfg=kd_cfg,
            kd_stage=args.kd_stage if args.kd else "none",
            teacher_epochs=args.teacher_epochs,
            teacher_heads=args.teacher_heads,
            rel_dim=args.rel_dim,
        )
        summary.append(res)

    out_path = SAVE_ROOT / f"{SAVE_SPLIT}_summary.json"
    ensure_dir(SAVE_ROOT)
    # 保存每个被试 fold 的最好 epoch 和测试指标，方便论文表格统计。
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    maes = [x.get("best_test_mae", float("nan")) for x in summary if isinstance(x.get("best_test_mae", None), (int, float))]
    s5s = [x.get("best_test_smooth5_mae", float("nan")) for x in summary if isinstance(x.get("best_test_smooth5_mae", None), (int, float))]
    # teacher_only 模式下指标是 nan，np.nanmean 会自动忽略 nan。

    # 打印整体 LOSO 平均结果。
    print("\n" + "=" * 70, flush=True)
    print("LOSO DONE.", flush=True)
    if maes:
        print("Mean best_test_MAE:", float(np.nanmean(maes)), flush=True)
        print("Median best_test_MAE:", float(np.nanmedian(maes)), flush=True)
    if s5s:
        print("Mean best_test_MAE(smooth5):", float(np.nanmean(s5s)), flush=True)
    print("Saved:", str(out_path), flush=True)


if __name__ == "__main__":
    main()
