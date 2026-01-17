# -*- coding: utf-8 -*-
"""
EIS 等效电路拟合器
功能：使用 impedance 库对 EIS 数据进行等效电路拟合
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass, field
import logging
from .eis_optimizer import smart_optimize, OptimizationResult, create_randles_circuit_model

# 尝试导入神经网络拟合器（如果 PyTorch 可用）
try:
    from .neural_fitter import NeuralEISFitter, load_trained_model, TORCH_AVAILABLE
except ImportError:
    # PyTorch 未安装，神经网络功能不可用
    NeuralEISFitter = None
    load_trained_model = None
    TORCH_AVAILABLE = False
    logger.warning("PyTorch 未安装，神经网络拟合功能不可用。将使用其他拟合方法。")

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class FittingResult:
    """拟合结果数据类"""
    file_name: str = ""
    segment_idx: int = 0
    current_value: float = 0.0
    segment_info: Dict = field(default_factory=dict)
    parameters: Dict[str, Tuple[float, float]] = field(default_factory=dict)  # 参数名: (值, 误差)
    fitted_data: Dict[str, np.ndarray] = field(default_factory=dict)
    original_data: Dict[str, np.ndarray] = field(default_factory=dict)
    quality_metrics: Dict[str, float] = field(default_factory=dict)
    fitting_status: str = "pending"  # pending, success, failed, warning
    error_message: str = ""


class EISCircuitFitter:
    """EIS 等效电路拟合器"""

    # Randles 电路模型: Rs + (Rct || CPE) + W
    # 使用 impedance 库的自定义电路语法
    # R0: 溶液电阻
    # p(R1,CPE1): 并联的电荷传递电阻和常相位元件
    # W1: Warburg 扩散元件
    CIRCUIT_MODEL = 'R0-p(R1,CPE1)-W1'

    # 参数初始猜测值: [Rs, Rct, CPE_Q, CPE_n, W_sigma]
    # 注意：W1 (Warburg) 只需要 1 个参数 (sigma)，总共 5 个参数
    INITIAL_GUESS = [0.01, 0.1, 0.001, 0.8, 0.01]

    # 参数名称映射
    PARAM_NAMES = ['Rs', 'Rct', 'CPE_Q', 'CPE_n', 'W_sigma']

    def __init__(self,
                 max_points: int = 10000,          # 增加到10000，保留更多数据点
                 drop_first: int = 0,              # 1 → 0（保留高频数据）
                 drop_last: int = 0,               # 1 → 0（保留低频数据）
                 frequency_bin_size: float = 0.02, # 新增：默认0.02（更细的分箱）
                 use_downsampling: bool = True,    # 新增：可配置是否降采样
                 min_frequency: float = 0.0,       # 新增：可配置最小频率
                 max_frequency: float = float('inf'), # 新增：可配置最大频率
                 use_smart_optimizer: bool = True):
        """
        初始化拟合器

        Args:
            max_points: 最大数据点数（用于降采样），默认5000
            drop_first: 去除前几个点（高频感性点），默认0（保留）
            drop_last: 去除后几个点（低频噪声点），默认0（保留）
            frequency_bin_size: 频率分箱大小（对数坐标），默认0.02
            use_downsampling: 是否启用降采样，默认True
            min_frequency: 最小频率筛选（Hz），默认0.0（不筛选）
            max_frequency: 最大频率筛选（Hz），默认inf（不筛选）
            use_smart_optimizer: 是否使用智能优化器（默认 True）
        """
        self.max_points = max_points
        self.drop_first = drop_first
        self.drop_last = drop_last
        self.frequency_bin_size = frequency_bin_size
        self.use_downsampling = use_downsampling
        self.min_frequency = min_frequency
        self.max_frequency = max_frequency
        self.model = None
        self.use_smart_optimizer = use_smart_optimizer

    def preprocess_data(self,
                       freqs: np.ndarray,
                       Z_real: np.ndarray,
                       Z_imag: np.ndarray,
                       frequency_bin_size: float = 0.02) -> Tuple[np.ndarray, np.ndarray]:
        """
        数据预处理：频率平均、频率筛选、降采样、转换为复数形式

        【关键改进】只合并完全相同的频率，不进行分箱平均，保留更多数据特征

        Args:
            freqs: 频率数组 (Hz)
            Z_real: 阻抗实部 (Ω)
            Z_imag: 阻抗虚部 (Ω)
            frequency_bin_size: 频率分箱大小（对数坐标），默认 0.02（更精细）

        Returns:
            (处理后的频率数组, 处理后的阻抗复数数组)
        """
        try:
            # 1. 转换为复数形式 (impedance 库使用标准形式 Z = Z' - jZ'')
            Z = Z_real - 1j * Z_imag

            # 2. 去除无效值
            mask = ~(np.isnan(Z) | np.isinf(Z))
            freqs = freqs[mask]
            Z = Z[mask]

            # 3. 频率筛选 (使用参数配置)
            # 去除过低或过高的频率
            mask = (freqs >= self.min_frequency) & (freqs <= self.max_frequency)
            freqs = freqs[mask]
            Z = Z[mask]

            # 4. 【关键改进】只合并完全相同的频率，不进行分箱平均
            # 保留更多数据点用于拟合，提高拟合精度
            if len(freqs) > 0:
                # 按频率排序
                sort_idx = np.argsort(freqs)
                freqs = freqs[sort_idx]
                Z = Z[sort_idx]

                # 4.1 合并完全相同的频率（使用更宽松的容差）
                unique_freqs = []
                unique_Z = []

                current_freq = freqs[0]
                current_Z_list = [Z[0]]

                for i in range(1, len(freqs)):
                    # 如果频率相同（在较宽松的容差范围内）
                    if abs(freqs[i] - current_freq) < 0.01:  # 0.01 Hz 容差
                        current_Z_list.append(Z[i])
                    else:
                        # 计算当前频率组的平均值
                        unique_freqs.append(current_freq)
                        unique_Z.append(np.mean(current_Z_list))

                        # 开始新的频率组
                        current_freq = freqs[i]
                        current_Z_list = [Z[i]]

                # 添加最后一个频率组
                unique_freqs.append(current_freq)
                unique_Z.append(np.mean(current_Z_list))

                freqs = np.array(unique_freqs)
                Z = np.array(unique_Z)

                logger.info(f"合并相同频率：原始点数 -> {len(freqs)} 点")

                # 4.2 【改进】不对相近频率进行分箱平均，保留所有数据点
                # 只在数据点非常多时才进行降采样

            # 5. 降采样（如果启用且点数太多）
            if self.use_downsampling and len(freqs) > self.max_points:
                # 对数间隔采样
                log_freqs = np.log10(freqs)
                min_log = log_freqs.min()
                max_log = log_freqs.max()

                # 生成对数间隔的索引
                indices = np.linspace(0, len(log_freqs) - 1, self.max_points).astype(int)

                freqs = freqs[indices]
                Z = Z[indices]

                logger.info(f"降采样：最终 {len(freqs)} 点")

            # 6. 去除首尾点（高频感性点和低频噪声点）
            if self.drop_first > 0 and len(freqs) > self.drop_first:
                freqs = freqs[self.drop_first:]
                Z = Z[self.drop_first:]

            if self.drop_last > 0 and len(freqs) > self.drop_last:
                freqs = freqs[:-self.drop_last]
                Z = Z[:-self.drop_last]

            logger.info(f"数据预处理完成：最终 {len(freqs)} 点（用于参数拟合）")

            return freqs, Z

        except Exception as e:
            logger.error(f"数据预处理失败: {str(e)}")
            raise

    def _group_similar_frequencies(
        self,
        freqs: np.ndarray,
        Z: np.ndarray,
        tolerance: float = 1e-6
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        按相似频率分组并平均阻抗数据

        在指定容差内将相同频率的阻抗值取平均，减少数据点数量

        Args:
            freqs: 频率数组
            Z: 复数阻抗数组
            tolerance: 频率匹配容差（Hz）

        Returns:
            (unique_freqs, averaged_Z)
        """
        if len(freqs) == 0:
            return np.array([]), np.array([])

        # 按频率排序
        sort_idx = np.argsort(freqs)
        freqs_sorted = freqs[sort_idx]
        Z_sorted = Z[sort_idx]

        unique_freqs = []
        unique_Z = []

        current_freq = freqs_sorted[0]
        current_Z_list = [Z_sorted[0]]

        for i in range(1, len(freqs_sorted)):
            if abs(freqs_sorted[i] - current_freq) < tolerance:
                # 同一频率组
                current_Z_list.append(Z_sorted[i])
            else:
                # 不同频率，保存当前组
                unique_freqs.append(current_freq)
                unique_Z.append(np.mean(current_Z_list))

                # 开始新组
                current_freq = freqs_sorted[i]
                current_Z_list = [Z_sorted[i]]

        # 添加最后一组
        unique_freqs.append(current_freq)
        unique_Z.append(np.mean(current_Z_list))

        return np.array(unique_freqs), np.array(unique_Z)

    def _extract_platform_data(
        self,
        freqs: np.ndarray,
        Z_real: np.ndarray,
        Z_imag: np.ndarray,
        platform: Dict
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        提取单个平台的数据

        使用平台的 start_idx 和 end_idx 从完整数组中提取平台数据

        Args:
            freqs: 完整频率数组
            Z_real: 完整阻抗实部数组
            Z_imag: 完整阻抗虚部数组
            platform: 平台字典（包含 start_idx 和 end_idx）

        Returns:
            (platform_freqs, platform_Z_real, platform_Z_imag)
        """
        start_idx = platform['start_idx']
        end_idx = platform['end_idx']

        return (
            freqs[start_idx:end_idx+1].copy(),
            Z_real[start_idx:end_idx+1].copy(),
            Z_imag[start_idx:end_idx+1].copy()
        )

    def preprocess_data_by_platforms(
        self,
        freqs: np.ndarray,
        Z_real: np.ndarray,
        Z_imag: np.ndarray,
        segment_info: Dict,
        frequency_tolerance: float = 1e-6,
        apply_global_filtering: bool = True,
        apply_downsampling: bool = None,
        min_points_per_platform: int = 5  # 新增：每个平台保留的最小点数
    ) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """
        基于平台的频率平均预处理

        关键改进：在每个检测到的平台内分别平均，保留平台特定的阻抗特征

        Args:
            freqs: 频率数组 (Hz)
            Z_real: 阻抗实部 (Ω)
            Z_imag: 阻抗虚部 (Ω)
            segment_info: 段信息（包含平台数据）
            frequency_tolerance: 频率匹配容差 (Hz)，默认 1e-6
            apply_global_filtering: 平台平均后是否应用频率筛选
            apply_downsampling: 平台平均后是否降采样
            min_points_per_platform: 每个平台保留的最小点数（防止过度缩减）

        Returns:
            (processed_freqs, processed_Z, metadata)
        """
        try:
            # 初始化元数据
            metadata = {
                'original_points': len(freqs),
                'num_platforms': len(segment_info.get('platforms', [])),
                'platform_stats': [],
                'filtering_applied': False,
                'downsampling_applied': False
            }

            # 输入验证
            if len(freqs) != len(Z_real) or len(freqs) != len(Z_imag):
                raise ValueError("freqs, Z_real, and Z_imag must have the same length")

            if 'platforms' not in segment_info or len(segment_info['platforms']) == 0:
                logger.warning("未找到平台信息，回退到标准预处理方法")
                return self.preprocess_data(freqs, Z_real, Z_imag), {}

            # 转换为复数形式
            Z = Z_real - 1j * Z_imag

            # 去除无效值
            mask = ~(np.isnan(Z) | np.isinf(Z))
            freqs = freqs[mask]
            Z = Z[mask]
            Z_real = Z_real[mask]
            Z_imag = Z_imag[mask]

            logger.info(f"平台内频率平均预处理: {len(freqs)} 个有效点, "
                       f"{metadata['num_platforms']} 个平台")

            # 处理每个平台
            all_freqs = []
            all_Z = []

            for platform_idx, platform in enumerate(segment_info['platforms']):
                # 提取平台数据
                platform_freqs, platform_Z_real, platform_Z_imag = self._extract_platform_data(
                    freqs, Z_real, Z_imag, platform
                )

                if len(platform_freqs) == 0:
                    logger.warning(f"平台 {platform_idx} 无数据，跳过")
                    continue

                # 转换为复数
                platform_Z = platform_Z_real - 1j * platform_Z_imag

                # 【关键改进】使用较大的频率容差进行分组，保留更多数据点
                # 根据平台内数据点数动态调整容差
                platform_points = len(platform_freqs)
                if platform_points > 200:
                    # 数据点很多，使用较小的容差，适度平均
                    adaptive_tolerance = 0.01  # 0.01 Hz
                elif platform_points > 100:
                    adaptive_tolerance = 0.05  # 0.05 Hz
                else:
                    # 数据点较少，使用较大的容差
                    adaptive_tolerance = 0.5   # 0.5 Hz

                # 按相似频率分组并平均
                platform_freqs_avg, platform_Z_avg = self._group_similar_frequencies(
                    platform_freqs, platform_Z, tolerance=adaptive_tolerance
                )

                # 【新增】如果平均后点数太少，则进行智能采样保留更多点
                if len(platform_freqs_avg) < min_points_per_platform and len(platform_freqs) > min_points_per_platform:
                    # 使用对数间隔采样保留 min_points_per_platform 个点
                    log_freqs = np.log10(platform_freqs)
                    indices = np.linspace(0, len(log_freqs) - 1, min_points_per_platform).astype(int)
                    platform_freqs_avg = platform_freqs[indices]
                    platform_Z_avg = platform_Z[indices]
                    logger.info(f"  平台 {platform_idx}: 采样保留 {min_points_per_platform} 个点（原始{len(platform_freqs)}点）")
                # 保存结果
                all_freqs.extend(platform_freqs_avg)
                all_Z.extend(platform_Z_avg)

                # 记录统计信息
                platform_stat = {
                    'platform_idx': platform_idx,
                    'original_points': len(platform_freqs),
                    'averaged_points': len(platform_freqs_avg),
                    'avg_freq': platform.get('avg_freq', 0),
                    'freq_range': (platform.get('min_freq', 0), platform.get('max_freq', 0)),
                    'reduction_ratio': len(platform_freqs_avg) / len(platform_freqs) if len(platform_freqs) > 0 else 0
                }
                metadata['platform_stats'].append(platform_stat)

                logger.info(f"  平台 {platform_idx}: {len(platform_freqs)} -> {len(platform_freqs_avg)} 点 "
                           f"(平均频率={platform.get('avg_freq', 0):.2f} Hz)")

            # 转换为 numpy 数组
            processed_freqs = np.array(all_freqs)
            processed_Z = np.array(all_Z)

            logger.info(f"平台平均完成: {metadata['original_points']} -> {len(processed_freqs)} 点")

            # 应用全局频率筛选（可选）
            if apply_global_filtering:
                mask = (processed_freqs >= self.min_frequency) & (processed_freqs <= self.max_frequency)
                before_filter = len(processed_freqs)
                processed_freqs = processed_freqs[mask]
                processed_Z = processed_Z[mask]
                metadata['filtering_applied'] = True
                metadata['filtered_points'] = before_filter - len(processed_freqs)
                logger.info(f"频率筛选: {before_filter} -> {len(processed_freqs)} 点")

            # 应用降采样（可选）
            if apply_downsampling is None:
                apply_downsampling = self.use_downsampling

            if apply_downsampling and len(processed_freqs) > self.max_points:
                before_downsample = len(processed_freqs)

                # 对数间隔采样
                log_freqs = np.log10(processed_freqs)
                indices = np.linspace(0, len(log_freqs) - 1, self.max_points).astype(int)

                processed_freqs = processed_freqs[indices]
                processed_Z = processed_Z[indices]

                metadata['downsampling_applied'] = True
                metadata['downsampled_points'] = before_downsample - len(processed_freqs)
                logger.info(f"降采样: {before_downsample} -> {len(processed_freqs)} 点")

            # 应用 drop_first/drop_last（如果配置）
            if self.drop_first > 0 and len(processed_freqs) > self.drop_first:
                processed_freqs = processed_freqs[self.drop_first:]
                processed_Z = processed_Z[self.drop_first:]

            if self.drop_last > 0 and len(processed_freqs) > self.drop_last:
                processed_freqs = processed_freqs[:-self.drop_last]
                processed_Z = processed_Z[:-self.drop_last]

            metadata['final_points'] = len(processed_freqs)

            logger.info(f"平台内频率平均预处理完成: 最终 {len(processed_freqs)} 点")

            return processed_freqs, processed_Z, metadata

        except Exception as e:
            logger.error(f"平台内频率平均预处理失败: {str(e)}")
            # 回退到标准预处理方法
            logger.info("回退到标准预处理方法")
            return self.preprocess_data(freqs, Z_real, Z_imag), {}

    def _estimate_initial_guess(self, freqs: np.ndarray, Z: np.ndarray) -> List[float]:
        """
        根据数据自动估计初始猜测值

        Args:
            freqs: 频率数组
            Z: 阻抗复数数组

        Returns:
            初始猜测值列表 [Rs, Rct, CPE_Q, CPE_n, W_sigma]
        """
        try:
            # 参数边界（与 eis_optimizer.py 保持一致）
            Rs_min, Rs_max = 1e-6, 10.0
            Rct_min, Rct_max = 1e-6, 100.0
            CPE_Q_min, CPE_Q_max = 1e-9, 10.0
            CPE_n_min, CPE_n_max = 0.1, 1.0
            W_sigma_min, W_sigma_max = 0.0, 10.0

            # 1. 估计 Rs（高频截距）
            # 使用最高频率点的阻抗实部作为 Rs 的估计
            high_freq_idx = np.argmax(freqs)
            Rs_est = abs(Z[high_freq_idx].real)
            # 限制在边界内
            Rs_est = np.clip(Rs_est, Rs_min, Rs_max)
            # 确保不为0
            Rs_est = max(Rs_est, 0.01)

            # 2. 估计 Rct（半圆直径）
            # 找到阻抗实部的最大值和最小值
            Z_real = Z.real
            Z_real_min = np.min(Z_real)
            Z_real_max = np.max(Z_real)
            Rct_est = Z_real_max - Z_real_min

            # 确保 Rct 为正且在合理范围内
            if Rct_est <= 0:
                Rct_est = 0.1
            Rct_est = np.clip(Rct_est, Rct_min, Rct_max)
            # 确保不为0
            Rct_est = max(Rct_est, 0.01)

            # 3. 估计 CPE_Q
            # 使用特征频率 f_max = 1/(2*pi*Rct*CPE)
            # 找到虚部最小值（最负）对应的频率
            Z_imag = Z.imag
            min_imag_idx = np.argmin(Z_imag)
            f_max = freqs[min_imag_idx]

            # 确保 f_max 合理
            if f_max <= 0 or np.isnan(f_max) or np.isinf(f_max):
                # 使用频率中位数
                f_max = np.median(freqs)
                if f_max <= 0:
                    f_max = 100.0  # 默认值

            # CPE_Q ≈ 1/(2*pi*Rct*f_max)
            CPE_Q_est = 1.0 / (2 * np.pi * Rct_est * f_max)

            # 限制 CPE_Q 在合理范围内
            CPE_Q_est = np.clip(CPE_Q_est, CPE_Q_min, CPE_Q_max)

            # 4. CPE_n 通常在 0.7-1.0 之间
            CPE_n_est = 0.85

            # 5. Warburg 系数（通常很小）
            W_sigma_est = 0.01

            # 再次检查所有值，确保在边界内
            Rs_est = np.clip(Rs_est, Rs_min, Rs_max)
            Rct_est = np.clip(Rct_est, Rct_min, Rct_max)
            CPE_Q_est = np.clip(CPE_Q_est, CPE_Q_min, CPE_Q_max)
            CPE_n_est = np.clip(CPE_n_est, CPE_n_min, CPE_n_max)
            W_sigma_est = np.clip(W_sigma_est, W_sigma_min, W_sigma_max)

            initial_guess = [Rs_est, Rct_est, CPE_Q_est, CPE_n_est, W_sigma_est]

            logger.info(f"自动估计初始值: Rs={Rs_est:.4f}, Rct={Rct_est:.4f}, "
                       f"CPE_Q={CPE_Q_est:.6f}, CPE_n={CPE_n_est:.2f}, W_sigma={W_sigma_est:.4f}")

            return initial_guess

        except Exception as e:
            logger.warning(f"自动估计初始值失败，使用默认值: {str(e)}")
            return self.INITIAL_GUESS.copy()

    def _auto_optimize(self,
                       freqs_processed: np.ndarray,
                       Z_processed: np.ndarray,
                       freqs_original: np.ndarray,
                       Z_real_original: np.ndarray,
                       Z_imag_original: np.ndarray) -> Optional[dict]:
        """
        自动尝试多种优化方法，选择最优结果

        【新增】包含神经网络预测方法

        Args:
            freqs_processed: 处理后的频率数组（用于拟合）
            Z_processed: 处理后的阻抗复数数组（用于拟合）
            freqs_original: 原始频率数组（用于预测）
            Z_real_original: 原始阻抗实部
            Z_imag_original: 原始阻抗虚部

        Returns:
            最好的结果字典，包含 parameters, fitted_data, quality_metrics, method
        """
        methods_to_try = [
            ('smart_differential_evolution', 'smart', False),
            ('impedance_single', 'impedance', False),
            ('impedance_multi_start', 'impedance', True),
        ]

        # 如果 PyTorch 可用，添加神经网络方法
        if TORCH_AVAILABLE and load_trained_model is not None:
            methods_to_try.insert(0, ('neural_network', 'neural'))
            logger.info("✓ 神经网络功能可用，将作为首选方法")
        else:
            logger.info("○ 神经网络功能不可用（需要安装 PyTorch），跳过此方法")

        best_result = None
        best_rmse = float('inf')
        best_method = None

        for item in methods_to_try:
            method_name = item[0]
            opt_method = item[1] if len(item) > 1 else None
            multi_start = item[2] if len(item) > 2 else False

            try:
                logger.info(f"尝试方法: {method_name}")

                if opt_method == 'neural':
                    # 【新增】使用神经网络预测
                    try:
                        # 尝试加载已训练的模型
                        neural_fitter = load_trained_model()

                        # 预测参数
                        parameters = neural_fitter.predict(
                            Z_processed.real,
                            Z_processed.imag,
                            freqs_processed
                        )
                        confidences = None
                        circuit_func = create_randles_circuit_model()

                        logger.info(f"  神经网络预测参数: {parameters}")

                    except FileNotFoundError:
                        logger.warning(f"  神经网络模型文件不存在，跳过此方法")
                        continue
                    except Exception as e:
                        logger.warning(f"  神经网络预测失败: {e}")
                        continue

                elif opt_method == 'smart':
                    # 尝试智能优化
                    opt_result = smart_optimize(
                        freqs_processed,
                        Z_processed.real,
                        Z_processed.imag,
                        method='differential_evolution',
                        use_dynamic_bounds=False
                    )
                    parameters = opt_result.parameters
                    confidences = None
                    circuit_func = create_randles_circuit_model()

                else:  # impedance
                    # 估计初始值
                    initial_guess = self._estimate_initial_guess(freqs_processed, Z_processed)

                    # 拟合
                    if multi_start:
                        best = self._multi_start_fit(freqs_processed, Z_processed, initial_guess)
                        if best is None:
                            continue
                        parameters = best['parameters']
                        confidences = best.get('confidences', None)
                    else:
                        parameters, Z_fit, confidences = self._single_fit(
                            freqs_processed, Z_processed, initial_guess
                        )

                    circuit_func = create_randles_circuit_model()

                # 预测原始频率点（用于可视化）
                Z_fit_full = circuit_func(freqs_original, parameters)

                # 【关键修复】使用处理后的数据计算质量指标
                # 因为拟合是基于处理后的数据进行的
                Z_fit_processed = circuit_func(freqs_processed, parameters)
                quality_metrics = self._calculate_quality_metrics(Z_processed, Z_fit_processed)

                rmse = quality_metrics['rmse']
                logger.info(f"  {method_name}: RMSE = {rmse:.6f}, R² = {quality_metrics['r_squared']:.6f}")

                # 如果是当前最好的结果
                if rmse < best_rmse:
                    best_rmse = rmse
                    best_method = method_name

                    # 构建参数字典
                    param_dict = {}
                    for i, param_name in enumerate(self.PARAM_NAMES):
                        if i < len(parameters):
                            error = confidences[i] if confidences is not None and i < len(confidences) else 0.0
                            param_dict[param_name] = (parameters[i], error)

                    best_result = {
                        'parameters': param_dict,
                        'fitted_data': {
                            'frequency': freqs_original,
                            'z_real': Z_fit_full.real,
                            'z_imag': Z_fit_full.imag,
                            'z_real_full': Z_fit_full.real,
                            'z_imag_full': Z_fit_full.imag
                        },
                        'quality_metrics': quality_metrics,
                        'method': method_name
                    }
                    logger.info(f"  ✓ {method_name} 是当前最佳方法 (RMSE={rmse:.6f})")

            except (OSError, RuntimeError) as e:
                logger.warning(f"  {method_name} 失败: {e}")
                continue
            except Exception as e:
                logger.warning(f"  {method_name} 失败: {type(e).__name__}: {e}")
                continue

        if best_result is not None:
            logger.info(f"自动寻优完成：最佳方法={best_method}, RMSE={best_rmse:.6f}")
        else:
            logger.warning("所有优化方法都失败")

        return best_result

    def _single_fit(self, freqs: np.ndarray, Z: np.ndarray, initial_guess: List[float]) -> tuple:
        """
        单次拟合

        Returns:
            (parameters, Z_fit, confidences)
        """
        from impedance.models.circuits import CustomCircuit

        self.model = CustomCircuit(
            circuit=self.CIRCUIT_MODEL,
            initial_guess=initial_guess
        )

        logger.info("开始拟合...")
        self.model.fit(freqs, Z)
        logger.info("拟合完成")

        parameters = self.model.parameters_
        Z_fit = self.model.predict(freqs)
        confidences = getattr(self.model, 'conf_', None)

        return parameters, Z_fit, confidences

    def _multi_start_fit(self, freqs: np.ndarray, Z: np.ndarray,
                        base_guess: List[float],
                        n_attempts: int = 5) -> Optional[dict]:
        """
        多起点拟合：尝试多个初始值，选择RMSE最小的

        Args:
            freqs: 频率数组
            Z: 阻抗复数数组
            base_guess: 基础初始猜测值
            n_attempts: 尝试次数

        Returns:
            最好的拟合结果字典，如果都失败则返回 None
        """
        logger.info(f"开始多起点拟合（{n_attempts} 个尝试）...")

        best_result = None
        best_rmse = float('inf')

        # 生成多个初始猜测值（在基础值附近扰动）
        import random

        for attempt in range(n_attempts):
            try:
                # 生成扰动的初始值
                if attempt == 0:
                    # 第一次使用基础值
                    guess = base_guess
                else:
                    # 其他次在基础值附近扰动（±50%）
                    guess = []
                    for val in base_guess:
                        perturbation = random.uniform(0.5, 1.5)
                        guess.append(val * perturbation)

                    # 确保所有值为正
                    guess = [max(abs(g), 1e-6) for g in guess]

                logger.info(f"尝试 {attempt + 1}/{n_attempts}: {guess}")

                # 拟合
                from impedance.models.circuits import CustomCircuit
                model = CustomCircuit(
                    circuit=self.CIRCUIT_MODEL,
                    initial_guess=guess
                )
                model.fit(freqs, Z)
                Z_fit = model.predict(freqs)

                # 计算 RMSE
                rmse = np.sqrt(np.mean(np.abs(Z - Z_fit) ** 2))

                logger.info(f"  RMSE = {rmse:.6f}")

                # 如果是当前最好的结果，保存
                if rmse < best_rmse:
                    best_rmse = rmse
                    best_result = {
                        'parameters': model.parameters_,
                        'Z_fit': Z_fit,
                        'confidences': getattr(model, 'conf_', None),
                        'rmse': rmse
                    }
                    logger.info(f"  ✓ 找到更好的结果（RMSE = {rmse:.6f}）")

            except Exception as e:
                logger.warning(f"  尝试 {attempt + 1} 失败: {str(e)}")
                continue

        if best_result is not None:
            logger.info(f"多起点拟合完成，最佳 RMSE = {best_result['rmse']:.6f}")
        else:
            logger.warning("所有尝试都失败了")

        return best_result

    def fit_segment_data(self,
                        freqs: np.ndarray,
                        Z_real: np.ndarray,
                        Z_imag: np.ndarray,
                        initial_guess: Optional[List[float]] = None,
                        auto_estimate: bool = True,
                        multi_start: bool = False,  # 改为默认 False，优先使用智能优化
                        optimization_method: str = 'smart',
                        segment_info: Optional[Dict] = None,  # 新增：段信息（包含平台数据）
                        use_platform_averaging: bool = False) -> FittingResult:  # 新增：是否使用平台内频率平均
        """
        拟合单个段的数据

        Args:
            freqs: 频率数组 (Hz)
            Z_real: 阻抗实部 (Ω)
            Z_imag: 阻抗虚部 (Ω)
            initial_guess: 初始猜测值（可选）
            auto_estimate: 是否自动估计初始值
            multi_start: 是否使用多起点拟合（已被智能优化取代）
            optimization_method: 优化方法 ('smart', 'impedance', 'hybrid')
            segment_info: 段信息（包含平台数据），用于平台内频率平均
            use_platform_averaging: 是否使用平台内频率平均（默认 False）

        Returns:
            FittingResult: 拟合结果
        """
        result = FittingResult()
        result.original_data = {
            'frequency': freqs,
            'z_real': Z_real,
            'z_imag': Z_imag
        }

        try:
            # 1. 数据预处理
            if use_platform_averaging and segment_info is not None:
                # 使用平台内频率平均
                logger.info("使用平台内频率平均")
                freqs_processed, Z_processed, preprocess_metadata = self.preprocess_data_by_platforms(
                    freqs, Z_real, Z_imag, segment_info
                )
                result.preprocessing_metadata = preprocess_metadata  # 保存预处理元数据

                # 保存平均后的数据用于可视化
                result.averaged_data = {
                    'frequency': freqs_processed,
                    'z_real': Z_processed.real,
                    'z_imag': Z_processed.imag
                }
            else:
                # 使用原始的全局预处理
                freqs_processed, Z_processed = self.preprocess_data(freqs, Z_real, Z_imag)

            # 【新增】验证预处理后的数据
            if len(freqs_processed) < 5:
                raise ValueError(f"预处理后数据点太少 ({len(freqs_processed)} 个点)，无法拟合")

            # 检查是否有NaN或Inf
            if np.any(np.isnan(freqs_processed)) or np.any(np.isinf(freqs_processed)):
                raise ValueError("频率数组包含NaN或Inf值")

            if np.any(np.isnan(Z_processed)) or np.any(np.isinf(Z_processed)):
                raise ValueError("阻抗数组包含NaN或Inf值")

            # 【新增】详细的数据诊断
            logger.info(f"[数据诊断] 段{result.segment_idx}: "
                       f"原始数据点={len(freqs)}, "
                       f"处理后数据点={len(freqs_processed)}, "
                       f"频率范围=[{freqs_processed.min():.2f}, {freqs_processed.max():.2f}], "
                       f"Z实部范围=[{Z_processed.real.min():.4f}, {Z_processed.real.max():.4f}], "
                       f"Z虚部范围=[{Z_processed.imag.min():.4f}, {Z_processed.imag.max():.4f}]")

            # 检查数据是否有明显的模式（奇数段vs偶数段）
            if len(freqs_processed) < 10:
                logger.warning(f"[警告] 段{result.segment_idx}: 处理后数据点很少 ({len(freqs_processed)})")

            # 检查阻抗数据是否单调（可能导致拟合困难）
            if np.all(np.diff(Z_processed.real) > 0) or np.all(np.diff(Z_processed.real) < 0):
                logger.warning(f"[警告] 段{result.segment_idx}: 阻抗实部单调，可能是直线")

            # 2. 使用智能优化器（已简化，只使用最佳方法）
            logger.info("使用智能优化器进行拟合")

            # 【调试】输出数据信息
            logger.info(f"拟合数据: freqs_shape={freqs_processed.shape}, "
                       f"freq_range=[{freqs_processed.min():.2f}, {freqs_processed.max():.2f}], "
                       f"Z_real_range=[{Z_processed.real.min():.4f}, {Z_processed.real.max():.4f}], "
                       f"Z_imag_range=[{Z_processed.imag.min():.4f}, {Z_processed.imag.max():.4f}]")

            try:
                opt_result = smart_optimize(
                    freqs_processed,
                    Z_processed.real,
                    Z_processed.imag,
                    method='differential_evolution',
                    use_dynamic_bounds=False  # 【关键】禁用动态边界，使用固定边界
                )
                parameters = opt_result.parameters
                # 创建电路模型函数用于预测
                circuit_func = create_randles_circuit_model()

                # 【关键】对原始数据的所有频率点进行预测，确保拟合曲线覆盖所有原始数据
                Z_fit_full = circuit_func(freqs, parameters)  # 使用原始频率
                Z_fit_processed = circuit_func(freqs_processed, parameters)  # 用于质量评估

            except (OSError, RuntimeError) as e:
                # 【回退】如果智能优化失败，回退到 impedance 库方法
                logger.warning(f"智能优化失败 (段 {result.segment_idx}): {e}，回退到 impedance 库方法")
                logger.info("使用 impedance 库作为备用方法")

                try:
                    # 设置初始猜测值
                    if initial_guess is None and auto_estimate:
                        initial_guess = self._estimate_initial_guess(freqs_processed, Z_processed)
                    elif initial_guess is None:
                        initial_guess = self.INITIAL_GUESS.copy()

                    # 单次拟合
                    parameters, Z_fit, confidences = self._single_fit(freqs_processed, Z_processed, initial_guess)

                    # 保存电路模型函数用于后续预测原始频率点
                    circuit_func = create_randles_circuit_model()

                    # 【关键】对原始数据的所有频率点进行预测，确保拟合曲线覆盖所有原始数据
                    Z_fit_full = circuit_func(freqs, parameters)  # 使用原始频率
                    Z_fit_processed = circuit_func(freqs_processed, parameters)  # 用于质量评估

                    # 创建模型对象
                    class SimpleModel:
                        def __init__(self, params, circuit_func):
                            self.parameters_ = params
                            self.circuit_func = circuit_func
                            self.conf_ = confidences

                        def predict(self, freqs):
                            return self.circuit_func(freqs, self.parameters_)

                    self.model = SimpleModel(parameters, circuit_func)

                except Exception as e2:
                    logger.error(f"回退方法也失败: {e2}")
                    result.fitting_status = "failed"
                    result.error_message = f"Smart optimizer: {str(e)}\nFallback: {str(e2)}"
                    return result

            except Exception as e:
                logger.error(f"Error during optimization (段 {result.segment_idx}): {type(e).__name__}: {e}")
                result.fitting_status = "failed"
                result.error_message = f"{type(e).__name__}: {str(e)}"
                return result

            # 只有智能优化成功的情况下才执行到这里
            # 创建一个简单的模型对象来存储参数（用于后续调用）
            class SimpleModel:
                def __init__(self, params, circuit_func):
                    self.parameters_ = params
                    self.circuit_func = circuit_func
                    self.conf_ = None

                def predict(self, freqs):
                    return self.circuit_func(freqs, self.parameters_)

            self.model = SimpleModel(parameters, circuit_func)
            confidences = None

            result.fitting_status = 'success'
            logger.info(f"智能优化完成: cost={opt_result.cost:.6f}")

            # 6. 构建参数字典
            for i, param_name in enumerate(self.PARAM_NAMES):
                if i < len(parameters):
                    value = parameters[i]
                    # 如果有置信度则使用，否则设为 0
                    error = confidences[i] if confidences is not None and i < len(confidences) else 0.0
                    result.parameters[param_name] = (value, error)

            # 7. 预测拟合曲线（【关键】使用原始频率点，确保覆盖所有原始数据）
            # 使用电路模型函数直接计算原始频率点的阻抗值，而不是使用模型的predict方法
            # 这样可以确保拟合曲线覆盖所有原始数据点
            Z_fit_full = circuit_func(freqs, parameters)

            result.fitted_data = {
                'frequency': freqs,  # 原始频率数组
                'z_real': Z_fit_full.real,
                'z_imag': Z_fit_full.imag,
                'z_real_full': Z_fit_full.real,
                'z_imag_full': Z_fit_full.imag
            }

            # 【关键修复】使用处理后的数据计算拟合质量指标
            # 因为拟合是基于处理后的数据进行的，所以质量评估也应该基于处理后的数据
            Z_fit_for_quality = circuit_func(freqs_processed, parameters)

            # 8. 计算拟合质量指标（使用处理后的数据）
            result.quality_metrics = self._calculate_quality_metrics(
                Z_processed, Z_fit_for_quality
            )

            # 如果使用了平台平均，额外保存原始数据的质量指标作为参考
            if use_platform_averaging and segment_info is not None:
                Z_original = Z_real - 1j * Z_imag
                result.quality_metrics_original = self._calculate_quality_metrics(
                    Z_original, Z_fit_full
                )
                logger.info(f"拟合成功 - 处理后数据RMSE: {result.quality_metrics['rmse']:.6f}, "
                           f"R²: {result.quality_metrics['r_squared']:.6f}")
                logger.info(f"（参考）原始数据RMSE: {result.quality_metrics_original['rmse']:.6f}, "
                           f"R²: {result.quality_metrics_original['r_squared']:.6f}")
            else:
                logger.info(f"拟合成功 - RMSE: {result.quality_metrics['rmse']:.6f}, "
                           f"R²: {result.quality_metrics['r_squared']:.6f}")

            result.fitting_status = "success"
            logger.info(f"拟合成功，RMSE: {result.quality_metrics['rmse']:.6f}")

        except Exception as e:
            result.fitting_status = "failed"
            result.error_message = str(e)
            logger.error(f"拟合失败: {str(e)}")

        return result

    def fit_all_segments(self, processor, use_platform_averaging: bool = False) -> List[FittingResult]:
        """
        拟合处理器中所有检测到的段

        Args:
            processor: EISDataProcessor 实例，已加载并检测过段
            use_platform_averaging: 是否使用平台内频率平均（默认 False）

        Returns:
            List[FittingResult]: 每个段的拟合结果
        """
        results = []

        if processor.data is None:
            logger.error("处理器未加载数据")
            return results

        if not processor.segments:
            logger.warning("没有检测到段，无法拟合")
            return results

        logger.info(f"开始拟合 {len(processor.segments)} 个段...")

        for seg_idx, segment_info in enumerate(processor.segments):
            try:
                # 获取该段的数据
                segment_data, _ = processor.get_segment_data(seg_idx)

                freqs = segment_data['EIS频率反馈'].values
                Z_real = segment_data['EIS阻抗实部'].values
                Z_imag = segment_data['EIS阻抗虚部'].values

                # 拟合该段
                result = self.fit_segment_data(
                    freqs, Z_real, Z_imag,
                    segment_info=segment_info,  # 传递段信息（包含平台数据）
                    use_platform_averaging=use_platform_averaging  # 启用平台内频率平均
                )
                result.segment_idx = seg_idx
                result.segment_info = segment_info.copy()
                result.current_value = segment_info.get('avg_current', 0.0)

                results.append(result)

                logger.info(f"段 {seg_idx + 1}/{len(processor.segments)} 拟合完成: "
                          f"状态={result.fitting_status}")

            except Exception as e:
                logger.error(f"段 {seg_idx + 1} 拟合失败: {str(e)}")
                # 创建失败结果
                result = FittingResult()
                result.segment_idx = seg_idx
                result.segment_info = segment_info.copy()
                result.fitting_status = "failed"
                result.error_message = str(e)
                results.append(result)

        return results

    def fit_batch_files(self,
                       file_paths: List[Path],
                       platform_variance: float = 5.0,
                       min_platform_length: int = 100,
                       platform_drop_threshold: float = 5.0,
                       use_platform_averaging: bool = False) -> List[FittingResult]:
        """
        批量拟合多个文件

        对每个文件：
        1. 加载数据
        2. 执行段检测（使用 EISDataProcessor）
        3. 对每个检测到的段分别拟合
        4. 收集所有段的拟合结果

        Args:
            file_paths: 文件路径列表
            platform_variance: 平台内最大波动
            min_platform_length: 最小平台长度
            platform_drop_threshold: 平台间下降阈值
            use_platform_averaging: 是否使用平台内频率平均（默认 False）

        Returns:
            List[FittingResult]: 所有文件所有段的拟合结果
        """
        from .data_processor import EISDataProcessor

        all_results = []

        logger.info(f"开始批量拟合 {len(file_paths)} 个文件...")

        for i, file_path in enumerate(file_paths):
            try:
                logger.info(f"处理文件 {i + 1}/{len(file_paths)}: {file_path.name}")

                # 1. 加载数据
                processor = EISDataProcessor(
                    platform_variance=platform_variance,
                    min_platform_length=min_platform_length,
                    platform_drop_threshold=platform_drop_threshold
                )

                if not processor.load_csv(file_path):
                    logger.error(f"文件加载失败: {file_path.name}")
                    continue

                # 2. 检测段（使用现有的平台检测算法）
                segments = processor.find_continuous_decreasing_segments()

                if not segments:
                    logger.warning(f"文件 {file_path.name} 未检测到段，跳过")
                    continue

                logger.info(f"文件 {file_path.name} 检测到 {len(segments)} 个段")

                # 3. 对所有段进行拟合（传递平台平均参数）
                file_results = self.fit_all_segments(processor, use_platform_averaging=use_platform_averaging)

                # 4. 为每个结果添加文件名
                for result in file_results:
                    result.file_name = file_path.name

                all_results.extend(file_results)

            except Exception as e:
                logger.error(f"拟合失败 {file_path.name}: {str(e)}")
                continue

        logger.info(f"批量拟合完成，共获得 {len(all_results)} 个段的拟合结果")

        return all_results

    def _calculate_quality_metrics(self,
                                   original_Z: np.ndarray,
                                   fitted_Z: np.ndarray) -> Dict[str, float]:
        """
        计算拟合质量指标

        Args:
            original_Z: 原始阻抗（复数）
            fitted_Z: 拟合阻抗（复数）

        Returns:
            Dict: 质量指标字典
        """
        try:
            # 计算残差
            residuals = original_Z - fitted_Z

            # RMSE (均方根误差)
            rmse = np.sqrt(np.mean(np.abs(residuals) ** 2))

            # MAE (平均绝对误差)
            mae = np.mean(np.abs(residuals))

            # R-squared (决定系数)
            ss_res = np.sum(np.abs(residuals) ** 2)
            ss_tot = np.sum(np.abs(original_Z - np.mean(original_Z)) ** 2)
            r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

            return {
                'rmse': float(rmse),
                'mae': float(mae),
                'r_squared': float(r_squared)
            }

        except Exception as e:
            logger.error(f"计算质量指标失败: {str(e)}")
            return {
                'rmse': 0.0,
                'mae': 0.0,
                'r_squared': 0.0
            }

    def results_to_dataframe(self, results: List[FittingResult]) -> pd.DataFrame:
        """
        将拟合结果转换为 DataFrame

        每行对应一个段的拟合结果

        Args:
            results: 拟合结果列表

        Returns:
            pd.DataFrame: 结果表格
        """
        data = []

        for result in results:
            row = {
                'file_name': result.file_name,
                'segment_idx': result.segment_idx,
                'current': result.current_value,
                'num_platforms': result.segment_info.get('num_platforms', 0),
                'start_freq': result.segment_info.get('start_freq', 0),
                'end_freq': result.segment_info.get('end_freq', 0),
                'freq_drop': result.segment_info.get('freq_drop', 0),
                'fitting_status': result.fitting_status,
            }

            # 添加工况值（如果存在）
            condition_values = result.segment_info.get('condition_values', {})
            if condition_values:
                for col, value in condition_values.items():
                    if value is not None:
                        row[col] = value

            # 添加参数及误差
            for param_name in self.PARAM_NAMES:
                if param_name in result.parameters:
                    value, error = result.parameters[param_name]
                    row[param_name] = value
                    row[f'{param_name}_error'] = error
                else:
                    row[param_name] = np.nan
                    row[f'{param_name}_error'] = np.nan

            # 添加质量指标
            row.update(result.quality_metrics)

            # 如果失败，添加错误信息
            if result.fitting_status == 'failed':
                row['error_message'] = result.error_message

            data.append(row)

        df = pd.DataFrame(data)

        # 按文件名和段索引排序
        if 'file_name' in df.columns and 'segment_idx' in df.columns:
            df = df.sort_values(['file_name', 'segment_idx'])

        return df

    @staticmethod
    def discover_eis_files(directory: Union[str, Path],
                          pattern: str = "*-eis.csv") -> List[Path]:
        """
        在目录中发现 EIS 数据文件

        Args:
            directory: 目录路径
            pattern: 文件匹配模式

        Returns:
            List[Path]: 文件路径列表（已排序）
        """
        directory = Path(directory)

        if not directory.is_dir():
            logger.error(f"目录不存在: {directory}")
            return []

        files = sorted(directory.glob(pattern))
        logger.info(f"在 {directory} 中发现 {len(files)} 个匹配的文件")

        return files


# 导出的符号
__all__ = ['EISCircuitFitter', 'FittingResult']
