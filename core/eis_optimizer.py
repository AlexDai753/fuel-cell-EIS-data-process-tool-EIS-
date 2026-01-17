# -*- coding: utf-8 -*-
"""
EIS 智能优化器
功能：使用多种优化算法自动寻找最佳拟合参数
"""

import numpy as np
from typing import List, Tuple, Callable, Optional, Dict
import logging
from scipy.optimize import differential_evolution, minimize, basinhopping
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class OptimizationResult:
    """优化结果"""
    parameters: np.ndarray
    cost: float
    success: bool
    message: str
    n_iterations: int


class EISCostFunction:
    """EIS 拟合的代价函数"""

    def __init__(self,
                 freqs: np.ndarray,
                 Z_actual: np.ndarray,
                 circuit_model: Callable):
        """
        初始化代价函数

        Args:
            freqs: 频率数组
            Z_actual: 实际阻抗（复数）
            circuit_model: 电路模型函数，接受参数返回阻抗
        """
        self.freqs = freqs
        self.Z_actual = Z_actual
        self.circuit_model = circuit_model

        # 预计算实际阻抗的模和相位
        self.Z_actual_mod = np.abs(Z_actual)
        self.Z_actual_phase = np.angle(Z_actual)
        self.Z_real_actual = Z_actual.real
        self.Z_imag_actual = Z_actual.imag

        # 用于归一化的参考值
        self.mod_scale = np.median(self.Z_actual_mod)
        self.phase_scale = np.pi / 2  # 相位范围约 -90° 到 90°

    def combined_cost(self, params: np.ndarray) -> float:
        """
        组合代价函数（推荐使用）

        考虑：
        1. 阻抗模的误差
        2. 阻抗相位的误差
        3. 实部和虚部的误差
        4. 物理约束惩罚

        Args:
            params: 电路参数 [Rs, Rct, CPE_Q, CPE_n, W_sigma]

        Returns:
            总代价
        """
        try:
            # 先检查参数有效性
            if not np.all(np.isfinite(params)):
                return 1e8

            # 检查参数是否在合理范围内
            if np.any(params < -1e6) or np.any(params > 1e6):
                return 1e8

            # 1. 计算预测阻抗
            Z_pred = self.circuit_model(self.freqs, params)

            # 检查预测结果是否有效
            if not np.all(np.isfinite(Z_pred)):
                return 1e8

            # 2. 检查参数是否物理合理
            penalty = self._physical_penalty(params)

            if penalty > 1e6:
                return penalty  # 参数不合理，返回大代价

            # 3. 模误差（归一化）
            Z_pred_mod = np.abs(Z_pred)
            mod_error = np.mean(((Z_pred_mod - self.Z_actual_mod) / (self.mod_scale + 1e-10)) ** 2)

            # 检查误差是否有效
            if not np.isfinite(mod_error):
                return 1e8

            # 4. 相位误差（归一化）
            Z_pred_phase = np.angle(Z_pred)
            # 处理相位跳变
            phase_diff = np.angle(np.exp(1j * (Z_pred_phase - self.Z_actual_phase)))
            phase_error = np.mean((phase_diff / self.phase_scale) ** 2)

            if not np.isfinite(phase_error):
                return 1e8

            # 5. 实部误差（归一化）
            real_scale = np.std(self.Z_real_actual)
            real_error = np.mean(((Z_pred.real - self.Z_real_actual) / (real_scale + 1e-10)) ** 2)

            if not np.isfinite(real_error):
                return 1e8

            # 6. 虚部误差（归一化）
            imag_scale = np.std(self.Z_imag_actual)
            imag_error = np.mean(((Z_pred.imag - self.Z_imag_actual) / (imag_scale + 1e-10)) ** 2)

            if not np.isfinite(imag_error):
                return 1e8

            # 7. 组合权重（可根据数据特点调整）
            w_mod = 2.0      # 模的权重
            w_phase = 1.0    # 相位的权重
            w_real = 1.5     # 实部的权重
            w_imag = 1.5     # 虚部的权重

            total_cost = (w_mod * mod_error +
                         w_phase * phase_error +
                         w_real * real_error +
                         w_imag * imag_error +
                         penalty)

            if not np.isfinite(total_cost):
                return 1e8

            return total_cost

        except OSError as e:
            # [Errno 22] 通常是 OSError
            logger.warning(f"OSError in cost calculation: {str(e)}, params={params}")
            return 1e8
        except Exception as e:
            # 如果计算失败，返回大代价
            logger.debug(f"代价计算失败: {str(e)}, type={type(e).__name__}")
            return 1e8

    def rmse_cost(self, params: np.ndarray) -> float:
        """
        简单的 RMSE 代价函数

        Args:
            params: 电路参数

        Returns:
            RMSE
        """
        try:
            Z_pred = self.circuit_model(self.freqs, params)
            penalty = self._physical_penalty(params)

            if penalty > 1e6:
                return penalty

            rmse = np.sqrt(np.mean(np.abs(Z_pred - self.Z_actual) ** 2))

            # 归一化
            rmse_normalized = rmse / self.mod_scale

            return rmse_normalized + penalty

        except Exception as e:
            logger.debug(f"RMSE 计算失败: {str(e)}")
            return 1e6

    def _physical_penalty(self, params: np.ndarray) -> float:
        """
        物理约束惩罚

        检查参数是否在合理范围内

        Args:
            params: [Rs, Rct, CPE_Q, CPE_n, W_sigma]

        Returns:
            惩罚值
        """
        Rs, Rct, CPE_Q, CPE_n, W_sigma = params

        penalty = 0.0

        # Rs 应该大于 0
        if Rs <= 0:
            penalty += 1000 * abs(Rs)

        # Rct 应该大于 0
        if Rct <= 0:
            penalty += 1000 * abs(Rct)

        # CPE_Q 应该在合理范围内 (1e-9 到 1)
        if CPE_Q <= 0 or CPE_Q > 1:
            penalty += 1000

        # CPE_n 应该在 0.1 到 1.0 之间（放宽范围）
        if CPE_n < 0.1 or CPE_n > 1.0:
            penalty += 100 * abs(CPE_n - 0.85)  # 降低惩罚权重5倍

        # W_sigma 应该大于 0
        if W_sigma < 0:
            penalty += 1000 * abs(W_sigma)

        return penalty


class EISOptimizer:
    """EIS 智能优化器"""

    def __init__(self,
                 freqs: np.ndarray,
                 Z_actual: np.ndarray,
                 circuit_model: Callable,
                 param_bounds: List[Tuple[float, float]]):
        """
        初始化优化器

        Args:
            freqs: 频率数组
            Z_actual: 实际阻抗
            circuit_model: 电路模型函数
            param_bounds: 参数边界 [(min, max), ...]
        """
        self.freqs = freqs
        self.Z_actual = Z_actual
        self.circuit_model = circuit_model
        self.param_bounds = param_bounds

        # 创建代价函数
        self.cost_func = EISCostFunction(freqs, Z_actual, circuit_model)

    def optimize_differential_evolution(self,
                                       strategy: str = 'best1bin',
                                       maxiter: int = 1000,
                                       popsize: int = 15,
                                       seed: Optional[int] = None,
                                       tol: float = 1e-7) -> OptimizationResult:
        """
        差分进化算法（全局优化，推荐）

        Args:
            strategy: 差分进化策略
            maxiter: 最大迭代次数
            popsize: 种群大小
            seed: 随机种子
            tol: 收敛容差

        Returns:
            优化结果
        """
        logger.info(f"开始差分进化优化 (strategy={strategy}, maxiter={maxiter}, popsize={popsize})")
        logger.info(f"参数边界: {self.param_bounds}")

        # 验证边界有效性
        for i, (low, high) in enumerate(self.param_bounds):
            if not (np.isfinite(low) and np.isfinite(high) and low < high):
                logger.error(f"边界 {i} 无效: ({low}, {high})")
                raise ValueError(f"Invalid bounds at index {i}: ({low}, {high})")

        # 定义目标函数（包装器，添加额外的错误捕获）
        def objective_wrapper(x):
            try:
                # 检查参数是否在边界内（差分进化偶尔会超出边界）
                for i, (low, high) in enumerate(self.param_bounds):
                    if x[i] < low or x[i] > high:
                        return 1e10  # 返回非常大的代价

                # 调用实际的代价函数
                cost = self.cost_func.combined_cost(x)

                # 验证返回值
                if not np.isfinite(cost):
                    return 1e10

                return cost
            except OSError as e:
                logger.warning(f"OSError in objective: {e}, x={x}")
                return 1e10
            except Exception as e:
                logger.warning(f"Exception in objective: {type(e).__name__}: {e}, x={x}")
                return 1e10

        # 执行优化
        try:
            result = differential_evolution(
                objective_wrapper,
                bounds=self.param_bounds,
                strategy=strategy,
                maxiter=maxiter,
                popsize=popsize,
                seed=seed,
                disp=False,   # 关闭显示输出
                polish=True,  # 启用polish，进行局部精修
                tol=tol,      # 使用传入的收敛容差
                atol=1e-9     # 绝对容差
            )
        except OSError as e:
            logger.error(f"OSError during differential_evolution: {e}")
            raise
        except Exception as e:
            logger.error(f"Exception during differential_evolution: {type(e).__name__}: {e}")
            raise

        # 【增强版】多起点局部精修：在最优解附近进行多次局部优化
        if result.success:
            logger.info("执行多起点局部精修（高精度模式）...")
            best_params = result.x
            best_cost = result.fun

            # 生成10个起点（在最优解附近±15%扰动，扩大搜索范围）
            for i in range(10):
                # 生成扰动参数
                perturbed_params = best_params * (1 + np.random.uniform(-0.15, 0.15, size=len(best_params)))

                # 确保扰动后的参数仍在边界内
                perturbed_params = np.clip(
                    perturbed_params,
                    [b[0] for b in self.param_bounds],
                    [b[1] for b in self.param_bounds]
                )

                # L-BFGS-B局部优化（增加迭代次数）
                try:
                    local_result = minimize(
                        lambda x: self.cost_func.combined_cost(x),
                        perturbed_params,
                        method='L-BFGS-B',
                        bounds=self.param_bounds,
                        options={'maxiter': 1000, 'ftol': 1e-10}  # 提高迭代次数和精度
                    )

                    if local_result.success and local_result.fun < best_cost:
                        best_cost = local_result.fun
                        best_params = local_result.x
                        logger.info(f"  起点 {i+1}: 改进 cost={best_cost:.8f}")
                except Exception as e:
                    logger.debug(f"  起点 {i+1}: 失败 - {str(e)}")
                    continue

            # 更新结果
            result.x = best_params
            result.fun = best_cost
            logger.info(f"多起点精修完成: 最终 cost={best_cost:.8f}")

        opt_result = OptimizationResult(
            parameters=result.x,
            cost=result.fun,
            success=result.success,
            message=result.message,
            n_iterations=result.nit
        )

        logger.info(f"差分进化完成: cost={result.fun:.6f}, success={result.success}")
        logger.info(f"最优参数: {result.x}")

        return opt_result

    def optimize_basin_hopping(self,
                              initial_guess: np.ndarray,
                              n_iter: int = 100,
                              T: float = 1.0) -> OptimizationResult:
        """
        盆地跳跃算法（全局 + 局部优化）

        Args:
            initial_guess: 初始猜测
            n_iter: 迭代次数
            T: 温度参数

        Returns:
            优化结果
        """
        logger.info(f"开始盆地跳跃优化 (n_iter={n_iter}, T={T})")

        def objective(x):
            return self.cost_func.combined_cost(x)

        # 局部优化器
        minimizer_kwargs = {
            'method': 'L-BFGS-B',
            'bounds': self.param_bounds
        }

        # 执行优化
        result = basinhopping(
            objective,
            initial_guess,
            niter=n_iter,
            T=T,
            minimizer_kwargs=minimizer_kwargs,
            disp=True
        )

        opt_result = OptimizationResult(
            parameters=result.x,
            cost=result.fun,
            success=result.success,
            message=result.message,
            n_iterations=result.nit
        )

        logger.info(f"盆地跳跃完成: cost={result.fun:.6f}, success={result.success}")
        logger.info(f"最优参数: {result.x}")

        return opt_result

    def optimize_dual_annealing(self,
                               initial_guess: Optional[np.ndarray] = None,
                               maxiter: int = 1000) -> OptimizationResult:
        """
        双重退火算法（全局优化）

        Args:
            initial_guess: 初始猜测（可选）
            maxiter: 最大迭代次数

        Returns:
            优化结果
        """
        logger.info(f"开始双重退火优化 (maxiter={maxiter})")

        def objective(x):
            return self.cost_func.combined_cost(x)

        # 执行优化
        result = differential_evolution(
            objective,
            bounds=self.param_bounds,
            strategy='best1bin',
            maxiter=maxiter,
            popsize=15,
            seed=42,
            polish=True
        )

        opt_result = OptimizationResult(
            parameters=result.x,
            cost=result.fun,
            success=result.success,
            message=result.message,
            n_iterations=result.nit
        )

        logger.info(f"双重退火完成: cost={result.fun:.6f}, success={result.success}")
        logger.info(f"最优参数: {result.x}")

        return opt_result

    def optimize_multi_method(self,
                             initial_guess: np.ndarray,
                             methods: List[str] = None) -> OptimizationResult:
        """
        多方法优化（尝试多种优化算法）

        Args:
            initial_guess: 初始猜测
            methods: 优化方法列表

        Returns:
            最好的优化结果
        """
        if methods is None:
            methods = ['Nelder-Mead', 'L-BFGS-B', 'Powell', 'TNC']

        logger.info(f"开始多方法优化，尝试方法: {methods}")

        best_result = None
        best_cost = float('inf')

        def objective(x):
            return self.cost_func.combined_cost(x)

        for method in methods:
            try:
                logger.info(f"尝试方法: {method}")

                result = minimize(
                    objective,
                    initial_guess,
                    method=method,
                    bounds=self.param_bounds if method in ['L-BFGS-B', 'TNC', 'SLSQP'] else None,
                    options={'maxiter': 1000}
                )

                logger.info(f"  {method}: cost={result.fun:.6f}, success={result.success}")

                if result.fun < best_cost:
                    best_cost = result.fun
                    best_result = result
                    logger.info(f"  ✓ {method} 是当前最好的方法")

            except Exception as e:
                logger.warning(f"  {method} 失败: {str(e)}")

        opt_result = OptimizationResult(
            parameters=best_result.x,
            cost=best_result.fun,
            success=best_result.success,
            message=f"Best method: {methods}",
            n_iterations=best_result.nit
        )

        logger.info(f"多方法优化完成: 最佳 cost={best_cost:.6f}")
        logger.info(f"最优参数: {best_result.x}")

        return opt_result


def create_randles_circuit_model():
    """
    创建 Randles 电路模型函数

    Returns:
        电路模型函数
    """
    def circuit_model(freqs: np.ndarray, params: np.ndarray) -> np.ndarray:
        """
        Randles 电路模型: Rs + (Rct || CPE) + W

        Args:
            freqs: 频率数组 (Hz)
            params: 参数 [Rs, Rct, CPE_Q, CPE_n, W_sigma]

        Returns:
            阻抗复数数组
        """
        # 确保输入是numpy数组
        freqs = np.asarray(freqs, dtype=np.float64)
        params = np.asarray(params, dtype=np.float64)

        # 检查输入有效性
        if not np.all(np.isfinite(freqs)) or not np.all(np.isfinite(params)):
            return np.ones_like(freqs, dtype=complex) * 1e6

        if np.any(freqs <= 0):
            return np.ones_like(freqs, dtype=complex) * 1e6

        Rs, Rct, CPE_Q, CPE_n, W_sigma = params

        # 角频率
        omega = 2 * np.pi * freqs

        # 防止除以0和无效数学运算
        epsilon = 1e-12

        # 确保参数在合理范围内（使用绝对值防止负数）
        try:
            Rs = max(float(abs(Rs)), epsilon)
            Rct = max(float(abs(Rct)), epsilon)
            CPE_Q = max(float(abs(CPE_Q)), epsilon)
            CPE_n = float(np.clip(abs(CPE_n), 0.1, 1.0))
            W_sigma = max(float(abs(W_sigma)), 0.0)
        except:
            return np.ones_like(freqs, dtype=complex) * 1e6

        # 确保频率不为0
        omega = np.maximum(omega, epsilon)

        # 计算各个阻抗分量
        Z_CPE = np.zeros_like(omega, dtype=complex)
        Z_parallel = np.zeros_like(omega, dtype=complex)
        Z_W = np.zeros_like(omega, dtype=complex)

        # CPE 阻抗 - 使用完全不同的方法避免 [Errno 22]
        try:
            # 避免复数幂运算，使用极坐标形式
            # j*omega = omega * exp(j*pi/2)
            omega_mag = omega
            omega_phase = np.pi / 2

            # 限制 omega_mag 的范围，避免幂运算问题
            omega_mag = np.clip(omega_mag, epsilon, 1e12)

            # 限制 CPE_n 的范围
            CPE_n_safe = np.clip(CPE_n, 0.1, 1.0)

            # (j*omega)^CPE_n = omega^CPE_n * exp(j*CPE_n*pi/2)
            # 使用 np.power 并捕获可能的错误
            try:
                power_mag = np.power(omega_mag, CPE_n_safe)
            except:
                # 如果幂运算失败，使用近似
                power_mag = np.exp(CPE_n_safe * np.log(omega_mag + epsilon))

            power_phase = CPE_n_safe * omega_phase

            # 转换回复数形式
            j_omega_power = power_mag * (np.cos(power_phase) + 1j * np.sin(power_phase))

            # 检查结果有效性
            if not np.all(np.isfinite(j_omega_power)):
                logger.warning(f"j_omega_power 包含非有限值，使用默认值")
                Z_CPE = np.full_like(omega, 1e6 + 0j)
            else:
                # Z_CPE = 1 / (CPE_Q * (j*omega)^CPE_n)
                denominator = CPE_Q * j_omega_power

                # 避免除以0
                abs_denominator = np.abs(denominator)
                denominator = np.where(abs_denominator < epsilon, epsilon + 0j, denominator)
                Z_CPE = 1.0 / denominator
        except Exception as e:
            logger.warning(f"CPE calculation failed: {e}, type={type(e).__name__}")
            Z_CPE = np.full_like(omega, 1e6 + 0j)

        # 并联部分 (Rct || CPE)
        try:
            inv_Rct = 1.0 / Rct
            inv_Z_CPE = 1.0 / Z_CPE

            # 检查是否有除以0
            sum_inv = inv_Rct + inv_Z_CPE
            abs_sum_inv = np.abs(sum_inv)
            sum_inv = np.where(abs_sum_inv < epsilon, epsilon + 0j, sum_inv)

            Z_parallel = 1.0 / sum_inv
        except Exception as e:
            logger.warning(f"Parallel calculation failed: {e}")
            Z_parallel = np.full_like(omega, Rct + 0j)

        # Warburg 阻抗 (简化版)
        # W = sigma * (1-j) / sqrt(omega)
        try:
            sqrt_omega = np.sqrt(omega)
            sqrt_omega = np.where(sqrt_omega < epsilon, epsilon, sqrt_omega)
            Z_W = W_sigma * (1 - 1j) / sqrt_omega
        except Exception as e:
            logger.warning(f"Warburg calculation failed: {e}")
            Z_W = np.zeros_like(omega, dtype=complex)

        # 总阻抗
        Z_total = Rs + Z_parallel + Z_W

        # 最终检查
        if not np.all(np.isfinite(Z_total)):
            logger.warning("Z_total contains non-finite values, returning large impedance")
            return np.ones_like(freqs, dtype=complex) * 1e6

        return Z_total

    return circuit_model


def get_default_bounds() -> List[Tuple[float, float]]:
    """
    获取默认的参数边界（增强版：更宽松的范围）

    Returns:
        参数边界列表 [(min, max), ...]
    """
    return [
        (1e-6, 100.0),     # Rs: 1 μΩ 到 100 Ω（放宽上限）
        (1e-6, 1000.0),    # Rct: 1 μΩ 到 1000 Ω（大幅放宽上限）
        (1e-12, 100.0),    # CPE_Q: 1e-12 到 100 F（放宽范围）
        (0.1, 1.0),        # CPE_n: 0.1 到 1.0（保持不变）
        (0.0, 100.0)       # W_sigma: 0 到 100 Ω·s^-0.5（放宽上限）
    ]


def estimate_bounds_from_data(Z_real: np.ndarray, Z_imag: np.ndarray, freqs: np.ndarray) -> List[Tuple[float, float]]:
    """
    根据实际数据估计参数边界

    Args:
        Z_real: 阻抗实部
        Z_imag: 阻抗虚部
        freqs: 频率数组

    Returns:
        参数边界列表 [(min, max), ...]
    """
    try:
        # 检查输入有效性
        if not np.all(np.isfinite(Z_real)) or not np.all(np.isfinite(Z_imag)) or not np.all(np.isfinite(freqs)):
            logger.warning("数据包含非有限值，使用默认边界")
            return get_default_bounds()

        if len(Z_real) == 0 or len(freqs) == 0:
            logger.warning("数据为空，使用默认边界")
            return get_default_bounds()

        # 计算数据的统计特征
        Z_real_range = Z_real.max() - Z_real.min()
        Z_real_median = np.median(Z_real)
        freq_median = np.median(freqs)
        freq_range = freqs.max() - freqs.min()

        # 确保统计特征有效
        if not np.isfinite(Z_real_range) or not np.isfinite(Z_real_median) or not np.isfinite(freq_median):
            logger.warning("统计特征无效，使用默认边界")
            return get_default_bounds()

        # 动态估计边界（增强版：更宽松的范围）
        # Rs: 使用最小值而非中位数，更宽松的上限
        Rs_min = max(1e-6, abs(Z_real.min()) * 0.5)  # 使用最小值
        Rs_max = max(Rs_min * 10, abs(Z_real.max()) * 5, 100.0)  # 上限提高到100

        # Rct: 基于半圆直径，更宽松的上限
        Rct_est = abs(Z_real_range)
        Rct_min = max(1e-6, Rct_est * 0.1)
        Rct_max = max(Rct_min * 100, Rct_est * 10, 1000.0)  # 上限提高到1000

        # CPE_Q: 更宽的范围
        # CPE_Q ≈ 1/(2*pi*Rct*f)，估计一个合理范围
        if freq_median > 0 and Rct_min > 0:
            CPE_Q_est = 1.0 / (2 * np.pi * Rct_min * freq_median)
        else:
            CPE_Q_est = 0.001

        CPE_Q_min = max(1e-12, abs(CPE_Q_est) * 0.001)  # 从1e-9放宽到1e-12
        CPE_Q_max = min(100.0, abs(CPE_Q_est) * 1000)   # 从10.0提高到100.0

        # CPE_n: 固定范围
        CPE_n_min = 0.1
        CPE_n_max = 1.0

        # W_sigma: 更宽松的上限
        W_sigma_min = 0.0
        W_sigma_max = min(100.0, abs(Z_real_range) * 10)  # 上限提高到100

        bounds = [
            (float(Rs_min), float(Rs_max)),
            (float(Rct_min), float(Rct_max)),
            (float(CPE_Q_min), float(CPE_Q_max)),
            (float(CPE_n_min), float(CPE_n_max)),
            (float(W_sigma_min), float(W_sigma_max))
        ]

        # 验证边界
        for i, (low, high) in enumerate(bounds):
            if not (np.isfinite(low) and np.isfinite(high) and low < high):
                logger.warning(f"边界 {i} 无效 ({low}, {high})，使用默认边界")
                return get_default_bounds()

        logger.info(f"动态参数边界: Rs={bounds[0]}, Rct={bounds[1]}, "
                    f"CPE_Q={bounds[2]}, CPE_n={bounds[3]}, W_sigma={bounds[4]}")

        return bounds

    except Exception as e:
        logger.warning(f"边界估计失败: {e}，使用默认边界")
        return get_default_bounds()


def smart_optimize(freqs: np.ndarray,
                  Z_real: np.ndarray,
                  Z_imag: np.ndarray,
                  initial_guess: Optional[np.ndarray] = None,
                  method: str = 'differential_evolution',
                  use_dynamic_bounds: bool = True) -> OptimizationResult:
    """
    智能优化函数（便捷接口）

    Args:
        freqs: 频率数组
        Z_real: 阻抗实部
        Z_imag: 阻抗虚部
        initial_guess: 初始猜测（可选）
        method: 优化方法 ('differential_evolution', 'basin_hopping', 'multi_method')
        use_dynamic_bounds: 是否使用动态边界（基于数据特征）

    Returns:
        优化结果
    """
    # 创建电路模型
    circuit_model = create_randles_circuit_model()

    # 准备数据
    Z_actual = Z_real - 1j * Z_imag

    # 获取参数边界（优先使用动态边界）
    if use_dynamic_bounds and len(Z_real) > 0:
        param_bounds = estimate_bounds_from_data(Z_real, Z_imag, freqs)
    else:
        param_bounds = get_default_bounds()

    # 创建优化器
    optimizer = EISOptimizer(freqs, Z_actual, circuit_model, param_bounds)

    # 根据方法选择优化算法
    if method == 'differential_evolution':
        # 使用自动估计的初始值或默认值
        # 高精度拟合参数：更多迭代、更大种群、更严格收敛
        return optimizer.optimize_differential_evolution(
            maxiter=5000,    # 增加全局优化迭代次数
            popsize=35,      # 增大种群以提高解空间覆盖
            tol=1e-8         # 更严格的收敛容差
        )

    elif method == 'basin_hopping':
        if initial_guess is None:
            initial_guess = np.array([0.01, 0.1, 0.001, 0.85, 0.01])
        return optimizer.optimize_basin_hopping(initial_guess, n_iter=100)

    elif method == 'multi_method':
        if initial_guess is None:
            initial_guess = np.array([0.01, 0.1, 0.001, 0.85, 0.01])
        return optimizer.optimize_multi_method(initial_guess)

    else:
        raise ValueError(f"未知的优化方法: {method}")


# 导出的符号
__all__ = [
    'EISOptimizer',
    'EISCostFunction',
    'OptimizationResult',
    'create_randles_circuit_model',
    'get_default_bounds',
    'smart_optimize'
]
