# -*- coding: utf-8 -*-
"""
基于神经网络的EIS拟合器
使用神经网络学习EIS数据到Randles电路参数的映射关系
"""

import numpy as np
import logging
from pathlib import Path
from typing import Dict, Tuple, List, Optional
from dataclasses import dataclass

# 尝试导入 torch，如果不可用则设置为 None
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None
    nn = None
    optim = None

logger = logging.getLogger(__name__)


@dataclass
class NeuralFitterConfig:
    """神经网络拟合器配置"""
    # 网络架构
    input_size: int = 200  # 输入特征数量（降采样后的频率点）
    hidden_sizes: List[int] = None  # 隐藏层大小
    output_size: int = 5  # 输出参数数量 [Rs, Rct, CPE_Q, CPE_n, W_sigma]

    # 训练参数
    learning_rate: float = 0.001
    batch_size: int = 64
    epochs: int = 1000
    early_stopping_patience: int = 50

    # 数据增强
    n_samples: int = 50000  # 训练样本数量
    freq_range: Tuple[float, float] = (0.01, 100000)  # 频率范围 (Hz)

    def __post_init__(self):
        if self.hidden_sizes is None:
            self.hidden_sizes = [256, 128, 64, 32]


class EISDataGenerator:
    """EIS训练数据生成器"""

    def __init__(self, config: NeuralFitterConfig):
        self.config = config
        self.freqs = None
        self.param_bounds = {
            'Rs': (1e-6, 10.0),
            'Rct': (1e-6, 100.0),
            'CPE_Q': (1e-9, 10.0),
            'CPE_n': (0.1, 1.0),
            'W_sigma': (0.0, 10.0)
        }

    def generate_frequency_points(self, n_points: int = None) -> np.ndarray:
        """生成对数分布的频率点"""
        if n_points is None:
            n_points = self.config.input_size

        log_freqs = np.linspace(
            np.log10(self.config.freq_range[0]),
            np.log10(self.config.freq_range[1]),
            n_points
        )
        return 10 ** log_freqs

    def randles_circuit(self, freqs: np.ndarray, params: np.ndarray) -> np.ndarray:
        """
        Randles电路模型

        Args:
            freqs: 频率数组
            params: [Rs, Rct, CPE_Q, CPE_n, W_sigma]

        Returns:
            阻抗复数数组
        """
        Rs, Rct, CPE_Q, CPE_n, W_sigma = params

        # 角频率
        omega = 2 * np.pi * freqs

        # CPE阻抗（使用极坐标形式避免复数幂运算问题）
        omega_mag = omega
        omega_phase = np.pi / 2
        power_mag = omega_mag ** CPE_n
        power_phase = CPE_n * omega_phase
        j_omega_power = power_mag * (np.cos(power_phase) + 1j * np.sin(power_phase))

        Z_CPE = 1.0 / (CPE_Q * j_omega_power + 1e-12)

        # 并联部分
        Z_parallel = 1.0 / (1.0/Rct + 1.0/Z_CPE)

        # Warburg阻抗
        Z_W = W_sigma * (1 - 1j) / np.sqrt(omega + 1e-12)

        # 总阻抗
        Z_total = Rs + Z_parallel + Z_W

        return Z_total

    def generate_random_params(self, n_samples: int) -> np.ndarray:
        """生成随机参数"""
        params = np.zeros((n_samples, 5))

        # 在对数空间采样参数
        params[:, 0] = np.random.uniform(
            np.log10(self.param_bounds['Rs'][0] + 1e-12),
            np.log10(self.param_bounds['Rs'][1]),
            n_samples
        )
        params[:, 0] = 10 ** params[:, 0]

        params[:, 1] = np.random.uniform(
            np.log10(self.param_bounds['Rct'][0] + 1e-12),
            np.log10(self.param_bounds['Rct'][1]),
            n_samples
        )
        params[:, 1] = 10 ** params[:, 1]

        params[:, 2] = np.random.uniform(
            np.log10(self.param_bounds['CPE_Q'][0] + 1e-12),
            np.log10(self.param_bounds['CPE_Q'][1]),
            n_samples
        )
        params[:, 2] = 10 ** params[:, 2]

        params[:, 3] = np.random.uniform(
            self.param_bounds['CPE_n'][0],
            self.param_bounds['CPE_n'][1],
            n_samples
        )

        params[:, 4] = np.random.uniform(
            self.param_bounds['W_sigma'][0],
            self.param_bounds['W_sigma'][1],
            n_samples
        )

        return params

    def generate_dataset(self, n_samples: int = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        生成训练数据集

        Returns:
            (features, labels)
            features: (n_samples, input_size * 2) - 阻抗实部和虚部
            labels: (n_samples, 5) - 电路参数
        """
        if n_samples is None:
            n_samples = self.config.n_samples

        logger.info(f"生成 {n_samples} 个训练样本...")

        # 生成频率点
        freqs = self.generate_frequency_points()

        # 生成随机参数
        params = self.generate_random_params(n_samples)

        # 计算对应的阻抗
        features = np.zeros((n_samples, self.config.input_size * 2))

        for i in range(n_samples):
            Z = self.randles_circuit(freqs, params[i])
            features[i, :self.config.input_size] = Z.real
            features[i, self.config.input_size:] = Z.imag

            if (i + 1) % 10000 == 0:
                logger.info(f"  生成进度: {i + 1}/{n_samples}")

        logger.info(f"数据生成完成: features shape={features.shape}, labels shape={params.shape}")

        return features, params


# 【修复】只在PyTorch可用时定义神经网络相关类
if TORCH_AVAILABLE:
    class EISNeuralNetwork(nn.Module):
        """EIS神经网络模型"""

        def __init__(self, config: NeuralFitterConfig):
            super(EISNeuralNetwork, self).__init__()
            self.config = config

            # 构建全连接网络
            layers = []
            input_size = config.input_size * 2  # 实部 + 虚部

            # 输入层到第一个隐藏层
            layers.append(nn.Linear(input_size, config.hidden_sizes[0]))
            layers.append(nn.BatchNorm1d(config.hidden_sizes[0]))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.2))

            # 隐藏层
            for i in range(len(config.hidden_sizes) - 1):
                layers.append(nn.Linear(config.hidden_sizes[i], config.hidden_sizes[i + 1]))
                layers.append(nn.BatchNorm1d(config.hidden_sizes[i + 1]))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(0.2))

            # 输出层
            layers.append(nn.Linear(config.hidden_sizes[-1], config.output_size))

            self.network = nn.Sequential(*layers)

        def forward(self, x):
            return self.network(x)


    class NeuralEISFitter:
        """基于神经网络的EIS拟合器"""

        def __init__(self, config: NeuralFitterConfig = None):
            if not TORCH_AVAILABLE:
                raise ImportError(
                    "PyTorch 未安装。神经网络功能需要 PyTorch。\n"
                    "请运行: pip install torch\n"
                    "或者使用其他拟合方法（smart、impedance、auto）"
                )
            self.config = config or NeuralFitterConfig()
            self.model = None
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.freqs = None

            # 参数名称
            self.param_names = ['Rs', 'Rct', 'CPE_Q', 'CPE_n', 'W_sigma']

        def prepare_model(self):
            """准备模型"""
            if not TORCH_AVAILABLE:
                raise ImportError("PyTorch 未安装，无法使用神经网络功能")
            self.model = EISNeuralNetwork(self.config).to(self.device)
            logger.info(f"模型已创建，设备: {self.device}")

        def generate_training_data(self, n_samples: int = None) -> Tuple[np.ndarray, np.ndarray]:
            """生成训练数据"""
            generator = EISDataGenerator(self.config)
            self.freqs = generator.generate_frequency_points()

            features, labels = generator.generate_dataset(n_samples)
            return features, labels

        def train(self, features: np.ndarray, labels: np.ndarray,
                  val_split: float = 0.2):
            """
            训练神经网络

            Args:
                features: (n_samples, input_size * 2) 特征数组
                labels: (n_samples, 5) 参数数组
                val_split: 验证集比例
            """
            if self.model is None:
                self.prepare_model()

            # 划分训练集和验证集
            n_samples = len(features)
            n_val = int(n_samples * val_split)
            n_train = n_samples - n_val

            # 随机打乱
            indices = np.random.permutation(n_samples)
            train_indices = indices[:n_train]
            val_indices = indices[n_train:]

            X_train = torch.FloatTensor(features[train_indices]).to(self.device)
            y_train = torch.FloatTensor(labels[train_indices]).to(self.device)
            X_val = torch.FloatTensor(features[val_indices]).to(self.device)
            y_val = torch.FloatTensor(labels[val_indices]).to(self.device)

            logger.info(f"训练集: {n_train} 样本, 验证集: {n_val} 样本")

            # 损失函数和优化器
            criterion = nn.MSELoss()
            optimizer = optim.Adam(self.model.parameters(), lr=self.config.learning_rate)
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='min', factor=0.5, patience=10, verbose=True
            )

            # 训练循环
            best_val_loss = float('inf')
            patience_counter = 0
            train_losses = []
            val_losses = []

            for epoch in range(self.config.epochs):
                # 训练模式
                self.model.train()
                optimizer.zero_grad()

                outputs = self.model(X_train)
                loss = criterion(outputs, y_train)
                loss.backward()
                optimizer.step()

                train_loss = loss.item()

                # 验证模式
                self.model.eval()
                with torch.no_grad():
                    val_outputs = self.model(X_val)
                    val_loss = criterion(val_outputs, y_val).item()

                train_losses.append(train_loss)
                val_losses.append(val_loss)

                # 学习率调度
                scheduler.step(val_loss)

                # 早停检查
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    # 保存最佳模型
                    torch.save(self.model.state_dict(), 'best_model.pth')
                else:
                    patience_counter += 1

                if (epoch + 1) % 10 == 0:
                    logger.info(f"Epoch [{epoch + 1}/{self.config.epochs}], "
                               f"Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}, "
                               f"Best: {best_val_loss:.6f}")

                # 早停
                if patience_counter >= self.config.early_stopping_patience:
                    logger.info(f"Early stopping at epoch {epoch + 1}")
                    break

            # 加载最佳模型
            self.model.load_state_dict(torch.load('best_model.pth'))
            logger.info(f"训练完成！最佳验证损失: {best_val_loss:.6f}")

        def predict(self, Z_real: np.ndarray, Z_imag: np.ndarray,
                    freqs: np.ndarray = None) -> np.ndarray:
            """
            预测电路参数

            Args:
                Z_real: 阻抗实部
                Z_imag: 阻抗虚部
                freqs: 频率数组（如果提供，会重采样到训练时的频率点）

            Returns:
                参数数组 [Rs, Rct, CPE_Q, CPE_n, W_sigma]
            """
            if self.model is None:
                raise ValueError("模型未训练，请先调用 train() 或 load_model()")

            # 重采样到训练时的频率点
            if freqs is not None and self.freqs is not None:
                # 使用插值将数据重采样到训练时的频率点
                from scipy import interpolate

                log_freqs_input = np.log10(freqs)
                log_freqs_target = np.log10(self.freqs)

                # 对实部和虚部分别插值
                interp_real = interpolate.interp1d(
                    log_freqs_input, Z_real,
                    kind='linear',
                    bounds_error=False,
                    fill_value='extrapolate'
                )
                interp_imag = interpolate.interp1d(
                    log_freqs_input, Z_imag,
                    kind='linear',
                    bounds_error=False,
                    fill_value='extrapolate'
                )

                Z_real_resampled = interp_real(log_freqs_target)
                Z_imag_resampled = interp_imag(log_freqs_target)

                # 构建特征
                features = np.concatenate([Z_real_resampled, Z_imag_resampled])
            else:
                # 直接使用输入数据
                features = np.concatenate([Z_real, Z_imag])

            # 预测
            self.model.eval()
            with torch.no_grad():
                features_tensor = torch.FloatTensor(features).unsqueeze(0).to(self.device)
                params_tensor = self.model(features_tensor)
                params = params_tensor.cpu().numpy()[0]

            # 确保参数在合理范围内
            params[0] = np.clip(params[0], *self.config.param_bounds['Rs'] if hasattr(self.config, 'param_bounds') else (1e-6, 10.0))
            params[1] = np.clip(params[1], 1e-6, 100.0)
            params[2] = np.clip(params[2], 1e-9, 10.0)
            params[3] = np.clip(params[3], 0.1, 1.0)
            params[4] = np.clip(params[4], 0.0, 10.0)

            return params

    def save_model(self, filepath: str = 'neural_fitter_model.pth'):
        """保存模型"""
        if self.model is None:
            raise ValueError("没有模型可保存")

        model_data = {
            'model_state_dict': self.model.state_dict(),
            'config': self.config,
            'freqs': self.freqs
        }
        torch.save(model_data, filepath)
        logger.info(f"模型已保存到: {filepath}")

    def load_model(self, filepath: str = 'neural_fitter_model.pth'):
        """加载模型"""
        if not Path(filepath).exists():
            raise FileNotFoundError(f"模型文件不存在: {filepath}")

        model_data = torch.load(filepath, map_location=self.device)
        self.config = model_data['config']
        self.freqs = model_data['freqs']

        self.prepare_model()
        self.model.load_state_dict(model_data['model_state_dict'])
        self.model.eval()

        logger.info(f"模型已从 {filepath} 加载")


# 【修复】当PyTorch不可用时，定义占位类
else:
    # 占位类，当PyTorch不可用时使用
    class EISNeuralNetwork:
        """EIS神经网络模型（PyTorch不可用时的占位类）"""
        def __init__(self, config):
            raise ImportError("PyTorch 未安装，无法使用神经网络功能")

    class NeuralEISFitter:
        """基于神经网络的EIS拟合器（PyTorch不可用时的占位类）"""

        def __init__(self, config=None):
            raise ImportError(
                "PyTorch 未安装。神经网络功能需要 PyTorch。\n"
                "请运行: pip install torch\n"
                "或者系统会自动使用其他拟合方法。"
            )


# 便捷函数
def create_and_train_model(n_samples: int = 50000, save_path: str = 'neural_fitter_model.pth'):
    """
    创建并训练神经网络模型

    Args:
        n_samples: 训练样本数量
        save_path: 模型保存路径

    Returns:
        NeuralEISFitter: 训练好的拟合器
    """
    if not TORCH_AVAILABLE:
        raise ImportError(
            "PyTorch 未安装，无法训练神经网络模型。\n"
            "请先安装 PyTorch: pip install torch"
        )

    config = NeuralFitterConfig()
    fitter = NeuralEISFitter(config)

    # 生成训练数据
    logger.info("开始生成训练数据...")
    features, labels = fitter.generate_training_data(n_samples)

    # 训练模型
    logger.info("开始训练神经网络...")
    fitter.train(features, labels)

    # 保存模型
    fitter.save_model(save_path)

    return fitter


def load_trained_model(model_path: str = 'neural_fitter_model.pth') -> NeuralEISFitter:
    """
    加载已训练的模型

    Args:
        model_path: 模型文件路径

    Returns:
        NeuralEISFitter: 加载的拟合器
    """
    if not TORCH_AVAILABLE:
        raise ImportError(
            "PyTorch 未安装，无法加载神经网络模型。\n"
            "请先安装 PyTorch: pip install torch\n"
            "或者系统会自动使用其他拟合方法。"
        )

    fitter = NeuralEISFitter()
    fitter.load_model(model_path)
    return fitter


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)

    # 创建并训练模型
    fitter = create_and_train_model(n_samples=50000)

    # 测试预测
    logger.info("\n测试预测...")
    test_freqs = np.logspace(-2, 5, 200)
    test_params = np.array([0.05, 2.0, 0.001, 0.85, 0.5])

    generator = EISDataGenerator(NeuralFitterConfig())
    test_Z = generator.randles_circuit(test_freqs, test_params)

    predicted_params = fitter.predict(test_Z.real, test_Z.imag, test_freqs)

    logger.info(f"真实参数: {test_params}")
    logger.info(f"预测参数: {predicted_params}")
    logger.info(f"相对误差: {np.abs((predicted_params - test_params) / test_params)}")
