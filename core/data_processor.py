# -*- coding: utf-8 -*-
"""
EIS Nyquist图数据处理器
功能：读取CSV数据，使用移动窗格法检测连续下降段
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class EISDataProcessor:
    """EIS数据处理器"""

    # 必需的列名（使用键名）
    REQUIRED_COLUMNS = ['current', 'z_real', 'z_imag', 'frequency']

    # 标准列名映射（向后兼容）
    STANDARD_COLUMN_NAMES = {
        'current': 'DCF输入电流',
        'z_real': 'EIS阻抗实部',
        'z_imag': 'EIS阻抗虚部',
        'frequency': 'EIS频率反馈'
    }

    def __init__(self,
                 window_size: int = 5,
                 threshold: float = 0.0,
                 platform_variance: float = 5.0,
                 min_platform_length: int = 100,
                 platform_drop_threshold: float = 5.0):
        """
        初始化处理器

        Args:
            window_size: 移动窗口大小（已废弃，保留用于兼容）
            threshold: 下降阈值（已废弃，保留用于兼容）
            platform_variance: 平台内允许的最大波动范围 (Hz)
            min_platform_length: 最小平台长度（数据点数）
            platform_drop_threshold: 平台间最小下降阈值 (Hz)
        """
        self.window_size = window_size
        self.threshold = threshold
        self.platform_variance = platform_variance
        self.min_platform_length = min_platform_length
        self.platform_drop_threshold = platform_drop_threshold
        self.data: Optional[pd.DataFrame] = None
        self.segments: List[Dict] = []
        # 新增：工况列支持
        self.condition_columns: List[str] = []

    def load_csv(self, file_path: Path, column_mappings: Dict[str, str] = None) -> bool:
        """
        加载CSV文件，支持列名映射

        Args:
            file_path: CSV文件路径
            column_mappings: 列名映射字典 {标准列名: 实际列名}，可选

        Returns:
            是否加载成功
        """
        try:
            # 第一步：只读取列名来验证必需的列是否存在
            columns_available = False
            used_encoding = None
            df_cols = None

            for encoding in ['utf-8', 'gbk', 'gb2312']:
                try:
                    # 只读取第一行获取列名
                    df_cols = pd.read_csv(file_path, encoding=encoding, nrows=0)
                    # 清理列名（去除前后空格）
                    df_cols.columns = df_cols.columns.str.strip()
                    columns_available = True
                    used_encoding = encoding
                    break
                except:
                    continue

            if not columns_available or df_cols is None:
                raise ValueError("无法读取文件列名")

            # 第二步：确定实际使用的列名
            actual_columns = {}

            for key, standard_name in self.STANDARD_COLUMN_NAMES.items():
                # 优先级：用户映射 > 标准列名
                if column_mappings and key in column_mappings:
                    actual_columns[key] = column_mappings[key]
                elif standard_name in df_cols.columns:
                    actual_columns[key] = standard_name
                else:
                    # 未找到列
                    mapped_name = column_mappings.get(key, "N/A") if column_mappings else "N/A"
                    raise ValueError(f"无法找到列: {standard_name}（用户映射: {mapped_name}）")

            # 第三步：读取数据（包括必需列和工况列）
            cols_to_read = list(actual_columns.values())

            # 如果有工况列，也一并读取
            if self.condition_columns:
                # 验证工况列存在
                for cond_col in self.condition_columns:
                    if cond_col in df_cols.columns:
                        cols_to_read.append(cond_col)

            df = pd.read_csv(
                file_path,
                encoding=used_encoding,
                usecols=cols_to_read
            )

            # 第四步：重命名为标准列名
            rename_map = {v: k for k, v in actual_columns.items()}
            df = df.rename(columns=rename_map)

            # 清理列名（去除前后空格）
            df.columns = df.columns.str.strip()

            # 清洗数据：移除NaN值
            df = df.dropna().reset_index(drop=True)

            if len(df) == 0:
                raise ValueError("数据为空或所有行都包含NaN")

            self.data = df
            return True

        except Exception as e:
            print(f"加载文件失败: {str(e)}")
            return False

    def find_continuous_decreasing_segments(self) -> List[Dict]:
        """
        检测连续小平台逐级下调的模式（扩展支持工况信息）

        算法步骤：
        1. 识别所有平台（频率波动 < platform_variance，长度 >= min_platform_length）
        2. 检测平台间的下降（相邻平台平均频率差 >= platform_drop_threshold）
        3. 将连续的逐级下降平台合并为一个段

        Returns:
            段列表，每个元素包含：
            {
                'start_idx': 起始索引,
                'end_idx': 结束索引,
                'length': 段长度,
                'start_freq': 起始频率,
                'end_freq': 结束频率,
                'avg_current': 平均电流,
                'platforms': 包含的平台列表,
                'condition_values': {工况列名: 工况值},  # 新增
                'condition_key': 工况组合唯一标识        # 新增
            }
        """
        if self.data is None:
            raise ValueError("数据未加载")

        freq_data = self.data['frequency'].values
        n = len(freq_data)

        # 第一步：识别所有候选平台
        platforms = self._detect_platforms(freq_data)

        if len(platforms) < 1:
            return []

        # 第二步：检测逐级下调的平台序列
        platform_sequences = self._find_platform_sequences(platforms)

        # 第三步：将平台序列转换为段格式
        segments = []
        for sequence in platform_sequences:
            if len(sequence) >= 1:  # 至少一个平台
                first_platform = sequence[0]
                last_platform = sequence[-1]

                segment_data = self.data.iloc[first_platform['start_idx']:last_platform['end_idx'] + 1]

                # 提取工况信息
                condition_values = {}
                condition_key = "default"

                try:
                    if self.condition_columns:
                        condition_values = self.extract_condition_values(segment_data)
                        condition_key = self._generate_condition_key(condition_values)
                except:
                    pass

                segments.append({
                    'start_idx': first_platform['start_idx'],
                    'end_idx': last_platform['end_idx'],
                    'length': last_platform['end_idx'] - first_platform['start_idx'] + 1,
                    'start_freq': first_platform['avg_freq'],
                    'end_freq': last_platform['avg_freq'],
                    'freq_drop': first_platform['avg_freq'] - last_platform['avg_freq'],
                    'avg_current': segment_data['current'].mean(),
                    'platforms': sequence,
                    'num_platforms': len(sequence),
                    'condition_values': condition_values,  # 新增
                    'condition_key': condition_key          # 新增
                })

        self.segments = segments
        return segments

    def _detect_platforms(self, freq_data: np.ndarray) -> List[Dict]:
        """
        识别所有平台

        Args:
            freq_data: 频率数据数组

        Returns:
            平台列表，每个平台包含：
            {
                'start_idx': 起始索引,
                'end_idx': 结束索引,
                'length': 长度,
                'avg_freq': 平均频率,
                'min_freq': 最小频率,
                'max_freq': 最大频率,
                'variance': 频率范围
            }
        """
        n = len(freq_data)
        platforms = []
        i = 0

        while i < n:
            # 尝试从当前位置开始找平台
            if i + self.min_platform_length > n:
                break

            # 检查从i开始的min_platform_length个点是否构成平台
            window_end = min(i + self.min_platform_length, n)
            window = freq_data[i:window_end]
            window_var = window.max() - window.min()

            if window_var <= self.platform_variance:
                # 找到了一个候选平台，尝试扩展它
                platform_start = i
                platform_end = window_end - 1

                # 向后扩展平台
                for j in range(window_end, n):
                    extended_window = freq_data[platform_start:j + 1]
                    if extended_window.max() - extended_window.min() <= self.platform_variance:
                        platform_end = j
                    else:
                        break

                # 记录平台
                platform_data = freq_data[platform_start:platform_end + 1]
                platforms.append({
                    'start_idx': platform_start,
                    'end_idx': platform_end,
                    'length': platform_end - platform_start + 1,
                    'avg_freq': platform_data.mean(),
                    'min_freq': platform_data.min(),
                    'max_freq': platform_data.max(),
                    'variance': platform_data.max() - platform_data.min()
                })

                # 跳过这个平台
                i = platform_end + 1
            else:
                i += 1

        return platforms

    def _find_platform_sequences(self, platforms: List[Dict]) -> List[List[Dict]]:
        """
        找出连续小平台逐级下调的序列

        Args:
            platforms: 平台列表

        Returns:
            平台序列列表，每个序列是一个平台的列表
        """
        if len(platforms) == 0:
            return []

        sequences = []
        current_sequence = [platforms[0]]

        for i in range(1, len(platforms)):
            prev_platform = current_sequence[-1]
            curr_platform = platforms[i]

            # 检查是否是逐级下调（当前平台平均频率低于前一个平台）
            freq_drop = prev_platform['avg_freq'] - curr_platform['avg_freq']

            # 检查下降是否足够（至少下降阈值）
            if freq_drop >= self.platform_drop_threshold:
                # 是逐级下调，加入当前序列
                current_sequence.append(curr_platform)
            else:
                # 下降不够，结束当前序列
                if len(current_sequence) >= 1:
                    sequences.append(current_sequence)
                # 开始新序列
                current_sequence = [curr_platform]

        # 添加最后一个序列
        if len(current_sequence) >= 1:
            sequences.append(current_sequence)

        return sequences

    def get_segment_data(self, segment_idx: int) -> Tuple[pd.DataFrame, Dict]:
        """
        获取指定段的数据

        Args:
            segment_idx: 段索引

        Returns:
            (数据DataFrame, 段信息字典)
        """
        if segment_idx >= len(self.segments):
            raise IndexError(f"段索引超出范围: {segment_idx} >= {len(self.segments)}")

        segment_info = self.segments[segment_idx]
        segment_data = self.data.iloc[segment_info['start_idx']:segment_info['end_idx'] + 1].copy()

        return segment_data, segment_info

    def get_platforms_data(self, segment_idx: int) -> List[Tuple[pd.DataFrame, Dict]]:
        """
        获取指定段的所有平台数据

        Args:
            segment_idx: 段索引

        Returns:
            平台数据列表，每个元素为 (平台DataFrame, 平台信息字典)
        """
        if segment_idx >= len(self.segments):
            raise IndexError(f"段索引超出范围: {segment_idx} >= {len(self.segments)}")

        segment_info = self.segments[segment_idx]
        platforms = segment_info.get('platforms', [])

        platforms_data = []
        for platform in platforms:
            # 提取平台数据
            platform_df = self.data.iloc[platform['start_idx']:platform['end_idx'] + 1].copy()
            platforms_data.append((platform_df, platform))

        return platforms_data

    def get_all_platforms_averaged_data(self) -> pd.DataFrame:
        """
        获取所有段的所有平台平均值数据（用于导出）

        Returns:
            包含所有平台平均值的DataFrame，使用中文列名
        """
        all_data = []

        # 列名映射（英文 -> 中文）
        column_name_map = {
            'current': '电流 (A)',
            'z_real': '阻抗实部 (Ω)',
            'z_imag': '阻抗虚部 (Ω)',
            'frequency': '频率 (Hz)'
        }

        for seg_idx, seg_info in enumerate(self.segments):
            platforms = seg_info.get('platforms', [])

            for plat_idx, platform in enumerate(platforms):
                # 提取平台数据
                platform_df = self.data.iloc[platform['start_idx']:platform['end_idx'] + 1].copy()

                # 计算所有列的平均值
                avg_data = {
                    '段编号': seg_idx + 1,
                    '平台编号': plat_idx + 1,
                    '数据点数': len(platform_df)
                }

                # 对每列计算平均值
                for col in platform_df.columns:
                    if col in column_name_map:
                        # 使用中文列名
                        avg_data[column_name_map[col]] = platform_df[col].mean()
                    else:
                        # 工况列直接使用原列名
                        avg_data[col] = platform_df[col].mean()

                # 添加平台统计信息
                avg_data['平台平均频率 (Hz)'] = platform['avg_freq']
                avg_data['平台波动范围 (Hz)'] = platform['variance']

                all_data.append(avg_data)

        # 转换为DataFrame
        if all_data:
            df = pd.DataFrame(all_data)
            # 调整列顺序：段编号、平台编号、数据点数、测量数据、工况数据、平台统计
            primary_cols = ['段编号', '平台编号', '数据点数']
            measurement_cols = ['电流 (A)', '阻抗实部 (Ω)', '阻抗虚部 (Ω)', '频率 (Hz)']
            platform_stats_cols = ['平台平均频率 (Hz)', '平台波动范围 (Hz)']

            # 找出工况列（不在上述列中的列）
            condition_cols = [col for col in df.columns if col not in primary_cols + measurement_cols + platform_stats_cols]

            # 组合列顺序
            column_order = primary_cols + measurement_cols + condition_cols + platform_stats_cols

            # 只保留存在的列
            column_order = [col for col in column_order if col in df.columns]

            return df[column_order]
        else:
            return pd.DataFrame()

    def get_segment_platforms_averaged_data(self, segment_idx: int) -> pd.DataFrame:
        """
        获取指定段的所有平台平均值数据（用于导出）

        Args:
            segment_idx: 段索引

        Returns:
            包含该段所有平台平均值的DataFrame，使用中文列名
        """
        if segment_idx >= len(self.segments):
            raise IndexError(f"段索引超出范围: {segment_idx} >= {len(self.segments)}")

        seg_info = self.segments[segment_idx]
        platforms = seg_info.get('platforms', [])

        # 列名映射（英文 -> 中文）
        column_name_map = {
            'current': '电流 (A)',
            'z_real': '阻抗实部 (Ω)',
            'z_imag': '阻抗虚部 (Ω)',
            'frequency': '频率 (Hz)'
        }

        all_data = []

        for plat_idx, platform in enumerate(platforms):
            # 提取平台数据
            platform_df = self.data.iloc[platform['start_idx']:platform['end_idx'] + 1].copy()

            # 计算所有列的平均值
            avg_data = {
                '段编号': segment_idx + 1,
                '平台编号': plat_idx + 1,
                '数据点数': len(platform_df)
            }

            # 对每列计算平均值
            for col in platform_df.columns:
                if col in column_name_map:
                    avg_data[column_name_map[col]] = platform_df[col].mean()
                else:
                    avg_data[col] = platform_df[col].mean()

            # 添加平台统计信息
            avg_data['平台平均频率 (Hz)'] = platform['avg_freq']
            avg_data['平台波动范围 (Hz)'] = platform['variance']

            all_data.append(avg_data)

        # 转换为DataFrame
        if all_data:
            df = pd.DataFrame(all_data)
            # 调整列顺序
            primary_cols = ['段编号', '平台编号', '数据点数']
            measurement_cols = ['电流 (A)', '阻抗实部 (Ω)', '阻抗虚部 (Ω)', '频率 (Hz)']
            platform_stats_cols = ['平台平均频率 (Hz)', '平台波动范围 (Hz)']

            condition_cols = [col for col in df.columns if col not in primary_cols + measurement_cols + platform_stats_cols]
            column_order = primary_cols + measurement_cols + condition_cols + platform_stats_cols
            column_order = [col for col in column_order if col in df.columns]

            return df[column_order]
        else:
            return pd.DataFrame()

    def get_all_platforms_data(self) -> pd.DataFrame:
        """
        获取所有段的所有平台数据（用于导出）

        Returns:
            包含所有平台数据的DataFrame，带有段和平台标识
        """
        all_data = []

        for seg_idx, seg_info in enumerate(self.segments):
            platforms = seg_info.get('platforms', [])

            for plat_idx, platform in enumerate(platforms):
                # 提取平台数据
                platform_df = self.data.iloc[platform['start_idx']:platform['end_idx'] + 1].copy()

                # 添加标识列
                platform_df = platform_df.copy()
                platform_df['段编号'] = seg_idx + 1
                platform_df['平台编号'] = plat_idx + 1
                platform_df['平台平均频率'] = platform['avg_freq']
                platform_df['平台波动'] = platform['variance']

                # 添加工况信息（如果存在）
                if 'condition_values' in seg_info and seg_info['condition_values']:
                    for col, value in seg_info['condition_values'].items():
                        platform_df[f'工况_{col}'] = value

                all_data.append(platform_df)

        # 合并所有数据
        if all_data:
            return pd.concat(all_data, ignore_index=True)
        else:
            return pd.DataFrame()

    def get_nyquist_data(self, segment_idx: int) -> Dict[str, np.ndarray]:
        """
        获取Nyquist图所需的数据

        Args:
            segment_idx: 段索引

        Returns:
            {
                'z_real': EIS阻抗实部,
                'z_imag': EIS阻抗虚部 * -1,
                'frequency': EIS频率反馈
            }
        """
        segment_data, _ = self.get_segment_data(segment_idx)

        return {
            'z_real': segment_data['z_real'].values,
            'z_imag': segment_data['z_imag'].values * -1,  # 虚部取负
            'frequency': segment_data['frequency'].values
        }

    def get_platform_averaged_nyquist_data(self, segment_idx: int) -> Dict[str, np.ndarray]:
        """
        获取平台平均后的 Nyquist 图所需数据

        对每个检测到的平台内的阻抗数据求平均值，返回平均后的数据点

        Args:
            segment_idx: 段索引

        Returns:
            {
                'z_real': EIS阻抗实部（平台平均）,
                'z_imag': EIS阻抗虚部 * -1（平台平均）,
                'frequency': EIS频率反馈（平台平均频率）
            }
        """
        segment_data, segment_info = self.get_segment_data(segment_idx)
        platforms = segment_info.get('platforms', [])

        if not platforms:
            # 如果没有平台信息，返回原始数据
            return self.get_nyquist_data(segment_idx)

        # 对每个平台分别计算平均值
        averaged_z_real = []
        averaged_z_imag = []
        averaged_freq = []

        for platform in platforms:
            start_idx = platform['start_idx'] - segment_info['start_idx']
            end_idx = platform['end_idx'] - segment_info['start_idx'] + 1

            # 提取平台数据
            platform_data = segment_data.iloc[start_idx:end_idx]

            # 计算平均值
            avg_z_real = platform_data['z_real'].mean()
            avg_z_imag = platform_data['z_imag'].mean()
            avg_freq = platform['avg_freq']  # 使用已计算的平均频率

            averaged_z_real.append(avg_z_real)
            averaged_z_imag.append(avg_z_imag)
            averaged_freq.append(avg_freq)

        return {
            'z_real': np.array(averaged_z_real),
            'z_imag': np.array(averaged_z_imag) * -1,  # 虚部取负
            'frequency': np.array(averaged_freq)
        }

    def detect_condition_columns(self, df: pd.DataFrame, config: Dict = None) -> List[str]:
        """
        自动检测工况列

        Args:
            df: 数据DataFrame（包含所有列）
            config: 配置字典（包含工况关键词）

        Returns:
            检测到的工况列名列表
        """
        if config is None:
            config = {}

        keywords_config = config.get('condition_columns', {}).get('keywords', {})
        condition_cols = []

        for col in df.columns:
            # 跳过标准EIS列
            if col in self.REQUIRED_COLUMNS:
                continue

            # 检查是否匹配关键词
            for condition_type, keywords in keywords_config.items():
                if any(keyword.lower() in col.lower() for keyword in keywords):
                    condition_cols.append(col)
                    break

        self.condition_columns = condition_cols
        return condition_cols

    def extract_condition_values(self, segment_data: pd.DataFrame) -> Dict[str, float]:
        """
        提取段的工况值（计算平均值）

        Args:
            segment_data: 段数据

        Returns:
            工况值字典 {列名: 平均值}
        """
        condition_values = {}

        for col in self.condition_columns:
            if col in segment_data.columns:
                # 计算平均值
                values = segment_data[col].dropna()
                if len(values) > 0:
                    condition_values[col] = values.mean()  # 计算平均值
                else:
                    condition_values[col] = None

        return condition_values

    def _generate_condition_key(self, condition_values: Dict[str, float]) -> str:
        """
        生成工况组合的唯一标识

        Args:
            condition_values: 工况值字典

        Returns:
            工况组合标识字符串
        """
        if not condition_values:
            return "default"

        # 将工况值排序后拼接成字符串
        items = sorted(condition_values.items())
        key_parts = [f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}"
                     for k, v in items]
        return "|".join(key_parts)

    def get_detection_summary(self) -> pd.DataFrame:
        """
        获取检测结果的摘要

        Returns:
            摘要DataFrame
        """
        if not self.segments:
            return pd.DataFrame()

        summary_data = []
        for i, seg in enumerate(self.segments):
            row = {
                '段编号': i + 1,
                '起始索引': seg['start_idx'],
                '结束索引': seg['end_idx'],
                '数据点数': seg['length'],
                '平台数量': seg['num_platforms'],
                '起始频率 (Hz)': seg['start_freq'],
                '结束频率 (Hz)': seg['end_freq'],
                '频率下降 (Hz)': seg['freq_drop'],
                '平均电流 (A)': seg['avg_current']
            }

            # 添加工况列的平均值
            if self.condition_columns:
                for col in self.condition_columns:
                    if col in seg.get('condition_values', {}):
                        value = seg['condition_values'][col]
                        if value is not None:
                            row[f'平均{col}'] = f"{value:.4f}" if isinstance(value, float) else value

            summary_data.append(row)

        return pd.DataFrame(summary_data)

    def get_raw_data(self) -> pd.DataFrame:
        """
        获取原始数据

        Returns:
            原始数据DataFrame
        """
        return self.data.copy() if self.data is not None else pd.DataFrame()

    def get_segment_labels(self) -> List[int]:
        """
        获取每个数据点所属的段编号（用于可视化）

        Returns:
            段编号列表，0表示不属于任何段
        """
        labels = np.zeros(len(self.data), dtype=int)

        for i, seg in enumerate(self.segments):
            labels[seg['start_idx']:seg['end_idx'] + 1] = i + 1

        return labels.tolist()


class EISDataValidator:
    """EIS数据验证器"""

    @staticmethod
    def validate_columns(df: pd.DataFrame) -> Tuple[bool, List[str]]:
        """
        验证数据列

        Args:
            df: 数据DataFrame

        Returns:
            (是否有效, 缺失列列表)
        """
        missing_cols = [col for col in EISDataProcessor.REQUIRED_COLUMNS if col not in df.columns]
        return len(missing_cols) == 0, missing_cols

    @staticmethod
    def get_data_statistics(df: pd.DataFrame) -> Dict:
        """
        获取数据统计信息

        Args:
            df: 数据DataFrame

        Returns:
            统计信息字典
        """
        stats = {}

        for col in EISDataProcessor.REQUIRED_COLUMNS:
            if col in df.columns:
                col_data = df[col].dropna()
                stats[col] = {
                    'count': len(col_data),
                    'mean': col_data.mean() if len(col_data) > 0 else np.nan,
                    'std': col_data.std() if len(col_data) > 0 else np.nan,
                    'min': col_data.min() if len(col_data) > 0 else np.nan,
                    'max': col_data.max() if len(col_data) > 0 else np.nan
                }

        return stats
