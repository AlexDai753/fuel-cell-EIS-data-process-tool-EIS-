# -*- coding: utf-8 -*-
"""
EIS 拟合结果可视化辅助工具
功能：绘制 Nyquist 图、拟合曲线对比、参数趋势图等
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)


class FittingVisualizer:
    """拟合结果可视化辅助类"""

    @staticmethod
    def plot_nyquist_with_fit(original_data: Dict,
                             fitted_data: Dict,
                             title: Optional[str] = None,
                             show_residua: bool = False,
                             averaged_data: Optional[Dict] = None) -> go.Figure:
        """
        绘制 Nyquist 图及拟合曲线

        Args:
            original_data: 原始数据字典，包含 'z_real', 'z_imag', 'frequency'
            fitted_data: 拟合数据字典，包含 'z_real', 'z_imag', 'frequency'
            title: 图表标题
            show_residua: 是否显示残差图
            averaged_data: 平台平均后的数据字典（如果提供，将优先显示）

        Returns:
            go.Figure: Plotly 图表对象
        """
        if show_residua:
            # 创建带残差的子图
            fig = make_subplots(
                rows=2, cols=1,
                row_heights=[0.7, 0.3],
                subplot_titles=('Nyquist 图', '残差图'),
                vertical_spacing=0.15
            )
        else:
            fig = go.Figure()

        # 选择显示的数据（优先显示平均后的数据）
        display_data = averaged_data if averaged_data is not None else original_data
        data_label = "平台平均数据" if averaged_data is not None else "原始数据"
        data_opacity = 0.8 if averaged_data is not None else 0.6

        # 1. 绘制实际数据（平均后或原始）- 虚部取负值（Nyquist 标准格式）
        fig.add_trace(go.Scatter(
            x=display_data['z_real'],
            y=-display_data['z_imag'],  # 虚部取负值（Nyquist 标准）
            mode='markers',
            name=data_label,
            marker=dict(
                size=8,
                color=display_data.get('frequency', range(len(display_data['z_real']))),
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title='频率 (Hz)'),
                opacity=data_opacity
            ),
            text=[f"{f:.2f} Hz" for f in display_data.get('frequency', range(len(display_data['z_real'])))],
            hovertemplate='实部: %{x:.4f} Ω<br>虚部: %{y:.4f} Ω<br>频率: %{text}<extra></extra>'
        ))

        # 2. 绘制拟合曲线（连续线）- 虚部取负值（Nyquist 标准格式）
        fig.add_trace(go.Scatter(
            x=fitted_data['z_real'],
            y=-fitted_data['z_imag'],  # 拟合曲线虚部取负值（与原始数据保持一致）
            mode='lines',
            name='拟合曲线',
            line=dict(color='red', width=3),
            hovertemplate='实部: %{x:.4f} Ω<br>虚部: %{y:.4f} Ω<extra></extra>'
        ))

        # 3. 如果显示残差
        if show_residua:
            # 计算残差（需要在相同频率点上）
            # 这里简化处理，使用实部和虚部的残差
            freq_orig = original_data.get('frequency', [])
            freq_fit = fitted_data.get('frequency', [])

            if len(freq_orig) > 0 and len(freq_fit) > 0:
                # 使用插值找到对应频率的拟合值
                from scipy import interpolate

                # 对实部和虚部分别插值
                f_real_interp = interpolate.interp1d(
                    np.log10(freq_fit), fitted_data['z_real'],
                    kind='linear', fill_value='extrapolate'
                )
                f_imag_interp = interpolate.interp1d(
                    np.log10(freq_fit), fitted_data['z_imag'],
                    kind='linear', fill_value='extrapolate'
                )

                z_real_fit_at_orig = f_real_interp(np.log10(freq_orig))
                z_imag_fit_at_orig = f_imag_interp(np.log10(freq_orig))

                # 计算残差模
                residual_real = original_data['z_real'] - z_real_fit_at_orig
                residual_imag = original_data['z_imag'] - z_imag_fit_at_orig
                residual_mag = np.sqrt(residual_real**2 + residual_imag**2)

                # 绘制残差
                fig.add_trace(
                    go.Scatter(
                        x=freq_orig,
                        y=residual_mag * 1000,  # 转换为 mΩ
                        mode='markers+lines',
                        name='残差',
                        marker=dict(size=6, color='orange'),
                        line=dict(color='orange', width=1),
                        hovertemplate='频率: %{x:.2f} Hz<br>残差: %{y:.4f} mΩ<extra></extra>'
                    ),
                    row=2, col=1
                )

                fig.update_xaxes(title_text="频率 (Hz)", row=2, col=1)
                fig.update_yaxes(title_text="残差 (mΩ)", row=2, col=1)

        # 4. 更新布局
        if title:
            title_text = title
        else:
            title_text = "Nyquist 图及拟合曲线"

        fig.update_layout(
            title=dict(
                text=title_text,
                font=dict(size=14)
            ),
            xaxis_title="EIS阻抗实部 (Ω)",
            yaxis_title="EIS阻抗虚部 * -1 (Ω)",
            template='plotly_white',
            height=800 if show_residua else 500,
            hovermode='closest',
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1
            )
        )

        # 确保比例相等（Nyquist 图要求）
        fig.update_yaxes(
            scaleanchor="x",
            scaleratio=1
        )

        return fig

    @staticmethod
    def plot_parameter_trends(df: pd.DataFrame,
                             params_to_plot: Optional[List[str]] = None,
                             x_axis: str = 'current') -> go.Figure:
        """
        绘制参数趋势图

        Args:
            df: 参数 DataFrame（由 results_to_dataframe 生成）
            params_to_plot: 要绘制的参数列表（默认：Rs, Rct, CPE_Q）
            x_axis: X轴列名（默认：'current'，可以是工况列名）

        Returns:
            go.Figure: Plotly 图表对象
        """
        if params_to_plot is None:
            params_to_plot = ['Rs', 'Rct', 'CPE_Q']

        # 验证x轴列存在
        if x_axis not in df.columns:
            logger.warning(f"X轴列 {x_axis} 不在 DataFrame 中，使用 'current'")
            x_axis = 'current'

        # 获取x轴标签
        x_axis_label = '电流 (A)' if x_axis == 'current' else x_axis

        # 创建子图布局
        n_params = len(params_to_plot)
        n_cols = min(2, n_params)
        n_rows = (n_params + n_cols - 1) // n_cols

        subplot_titles = [f'{p} vs {x_axis_label}' for p in params_to_plot]

        fig = make_subplots(
            rows=n_rows, cols=n_cols,
            subplot_titles=subplot_titles,
            vertical_spacing=0.20,
            horizontal_spacing=0.10
        )

        # 为每个参数创建一条曲线
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

        for i, param in enumerate(params_to_plot):
            row = (i // n_cols) + 1
            col = (i % n_cols) + 1

            if param not in df.columns:
                logger.warning(f"参数 {param} 不在 DataFrame 中")
                continue

            # 检查是否有误差列
            error_col = f'{param}_error'
            has_error = error_col in df.columns

            # 绘制主曲线
            fig.add_trace(
                go.Scatter(
                    x=df[x_axis],
                    y=df[param],
                    mode='markers+lines',
                    name=param,
                    marker=dict(
                        size=10,
                        color=colors[i % len(colors)],
                        symbol='circle'
                    ),
                    line=dict(color=colors[i % len(colors)], width=2),
                    error_y=dict(
                        type='data',
                        array=df[error_col].values if has_error else None,
                        visible=True,
                        color=colors[i % len(colors)],
                        thickness=1.5,
                        width=5
                    ) if has_error else None,
                    hovertemplate='<b>' + param + '</b><br>' + x_axis_label + ': %{x:.4f}<br>' +
                                 param + ': %{y:.6f}<br>' +
                                 ('误差: ±%{customdata[0]:.6f}<extra></extra>' if has_error else '<extra></extra>'),
                    customdata=df[[error_col]].values if has_error else None
                ),
                row=row, col=col
            )

        # 更新坐标轴标签并添加边框
        for i in range(n_params):
            row = (i // n_cols) + 1
            col = (i % n_cols) + 1

            # 更新坐标轴标签
            if i >= n_params - n_cols:  # 只有最后一行的子图显示 X 轴标题
                fig.update_xaxes(title_text=x_axis_label, row=row, col=col)
            else:
                fig.update_xaxes(title_text="", row=row, col=col)

            fig.update_yaxes(title_text=f"{params_to_plot[i]} (Ω)", row=row, col=col)

            # 添加边框
            fig.update_xaxes(
                showline=True,
                linewidth=1,
                linecolor='black',
                mirror=True,
                showgrid=True,
                gridwidth=1,
                gridcolor='lightgray',
                row=row,
                col=col
            )

            fig.update_yaxes(
                showline=True,
                linewidth=1,
                linecolor='black',
                mirror=True,
                showgrid=True,
                gridwidth=1,
                gridcolor='lightgray',
                row=row,
                col=col
            )

        # 更新整体布局
        fig.update_layout(
            title="等效电路参数随电流变化趋势",
            height=400 * n_rows,
            showlegend=False,
            template='plotly_white',
            hovermode='closest'
        )

        return fig

    @staticmethod
    def plot_multi_file_comparison(results: List,
                                   max_files_per_plot: int = 5) -> go.Figure:
        """
        绘制多个文件的对比图（用于批量拟合结果）

        Args:
            results: 拟合结果列表
            max_files_per_plot: 每个图最多显示几个文件

        Returns:
            go.Figure: Plotly 图表对象
        """
        fig = go.Figure()

        # 按文件分组
        file_groups = {}
        for result in results:
            if result.fitting_status != 'success':
                continue

            file_name = result.file_name
            if file_name not in file_groups:
                file_groups[file_name] = []
            file_groups[file_name].append(result)

        # 定义颜色和符号
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
                  '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
        symbols = ['circle', 'square', 'diamond', 'triangle-up', 'cross',
                  'x', 'star', 'pentagon', 'hexagram', 'hourglass']

        # 为每个文件的每个段绘制曲线
        for i, (file_name, file_results) in enumerate(sorted(file_groups.items())[:max_files_per_plot]):
            color = colors[i % len(colors)]
            symbol = symbols[i % len(symbols)]

            for result in file_results:
                seg_info = result.segment_info
                orig_data = result.original_data
                fit_data = result.fitted_data

                # 原始数据（散点）
                fig.add_trace(go.Scatter(
                    x=orig_data['z_real'],
                    y=orig_data['z_imag'],
                    mode='markers',
                    name=f"{file_name} - 段{result.segment_idx + 1}",
                    marker=dict(
                        size=6,
                        symbol=symbol,
                        color=color,
                        opacity=0.5
                    ),
                    legendgroup=file_name,
                    hovertemplate=f'<b>{file_name}</b><br>' +
                                 f'段{result.segment_idx + 1}<br>' +
                                 '实部: %{x:.4f} Ω<br>' +
                                 '虚部: %{y:.4f} Ω<br>' +
                                 f'电流: {result.current_value:.1f} A<br>' +
                                 '<extra></extra>'
                ))

                # 拟合曲线（线）
                fig.add_trace(go.Scatter(
                    x=fit_data['z_real'],
                    y=fit_data['z_imag'],
                    mode='lines',
                    name=f"{file_name} - 拟合",
                    line=dict(color=color, width=2),
                    showlegend=False,  # 不在图例中显示
                    legendgroup=file_name,
                    hovertemplate=f'<b>{file_name}</b><br>' +
                                 f'段{result.segment_idx + 1} (拟合)<br>' +
                                 '实部: %{x:.4f} Ω<br>' +
                                 '虚部: %{y:.4f} Ω<br>' +
                                 '<extra></extra>'
                ))

        # 更新布局
        fig.update_layout(
            title="多文件 Nyquist 图对比",
            xaxis_title="EIS阻抗实部 (Ω)",
            yaxis_title="EIS阻抗虚部 * -1 (Ω)",
            template='plotly_white',
            height=700,
            hovermode='closest',
            legend=dict(
                orientation="v",
                yanchor="top",
                y=1,
                xanchor="left",
                x=1.02,
                bgcolor='rgba(255, 255, 255, 0.8)',
                bordercolor='gray',
                borderwidth=1
            )
        )

        # 确保比例相等
        fig.update_yaxes(
            scaleanchor="x",
            scaleratio=1
        )

        return fig

    @staticmethod
    def create_fitting_summary_table(results: List) -> pd.DataFrame:
        """
        创建拟合结果摘要表格

        Args:
            results: 拟合结果列表

        Returns:
            pd.DataFrame: 摘要表格
        """
        summary_data = []

        for result in results:
            summary = {
                '文件名': result.file_name,
                '段编号': result.segment_idx + 1,
                '电流 (A)': f"{result.current_value:.2f}",
                '平台数': result.segment_info.get('num_platforms', 0),
                '状态': result.fitting_status
            }

            # 添加主要参数
            if 'Rs' in result.parameters:
                rs_value, rs_error = result.parameters['Rs']
                summary['Rs (Ω)'] = f"{rs_value:.4f} ± {rs_error:.4f}"

            if 'Rct' in result.parameters:
                rct_value, rct_error = result.parameters['Rct']
                summary['Rct (Ω)'] = f"{rct_value:.4f} ± {rct_error:.4f}"

            if 'CPE_Q' in result.parameters:
                cpe_value, cpe_error = result.parameters['CPE_Q']
                summary['CPE_Q'] = f"{cpe_value:.6f} ± {cpe_error:.6f}"

            # 添加质量指标
            if result.quality_metrics:
                rmse = result.quality_metrics.get('rmse', 0)
                r2 = result.quality_metrics.get('r_squared', 0)
                summary['RMSE'] = f"{rmse:.6f}"
                summary['R²'] = f"{r2:.4f}"

            # 如果失败，添加错误信息
            if result.fitting_status == 'failed':
                summary['错误信息'] = result.error_message[:50]  # 限制长度

            summary_data.append(summary)

        return pd.DataFrame(summary_data)

    @staticmethod
    def plot_bode_chart(original_data: Dict,
                       fitted_data: Dict) -> go.Figure:
        """
        绘制 Bode 图（幅频和相频特性）

        Args:
            original_data: 原始数据
            fitted_data: 拟合数据

        Returns:
            go.Figure: Plotly 图表对象
        """
        # 计算幅值和相位
        Z_orig = original_data['z_real'] - 1j * original_data['z_imag']
        Z_fit = fitted_data['z_real'] - 1j * fitted_data['z_imag']

        mag_orig = np.abs(Z_orig)
        mag_fit = np.abs(Z_fit)
        phase_orig = np.angle(Z_orig, deg=True)
        phase_fit = np.angle(Z_fit, deg=True)

        # 创建子图
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=('幅频特性', '相频特性'),
            vertical_spacing=0.15
        )

        # 幅频特性
        fig.add_trace(
            go.Scatter(
                x=original_data['frequency'],
                y=mag_orig,
                mode='markers',
                name='原始幅值',
                marker=dict(size=8, color='blue', opacity=0.6)
            ),
            row=1, col=1
        )

        fig.add_trace(
            go.Scatter(
                x=fitted_data['frequency'],
                y=mag_fit,
                mode='lines',
                name='拟合幅值',
                line=dict(color='red', width=3)
            ),
            row=1, col=1
        )

        # 相频特性
        fig.add_trace(
            go.Scatter(
                x=original_data['frequency'],
                y=phase_orig,
                mode='markers',
                name='原始相位',
                marker=dict(size=8, color='blue', opacity=0.6),
                showlegend=False
            ),
            row=2, col=1
        )

        fig.add_trace(
            go.Scatter(
                x=fitted_data['frequency'],
                y=phase_fit,
                mode='lines',
                name='拟合相位',
                line=dict(color='red', width=3),
                showlegend=False
            ),
            row=2, col=1
        )

        # 更新布局（使用对数坐标）
        fig.update_xaxes(type="log", title_text="频率 (Hz)", row=1, col=1)
        fig.update_xaxes(type="log", title_text="频率 (Hz)", row=2, col=1)
        fig.update_yaxes(title_text="|Z| (Ω)", row=1, col=1)
        fig.update_yaxes(title_text="相位 (度)", row=2, col=1)

        fig.update_layout(
            title="Bode 图",
            height=700,
            template='plotly_white',
            hovermode='x unified'
        )

        return fig


# 导出的符号
__all__ = ['FittingVisualizer']
