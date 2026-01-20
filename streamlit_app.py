# -*- coding: utf-8 -*-
"""
EIS Nyquist Toolkit - Streamlit Cloud版本
主应用入口
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
import sys

# 导入核心模块
from core.data_processor import EISDataProcessor
from core.circuit_fitter import EISCircuitFitter
from core.fitting_visualizer import FittingVisualizer

import plotly.express as px

# 页面配置
st.set_page_config(
    page_title="EIS Nyquist Toolkit",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义CSS
st.markdown("""
<style>
    .main-title {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #2c3e50;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# 初始化session state
if 'processor' not in st.session_state:
    st.session_state.processor = EISDataProcessor()
if 'data' not in st.session_state:
    st.session_state.data = None
if 'segments' not in st.session_state:
    st.session_state.segments = []
if 'confirmed' not in st.session_state:
    st.session_state.confirmed = False
if 'fitting_results' not in st.session_state:
    st.session_state.fitting_results = []

def main():
    """主函数"""

    # 标题
    st.markdown('<p class="main-title">📊 EIS Nyquist图分析工具</p>', unsafe_allow_html=True)

    # 侧边栏
    with st.sidebar:
        st.header("⚙️ 配置选项")

        # 检测参数
        st.subheader("平台检测参数")
        platform_variance = st.slider(
            "平台内最大波动 (Hz)",
            min_value=0.5,
            max_value=20.0,
            value=5.0,
            step=0.5,
            help="平台内频率允许的最大波动范围"
        )

        min_platform_length = st.slider(
            "最小平台长度",
            min_value=10,
            max_value=500,
            value=100,
            step=10,
            help="平台最少包含的数据点数"
        )

        platform_drop_threshold = st.slider(
            "平台间下降阈值 (Hz)",
            min_value=0.5,
            max_value=20.0,
            value=5.0,
            step=0.5,
            help="两个平台之间至少下降多少才算'逐级下调'"
        )

        st.markdown("---")

        # 数据模式
        st.subheader("数据显示模式")
        data_mode = st.radio(
            "选择数据模式",
            ["原始数据", "平台平均"],
            index=1,
            help="原始数据显示所有点，平台平均显示每个平台的平均值"
        )

        st.markdown("---")

        # 拟合参数
        st.subheader("等效电路拟合")
        enable_fitting = st.checkbox("启用拟合功能", value=True)

        if enable_fitting:
            optimization_method = st.selectbox(
                "优化方法",
                ["自动寻优", "高精度智能优化", "leastsq", "least_squares"],
                index=0
            )

            max_data_points = st.slider(
                "最大数据点数",
                min_value=100,
                max_value=10000,
                value=5000,
                step=500,
                help="限制用于拟合的数据点数，避免过拟合"
            )

    # 主内容区
    # 文件上传
    st.markdown('<p class="section-header">📁 数据上传</p>', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "上传CSV文件",
        type=['csv'],
        help="CSV文件需包含：电流、阻抗实部、阻抗虚部、频率"
    )

    if uploaded_file is not None:
        # 读取文件
        try:
            df = pd.read_csv(uploaded_file)
            st.success(f"✅ 文件上传成功：{uploaded_file.name}")
            st.info(f"📊 数据维度：{df.shape[0]} 行 × {df.shape[1]} 列")

            # 显示数据预览
            with st.expander("👀 查看数据预览"):
                st.dataframe(df.head(10))

            # 列名映射
            st.markdown('<p class="section-header">🔗 列名映射</p>', unsafe_allow_html=True)

            # 自动检测列
            current_col = st.selectbox(
                "选择电流列",
                df.columns.tolist(),
                index=0
            )

            z_real_col = st.selectbox(
                "选择阻抗实部列",
                df.columns.tolist(),
                index=min(1, len(df.columns)-1)
            )

            z_imag_col = st.selectbox(
                "选择阻抗虚部列",
                df.columns.tolist(),
                index=min(2, len(df.columns)-1)
            )

            freq_col = st.selectbox(
                "选择频率列",
                df.columns.tolist(),
                index=min(3, len(df.columns)-1)
            )

            # 映射列
            column_mappings = {
                'current': current_col,
                'z_real': z_real_col,
                'z_imag': z_imag_col,
                'frequency': freq_col
            }

            # 加载数据
            if st.button("🔄 加载数据", type="primary"):
                with st.spinner("正在处理数据..."):
                    try:
                        # 创建临时处理器
                        processor = EISDataProcessor(
                            platform_variance=platform_variance,
                            min_platform_length=min_platform_length,
                            platform_drop_threshold=platform_drop_threshold
                        )

                        # 保存到临时文件
                        temp_path = Path("/tmp/temp_data.csv")
                        with open(temp_path, 'wb') as f:
                            f.write(uploaded_file.getbuffer())

                        # 加载
                        if processor.load_csv(temp_path, column_mappings):
                            st.session_state.processor = processor
                            st.session_state.data = processor.data

                            # 检测平台
                            segments = processor.detect_gradual_platforms()
                            st.session_state.segments = segments
                            st.session_state.confirmed = True

                            st.success(f"✅ 数据加载成功！检测到 {len(segments)} 个数据段")
                            st.rerun()

                    except Exception as e:
                        st.error(f"❌ 加载失败：{str(e)}")

        except Exception as e:
            st.error(f"❌ 文件读取失败：{str(e)}")

    # 显示结果
    if st.session_state.confirmed and st.session_state.data is not None:
        processor = st.session_state.processor
        segments = st.session_state.segments

        # 检测结果
        st.markdown('<p class="section-header">🔍 检测结果</p>', unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("总段数", len(segments))
        with col2:
            platforms_count = sum(1 for s in segments if s.get('is_platform', False))
            st.metric("平台数", platforms_count)
        with col3:
            st.metric("数据点数", len(processor.data))

        # 平台详情
        if segments:
            with st.expander("📋 查看平台详情"):
                platform_data = []
                for i, seg in enumerate(segments):
                    if seg.get('is_platform', False):
                        platform_data.append({
                            "段编号": i,
                            "起始位置": seg['start_idx'],
                            "结束位置": seg['end_idx'],
                            "数据点数": seg['length'],
                            "平均频率": f"{seg.get('avg_freq', 0):.2f}",
                            "频率标准差": f"{seg.get('freq_std', 0):.2f}"
                        })

                if platform_data:
                    st.dataframe(pd.DataFrame(platform_data))

        # Nyquist图
        st.markdown('<p class="section-header">📈 Nyquist图</p>', unsafe_allow_html=True)

        # 选择要显示的段
        segment_indices = [i for i, seg in enumerate(segments) if seg.get('is_platform', False)]

        if segment_indices:
            selected_segments = st.multiselect(
                "选择要显示的段",
                segment_indices,
                default=segment_indices[:5] if len(segment_indices) > 5 else segment_indices
            )

            if selected_segments:
                # 绘制Nyquist图
                fig = go.Figure()

                colors = px.colors.qualitative.Set2

                for idx, seg_idx in enumerate(selected_segments):
                    seg = segments[seg_idx]

                    if data_mode == "原始数据":
                        # 显示原始数据
                        start_idx = seg['start_idx']
                        end_idx = seg['end_idx']

                        fig.add_trace(go.Scatter(
                            x=processor.data.loc[start_idx:end_idx, processor.z_real_col],
                            y=-processor.data.loc[start_idx:end_idx, processor.z_imag_col],
                            mode='markers+lines',
                            name=f"段 {seg_idx}",
                            marker=dict(size=4, color=colors[idx % len(colors)])
                        ))
                    else:
                        # 显示平台平均
                        avg_data = processor.get_platform_averages()
                        if seg_idx < len(avg_data):
                            fig.add_trace(go.Scatter(
                                x=[avg_data[seg_idx]['z_real']],
                                y=[-avg_data[seg_idx]['z_imag']],
                                mode='markers',
                                name=f"段 {seg_idx} (平均)",
                                marker=dict(size=12, color=colors[idx % len(colors)])
                            ))

                fig.update_layout(
                    title="Nyquist图",
                    xaxis_title="Z' (Ω)",
                    yaxis_title="-Z'' (Ω)",
                    hovermode='closest',
                    height=600,
                    template='plotly_white'
                )

                fig.update_yaxes(scaleanchor="x", scaleratio=1)
                fig.update_xaxes(constrain='domain')

                st.plotly_chart(fig, use_container_width=True)

        # 等效电路拟合
        if enable_fitting and segment_indices:
            st.markdown('<p class="section-header">🔧 等效电路拟合</p>', unsafe_allow_html=True)

            if st.button("🚀 开始拟合", type="primary"):
                with st.spinner("正在进行拟合..."):
                    try:
                        fitter = EISCircuitFitter()

                        all_results = []
                        for seg_idx in selected_segments:
                            seg = segments[seg_idx]
                            start_idx = seg['start_idx']
                            end_idx = seg['end_idx']

                            # 提取数据
                            freq = processor.data.loc[start_idx:end_idx, processor.frequency_col].values
                            z_real = processor.data.loc[start_idx:end_idx, processor.z_real_col].values
                            z_imag = processor.data.loc[start_idx:end_idx, processor.z_imag_col].values

                            # 执行拟合
                            result = fitter.fit_circuit(freq, z_real, z_imag, method=optimization_method)

                            if result.success:
                                result.segment_index = seg_idx
                                all_results.append(result)

                        if all_results:
                            st.success(f"✅ 拟合完成！成功拟合 {len(all_results)} 个平台")

                            # 显示拟合结果表格
                            results_data = []
                            for r in all_results:
                                results_data.append({
                                    "段编号": r.segment_index,
                                    "Rs (mΩ)": f"{r.params.get('Rs', 0)*1000:.2f}",
                                    "Rct (mΩ)": f"{r.params.get('Rct', 0)*1000:.2f}",
                                    "CPE_Q": f"{r.params.get('CPE_Q', 0):.2e}",
                                    "CPE_n": f"{r.params.get('CPE_n', 0):.3f}",
                                    "RMSE": f"{r.rmse:.4f}"
                                })

                            st.dataframe(pd.DataFrame(results_data))

                            st.session_state.fitting_results = all_results
                        else:
                            st.warning("⚠️ 拟合失败，请调整参数或选择其他数据段")

                    except Exception as e:
                        st.error(f"❌ 拟合出错：{str(e)}")

    # 页脚
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: #666;'>
        <p>EIS Nyquist Toolkit v1.0 | Powered by Streamlit</p>
        <p>需要帮助？请查看 <a href='https://github.com/yourusername/eis-nyquist-toolkit' target='_blank'>GitHub仓库</a></p>
        </div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
