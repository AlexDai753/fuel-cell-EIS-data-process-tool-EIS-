# -*- coding: utf-8 -*-
"""
Task6: EIS Nyquist图绘制仪表盘
功能：读取EIS数据，使用移动窗格法检测连续下降段，绘制Nyquist图
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
import sys
from typing import List, Dict

# 添加路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from task_framework.dashboard_base import DashboardBase
from task_6_eis_nyquist.data_processor import EISDataProcessor, EISDataValidator
from task_6_eis_nyquist.circuit_fitter import EISCircuitFitter, FittingResult
from task_6_eis_nyquist.fitting_visualizer import FittingVisualizer


class EISNyquistDashboard(DashboardBase):
    """EIS Nyquist图仪表盘"""

    def __init__(self):
        super().__init__("EIS Nyquist图绘制 - Task6 (含等效电路拟合)")

        # 初始化session state
        if 'processor' not in st.session_state:
            st.session_state.processor = None
        if 'data' not in st.session_state:
            st.session_state.data = None
        if 'segments' not in st.session_state:
            st.session_state.segments = []
        if 'confirmed' not in st.session_state:
            st.session_state.confirmed = False
        # 新增：拟合相关的 session state
        if 'fitting_results' not in st.session_state:
            st.session_state.fitting_results = []
        if 'fitter' not in st.session_state:
            st.session_state.fitter = None
        # 新增：Nyquist 图数据模式选择
        if 'nyquist_data_mode' not in st.session_state:
            st.session_state.nyquist_data_mode = 'raw'

    @property
    def processor(self):
        """获取processor"""
        return st.session_state.processor

    @processor.setter
    def processor(self, value):
        """设置processor"""
        st.session_state.processor = value

    @property
    def data(self):
        """获取data"""
        return st.session_state.data

    @data.setter
    def data(self, value):
        """设置data"""
        st.session_state.data = value

    @property
    def segments(self):
        """获取segments"""
        return st.session_state.segments

    @segments.setter
    def segments(self, value):
        """设置segments"""
        st.session_state.segments = value

    @property
    def confirmed(self):
        """获取confirmed状态"""
        return st.session_state.confirmed

    @confirmed.setter
    def confirmed(self, value):
        """设置confirmed状态"""
        st.session_state.confirmed = value

    @property
    def nyquist_data_mode(self):
        """获取 Nyquist 图数据模式"""
        return st.session_state.nyquist_data_mode

    @nyquist_data_mode.setter
    def nyquist_data_mode(self, value):
        """设置 Nyquist 图数据模式"""
        st.session_state.nyquist_data_mode = value

    def get_config_path(self) -> Path:
        """获取配置文件路径"""
        config_dir = Path.home() / ".task6_config"
        config_dir.mkdir(exist_ok=True)
        return config_dir / "column_mappings.yaml"

    def load_column_mappings(self) -> Dict[str, str]:
        """加载列名映射配置"""
        import yaml
        config_path = self.get_config_path()
        if not config_path.exists():
            return {}
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
                return config.get('column_mapping', {}).get('user_mappings', {})
        except:
            return {}

    def save_column_mappings(self, mappings: Dict[str, str]):
        """保存列名映射配置"""
        import yaml
        config_path = self.get_config_path()
        config = {}
        if config_path.exists():
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f) or {}

        if 'column_mapping' not in config:
            config['column_mapping'] = {}
        config['column_mapping']['user_mappings'] = mappings

        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, allow_unicode=True, default_flow_style=False)

    def reset_column_mappings(self):
        """重置列名映射配置"""
        config_path = self.get_config_path()
        if config_path.exists():
            config_path.unlink()

    def render(self):
        """渲染仪表盘"""
        # 设置页面
        self.setup_page()
        self.add_custom_css()
        self.render_header()

        # 侧边栏配置
        self.render_sidebar_config()

        # 文件上传
        uploaded_file = st.file_uploader(
            "📁 上传CSV文件",
            type=['csv'],
            help=f"文件需包含以下列: {', '.join(EISDataProcessor.REQUIRED_COLUMNS)}"
        )

        if uploaded_file is not None:
            # 加载数据
            if self.load_data(uploaded_file):
                # 添加标签页结构
                tab1, tab2, tab3, tab4 = st.tabs([
                    "📁 原始数据分析",
                    "⚡ 等效电路拟合",
                    "📊 拟合曲线对比",
                    "📋 参数表格与趋势"
                ])

                with tab1:
                    # Tab 1: 原有的 Nyquist 分析功能
                    self.render_original_data_analysis()

                with tab2:
                    # Tab 2: 等效电路拟合
                    self.render_fitting_control()

                with tab3:
                    # Tab 3: 拟合曲线对比
                    self.render_fitting_curves()

                with tab4:
                    # Tab 4: 参数表格和趋势图
                    self.render_parameters_and_trends()

    def render_original_data_analysis(self):
        """渲染原始数据分析（原有的功能）"""
        # 参数配置
        self.render_parameter_config()

        # 执行检测
        if st.button("🔍 检测小平台逐级下调", type="primary", use_container_width=True):
            self.detect_segments()

        # 显示检测结果
        if self.segments:
            st.markdown("---")
            self.render_detection_results()

            # 确认后绘制Nyquist图
            if self.confirmed:
                st.markdown("---")
                self.render_nyquist_plots()

    def render_sidebar_config(self):
        """渲染侧边栏"""
        st.sidebar.title("⚙️ 控制面板")

        st.sidebar.markdown("""
        **使用说明**:

        1. 上传包含EIS数据的CSV文件
        2. 调整平台检测参数（可选）
        3. 点击"检测小平台逐级下调"按钮
        4. 查看检测结果图示
        5. 确认无误后点击"确认并绘制Nyquist图"
        6. 查看每个分段的Nyquist图

        **算法说明**:
        - 检测连续的小平台逐级下调模式
        - 平台：频率相对稳定的段（波动 < 阈值）
        - 逐级下调：相邻平台间至少下降阈值
        """)

        st.sidebar.markdown("---")
        st.sidebar.markdown("**必需数据列**:")
        for col in EISDataProcessor.REQUIRED_COLUMNS:
            st.sidebar.markdown(f"- {EISDataProcessor.STANDARD_COLUMN_NAMES.get(col, col)}")

    def render_column_mapping_ui(self, df_columns: List[str]) -> Dict[str, str]:
        """
        渲染列名映射界面

        Args:
            df_columns: CSV文件中的实际列名列表

        Returns:
            映射字典 {标准列名: 实际列名}
        """
        st.markdown("### 🔗 列名映射配置")

        # 加载已保存的映射配置
        saved_mappings = self.load_column_mappings()

        # 标准列名定义
        standard_columns = {
            'current': 'DCF输入电流',
            'z_real': 'EIS阻抗实部',
            'z_imag': 'EIS阻抗虚部',
            'frequency': 'EIS频率反馈'
        }

        mappings = {}

        with st.form("column_mapping_form"):
            st.info("💡 如果CSV文件的列名与标准列名不一致，请在此配置映射关系")

            for key, standard_name in standard_columns.items():
                if standard_name in df_columns:
                    mappings[key] = standard_name
                    st.success(f"✅ {standard_name}: 自动匹配")
                else:
                    default_col = saved_mappings.get(key, df_columns[0] if df_columns else "")
                    selected = st.selectbox(
                        f"选择 **{standard_name}** 对应的列",
                        options=[""] + df_columns,
                        index=df_columns.index(default_col) + 1 if default_col in df_columns else 0,
                        key=f"map_{key}",
                        help=f"选择对应于 {standard_name} 的数据列"
                    )
                    if selected:
                        mappings[key] = selected
                    else:
                        st.warning(f"⚠️ {standard_name}: 未映射")

            col1, col2 = st.columns(2)
            with col1:
                submit = st.form_submit_button("💾 保存映射配置", type="primary")
            with col2:
                reset = st.form_submit_button("🔄 重置为默认")

            if submit:
                # 验证所有必需列都有映射
                missing = [k for k, v in mappings.items() if not v]
                if missing:
                    st.error(f"❌ 以下列未映射: {', '.join([standard_columns[k] for k in missing])}")
                else:
                    self.save_column_mappings(mappings)
                    st.success("✅ 映射配置已保存，下次上传文件将自动使用")
                    st.rerun()

            if reset:
                self.reset_column_mappings()
                st.success("✅ 已重置为默认映射")
                st.rerun()

        return mappings

    def load_data(self, uploaded_file) -> bool:
        """
        加载数据（支持列名映射和工况列检测）

        Args:
            uploaded_file: 上传的文件对象

        Returns:
            是否加载成功
        """
        import yaml
        from pathlib import Path

        try:
            # 第一步：读取文件列名
            used_encoding = None
            df_cols = None
            df_all = None

            for encoding in ['utf-8', 'gbk', 'gb2312']:
                try:
                    uploaded_file.seek(0)
                    df_all = pd.read_csv(uploaded_file, encoding=encoding, nrows=0)
                    df_cols = df_all.columns.str.strip()
                    used_encoding = encoding
                    break
                except:
                    continue

            if df_cols is None:
                st.error("❌ 无法读取文件列名")
                return False

            # 显示文件中的所有列
            with st.expander("📋 查看文件列名", expanded=True):
                st.write("**文件中的所有列名**:")
                for i, col in enumerate(df_cols, 1):
                    st.write(f"{i}. `{col}`")

            # 第二步：列名映射配置
            st.markdown("---")
            mappings = self.render_column_mapping_ui(list(df_cols))

            # 验证所有必需列都有映射
            all_mapped = all(mappings.get(k) for k in EISDataProcessor.REQUIRED_COLUMNS)
            if not all_mapped:
                st.warning("⚠️ 请完成所有列的映射配置后继续")
                return False

            # 第三步：检测工况列
            st.markdown("---")
            with st.expander("🌡️ 工况列配置（可选）", expanded=False):
                st.info("💡 如果数据包含工况信息（温度、湿度、压力等），可以在此配置")

                # 读取配置文件中的关键词
                config_path = Path(__file__).parent / "config.yaml"
                config = {}
                if config_path.exists():
                    with open(config_path, 'r', encoding='utf-8') as f:
                        config = yaml.safe_load(f) or {}

                # 自动检测建议
                keywords_config = config.get('condition_columns', {}).get('keywords', {})
                auto_detected = []
                for col in df_cols:
                    if col not in EISDataProcessor.REQUIRED_COLUMNS and col not in mappings.values():
                        for keywords in keywords_config.values():
                            if any(kw.lower() in col.lower() for kw in keywords):
                                auto_detected.append(col)
                                break

                if auto_detected:
                    st.info(f"💡 自动检测到可能的工况列: {', '.join(auto_detected)}")

                # 用户选择工况列
                condition_cols = st.multiselect(
                    "选择工况数据列（温度、湿度、压力等）",
                    options=[col for col in df_cols if col not in mappings.values()],
                    default=auto_detected,
                    help="工况列是指在实验过程中保持恒定的条件参数"
                )

                if st.button("确认工况列选择"):
                    st.success(f"✅ 已选择 {len(condition_cols)} 个工况列，将在加载数据时应用")
                    st.rerun()

            # 第四步：创建 processor（如果不存在）
            if self.processor is None:
                self.processor = EISDataProcessor()

            # 设置工况列
            if 'condition_cols' in locals() and condition_cols:
                self.processor.condition_columns = condition_cols

            # 第五步：使用 processor 加载数据（支持列名映射）
            from pathlib import Path
            temp_file = Path(f"temp_{uploaded_file.name}")
            with open(temp_file, 'wb') as f:
                f.write(uploaded_file.getbuffer())

            try:
                success = self.processor.load_csv(temp_file, column_mappings=mappings)
            finally:
                # 清理临时文件
                if temp_file.exists():
                    temp_file.unlink()

            if not success:
                st.error("❌ 数据加载失败")
                return False

            # 保存数据
            self.data = self.processor.data

            # 显示数据统计
            stats = EISDataValidator.get_data_statistics(self.data)

            st.markdown("### 📊 数据统计信息")

            # 显示基本信息
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("总行数", len(self.data))
            with col2:
                st.metric("有效行数", len(self.data))
            with col3:
                st.metric("数据列数", len(self.data.columns))

            # 显示各列统计
            with st.expander("📋 查看各列详细统计"):
                for col_name, col_stats in stats.items():
                    st.markdown(f"**{col_name}**:")
                    col_a, col_b, col_c, col_d = st.columns(4)
                    with col_a:
                        st.metric("均值", f"{col_stats['mean']:.4f}")
                    with col_b:
                        st.metric("标准差", f"{col_stats['std']:.4f}")
                    with col_c:
                        st.metric("最小值", f"{col_stats['min']:.4f}")
                    with col_d:
                        st.metric("最大值", f"{col_stats['max']:.4f}")
                    st.markdown("---")

            # 【关键修复】清除旧文件的拟合结果
            # 检查是否是新文件（通过文件名和大小）
            current_file_key = f"{uploaded_file.name}_{uploaded_file.size}"
            old_file_key = st.session_state.get('current_file_key', None)

            if old_file_key != current_file_key:
                # 新文件：清除所有旧的拟合相关状态
                st.session_state.fitting_results = []
                st.session_state.current_file_key = current_file_key
                st.info("🔄 已加载新文件，清除了旧的拟合结果")

            return True

        except Exception as e:
            st.error(f"❌ 数据加载失败: {str(e)}")
            import traceback
            st.error(traceback.format_exc())
            return False

    def render_parameter_config(self):
        """渲染参数配置"""
        st.markdown("### 🔧 平台检测参数配置")

        col1, col2, col3 = st.columns(3)

        with col1:
            platform_variance = st.number_input(
                "平台内最大波动 (Hz)",
                min_value=1.0,
                max_value=50.0,
                value=5.0,
                step=1.0,
                help="平台内频率允许的最大波动范围"
            )

        with col2:
            min_platform_length = st.number_input(
                "最小平台长度 (数据点)",
                min_value=10,
                max_value=500,
                value=100,
                step=10,
                help="构成平台所需的最小数据点数"
            )

        with col3:
            platform_drop_threshold = st.number_input(
                "平台间下降阈值 (Hz)",
                min_value=1.0,
                max_value=50.0,
                value=5.0,
                step=1.0,
                help="两个平台之间至少下降多少才算'逐级下调'"
            )

        # 保存参数
        self.platform_variance = platform_variance
        self.min_platform_length = min_platform_length
        self.platform_drop_threshold = platform_drop_threshold

    def detect_segments(self):
        """执行连续小平台逐级下调检测"""
        if self.data is None:
            st.error("❌ 请先加载数据")
            return

        try:
            with st.spinner("正在检测连续小平台逐级下调..."):
                # 保存旧的工况列配置
                old_condition_columns = []
                if self.processor is not None and hasattr(self.processor, 'condition_columns'):
                    old_condition_columns = self.processor.condition_columns

                # 创建处理器，使用新的平台检测参数
                self.processor = EISDataProcessor(
                    platform_variance=self.platform_variance,
                    min_platform_length=self.min_platform_length,
                    platform_drop_threshold=self.platform_drop_threshold
                )

                # 恢复工况列配置
                if old_condition_columns:
                    self.processor.condition_columns = old_condition_columns

                # 设置数据（保留必需列和工况列）
                required_cols = self.processor.REQUIRED_COLUMNS

                # 获取工况列（如果存在）
                if self.processor.condition_columns:
                    # 检查工况列是否在 self.data 中
                    available_condition_cols = [col for col in self.processor.condition_columns if col in self.data.columns]
                    cols_to_use = required_cols + available_condition_cols
                else:
                    cols_to_use = required_cols

                self.processor.data = self.data[cols_to_use].dropna().reset_index(drop=True)

                # 更新工况列（只保留存在的列）
                if self.processor.condition_columns:
                    self.processor.condition_columns = [col for col in self.processor.condition_columns if col in self.data.columns]

                # 检测段
                self.segments = self.processor.find_continuous_decreasing_segments()

                if not self.segments:
                    st.warning("⚠️ 未检测到小平台逐级下调模式，请尝试调整参数")
                    self.confirmed = False
                else:
                    total_platforms = sum(seg['num_platforms'] for seg in self.segments)
                    st.success(f"✅ 检测到 {len(self.segments)} 个段，共包含 {total_platforms} 个平台")
                    self.confirmed = False

        except Exception as e:
            st.error(f"❌ 检测失败: {str(e)}")
            import traceback
            st.error(traceback.format_exc())

    def render_detection_results(self):
        """渲染检测结果"""
        st.markdown("### 🔍 连续小平台逐级下调检测结果")

        # 显示摘要表格
        summary_df = self.processor.get_detection_summary()

        st.markdown("#### 📋 检测到的段（包含平台信息）")

        # 提示信息
        st.info("💡 **推荐使用Excel格式下载**，完美支持中文显示，无乱码问题！")

        # 添加下载按钮
        col1, col2, col3 = st.columns(3)

        with col1:
            # Excel 导出（推荐，完美支持中文）
            import io
            buffer = io.BytesIO()
            with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
                summary_df.to_excel(writer, sheet_name='摘要', index=False)
            buffer.seek(0)
            st.download_button(
                "📥 下载摘要 Excel ⭐",
                buffer,
                "detection_summary.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key='download_summary_excel',
                help="Excel格式，完美支持中文（推荐）"
            )

        with col2:
            # 获取所有平台平均值数据
            platforms_averaged_df = self.processor.get_all_platforms_averaged_data()
            if not platforms_averaged_df.empty:
                # Excel 导出
                buffer = io.BytesIO()
                with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
                    platforms_averaged_df.to_excel(writer, sheet_name='平台平均值', index=False)
                buffer.seek(0)
                st.download_button(
                    "📥 下载平台均值 Excel ⭐",
                    buffer,
                    "platforms_averaged.xlsx",
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key='download_platforms_averaged_excel',
                    help="Excel格式，完美支持中文（推荐）"
                )

        with col3:
            if not platforms_averaged_df.empty:
                # 合并导出Excel
                buffer = io.BytesIO()
                with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
                    summary_df.to_excel(writer, sheet_name='摘要', index=False)
                    platforms_averaged_df.to_excel(writer, sheet_name='平台平均值', index=False)
                buffer.seek(0)
                st.download_button(
                    "📥 下载完整数据 Excel ⭐",
                    buffer,
                    "detection_complete.xlsx",
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key='download_complete_excel',
                help="包含摘要和平台均值（推荐）"
            )

        st.dataframe(
            summary_df,
            use_container_width=True,
            hide_index=True
        )

        # 显示每个段的详细平台信息
        for i, seg in enumerate(self.segments):
            with st.expander(f"📊 段{i+1} - 包含 {seg['num_platforms']} 个平台"):
                # 顶部：下载平台平均值按钮
                segment_platforms_averaged = self.processor.get_segment_platforms_averaged_data(i)
                if not segment_platforms_averaged.empty:
                    # Excel 导出（推荐）
                    import io
                    buffer = io.BytesIO()
                    with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
                        segment_platforms_averaged.to_excel(writer, index=False)
                    buffer.seek(0)
                    st.download_button(
                        f"📥 下载段{i+1}平台均值 Excel ⭐",
                        buffer,
                        f"segment_{i+1}_platforms_averaged.xlsx",
                        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        key=f'download_seg_{i}_averaged_excel',
                        help="Excel格式，完美支持中文"
                    )

                    st.markdown("---")

                    # 显示平台平均值表格
                    st.markdown("**📊 平台平均值数据**:")
                    st.dataframe(
                        segment_platforms_averaged,
                        use_container_width=True,
                        hide_index=True
                    )
                    st.markdown("---")

                # 显示工况信息（如果存在）
                condition_values = seg.get('condition_values', {})
                if condition_values:
                    st.markdown("**🌡️ 工况参数**:")
                    condition_cols = st.columns(len(condition_values))
                    for col_idx, (key, value) in enumerate(condition_values.items()):
                        with condition_cols[col_idx]:
                            if value is not None:
                                st.metric(key, f"{value:.4f}" if isinstance(value, float) else value)
                    st.markdown("---")

                # 显示基本统计信息
                col1, col2, col3 = st.columns(3)
                col1.metric("平均电流", f"{seg['avg_current']:.4f} A")
                col2.metric("起始频率", f"{seg['start_freq']:.2f} Hz")
                col3.metric("结束频率", f"{seg['end_freq']:.2f} Hz")

                st.markdown("**📈 平台详情**:")
                for j, platform in enumerate(seg['platforms']):
                    cols = st.columns(4)
                    cols[0].metric(f"平台{j+1} 起始", platform['start_idx'])
                    cols[1].metric(f"平台{j+1} 结束", platform['end_idx'])
                    cols[2].metric(f"平台{j+1} 平均频率", f"{platform['avg_freq']:.2f} Hz")
                    cols[3].metric(f"平台{j+1} 波动", f"{platform['variance']:.2f} Hz")

        # 绘制频率曲线并标注检测到的段和平台
        st.markdown("#### 📈 频率反馈曲线（高亮显示检测到的段和平台）")

        fig = go.Figure()

        # 绘制完整频率曲线
        fig.add_trace(go.Scatter(
            x=list(range(len(self.processor.data))),
            y=self.processor.data['frequency'].values,
            mode='lines',
            name='EIS频率反馈',
            line=dict(color='lightgray', width=1),
            hovertemplate='索引: %{x}<br>频率: %{y:.2f} Hz<extra></extra>'
        ))

        # 高亮显示检测到的段，并标记平台边界
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
                  '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']

        for i, seg in enumerate(self.segments):
            color = colors[i % len(colors)]
            segment_data = self.processor.data.iloc[seg['start_idx']:seg['end_idx'] + 1]

            # 绘制整段
            fig.add_trace(go.Scatter(
                x=list(range(seg['start_idx'], seg['end_idx'] + 1)),
                y=segment_data['frequency'].values,
                mode='lines',
                name=f'段{i+1}',
                line=dict(color=color, width=3),
                hovertemplate=f'段{i+1}<br>索引: %{{x}}<br>频率: %{{y:.2f}} Hz<extra></extra>'
            ))

            # 添加段标记
            fig.add_vrect(
                x0=seg['start_idx'],
                x1=seg['end_idx'],
                fillcolor=color,
                opacity=0.1,
                layer="below",
                line_width=0,
            )

            # 标记每个平台的边界
            for j, platform in enumerate(seg['platforms']):
                # 平台起始竖线
                fig.add_vline(
                    x=platform['start_idx'],
                    line=dict(color=color, width=2, dash='dash'),
                    annotation_text=f"P{j+1}",
                    annotation_position="top"
                )

            # 最后一个平台的结束线
            if seg['platforms']:
                last_platform = seg['platforms'][-1]
                fig.add_vline(
                    x=last_platform['end_idx'] + 0.5,
                    line=dict(color=color, width=2, dash='dash'),
                    annotation_text=f"P{len(seg['platforms'])}结束",
                    annotation_position="top"
                )

        fig.update_layout(
            title="EIS频率反馈 - 连续小平台逐级下调检测结果（P1, P2, ... 表示平台边界）",
            xaxis_title="数据点索引",
            yaxis_title="频率 (Hz)",
            template='plotly_white',
            height=500,
            hovermode='x unified',
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1
            )
        )

        st.plotly_chart(fig, use_container_width=True)

        # 确认按钮
        st.markdown("---")
        col1, col2, col3 = st.columns([1, 2, 1])

        with col2:
            if st.button("✅ 确认检测结果并绘制Nyquist图", type="primary", use_container_width=True):
                self.confirmed = True
                st.rerun()

            if st.button("🔄 重新检测", use_container_width=True):
                self.confirmed = False
                self.segments = []
                st.rerun()

    def render_nyquist_plots(self):
        """渲染Nyquist图（支持多工况分组显示）"""
        # 过滤出平台数>2的段
        valid_segments = [i for i, seg in enumerate(self.segments)
                         if seg['num_platforms'] > 2]

        if not valid_segments:
            st.warning("⚠️ 没有找到平台数>2的数据段，无法绘制Nyquist图")
            return

        st.markdown("### 📊 Nyquist图（平台数>2的数据段）")
        st.info(f"共找到 {len(valid_segments)} 个满足条件的数据段（平台数>2）")

        # 检查是否有工况数据
        has_conditions = any(
            self.segments[i].get('condition_values') for i in valid_segments
        )

        # 第一行：显示模式选择
        col1, col2, col3 = st.columns([2, 1, 1])
        with col1:
            if has_conditions:
                display_mode = st.radio(
                    "📈 显示模式",
                    options=['all', 'grouped', 'comparison'],
                    format_func=lambda x: {
                        'all': '全部显示（不分组）',
                        'grouped': '按工况分组显示',
                        'comparison': '跨工况对比显示'
                    }[x],
                    horizontal=True,
                    help="选择数据的组织方式"
                )
            else:
                display_mode = 'all'
                st.info("ℹ️ 未检测到工况数据，使用全部显示模式")

        with col2:
            data_mode = st.radio(
                "数据模式",
                options=['raw', 'averaged'],
                format_func=lambda x: '原始数据' if x == 'raw' else '平台平均',
                horizontal=True,
                index=0 if self.nyquist_data_mode == 'raw' else 1
            )

            # 更新数据模式
            if data_mode != self.nyquist_data_mode:
                self.nyquist_data_mode = data_mode
                st.rerun()

        with col3:
            if self.nyquist_data_mode == 'raw':
                st.info("📊 原始数据点")
            else:
                st.info("📊 平台平均点")

        st.markdown("---")

        # 根据显示模式渲染
        if display_mode == 'grouped':
            self._render_grouped_by_condition(valid_segments)
        elif display_mode == 'comparison':
            self._render_comparison_across_conditions(valid_segments)
        else:
            # 原有全部显示逻辑
            st.markdown("#### 📈 所有段对比图")
            self._render_all_segments_comparison(valid_segments)

            st.markdown("---")
            st.markdown("#### 📊 频率-阻抗实部关系图")
            self._render_frequency_real_scatter(valid_segments)

            st.markdown("---")
            st.markdown("#### 📉 各段详细图")
            for i in range(0, len(valid_segments), 2):
                row_segments = valid_segments[i:i+2]
                cols = st.columns(2)
                for col_idx, seg_idx in enumerate(row_segments):
                    with cols[col_idx]:
                        self._render_nyquist_subplot(seg_idx)

    def _render_grouped_by_condition(self, valid_segments: List[int], data_mode: str = None):
        """按工况分组显示"""
        if data_mode is None:
            data_mode = self.nyquist_data_mode

        # 按工况分组
        groups = {}
        for seg_idx in valid_segments:
            seg_info = self.segments[seg_idx]
            condition_key = seg_info.get('condition_key', 'default')
            if condition_key not in groups:
                groups[condition_key] = []
            groups[condition_key].append(seg_idx)

        st.info(f"📊 共 {len(groups)} 个工况组")

        for i, (condition_key, segment_indices) in enumerate(groups.items()):
            with st.expander(f"🔍 工况组 {i+1}: {condition_key} ({len(segment_indices)} 个段)", expanded=(i==0)):
                # 显示工况详情
                if segment_indices:
                    seg_info = self.segments[segment_indices[0]]
                    condition_values = seg_info.get('condition_values', {})
                    if condition_values:
                        st.markdown("**工况参数**:")
                        cols = st.columns(len(condition_values))
                        for col, (key, value) in zip(cols, condition_values.items()):
                            with col:
                                st.metric(key, f"{value:.2f}" if isinstance(value, float) else value)

                # 绘制该组的对比图
                st.markdown(f"**Nyquist 图对比** ({'平台平均' if data_mode == 'averaged' else '原始数据'}):")
                self._render_all_segments_comparison(segment_indices, data_mode)

    def _render_comparison_across_conditions(self, valid_segments: List[int], data_mode: str = None):
        """跨工况对比显示（相同电流的不同工况）"""
        if data_mode is None:
            data_mode = self.nyquist_data_mode

        # 按电流分组
        current_groups = {}
        for seg_idx in valid_segments:
            seg_info = self.segments[seg_idx]
            current = seg_info.get('avg_current', 0.0)
            current_rounded = round(current, 4)
            if current_rounded not in current_groups:
                current_groups[current_rounded] = []
            current_groups[current_rounded].append(seg_idx)

        # 找出有多个工况的电流值
        multi_condition_currents = {
            current: segs
            for current, segs in current_groups.items()
            if len(segs) > 1
        }

        if not multi_condition_currents:
            st.info("ℹ️ 没有相同电流下的不同工况数据")
            st.markdown("#### 📈 所有段对比图")
            self._render_all_segments_comparison(valid_segments, data_mode)
            return

        st.info(f"📊 找到 {len(multi_condition_currents)} 个电流值具有多工况数据")

        for current, segment_indices in sorted(multi_condition_currents.items()):
            st.markdown(f"#### ⚡ 电流: {current:.4f} A - {len(segment_indices)} 个工况")

            # 显示工况对比表格
            comparison_data = []
            for seg_idx in segment_indices:
                seg_info = self.segments[seg_idx]
                row = {
                    '段编号': seg_idx + 1,
                    '电流': f"{seg_info['avg_current']:.4f}",
                    '平台数': seg_info['num_platforms']
                }
                for key, value in seg_info.get('condition_values', {}).items():
                    row[key] = f"{value:.2f}" if isinstance(value, float) else value
                comparison_data.append(row)

            st.dataframe(pd.DataFrame(comparison_data), use_container_width=True, hide_index=True)

            # 绘制对比图
            st.markdown(f"**Nyquist 图对比** ({'平台平均' if data_mode == 'averaged' else '原始数据'}):")
            self._render_all_segments_comparison(segment_indices, data_mode)

    def _render_nyquist_subplot(self, segment_idx: int):
        """
        绘制单个段的Nyquist子图

        Args:
            segment_idx: 段索引
        """
        seg_info = self.segments[segment_idx]

        # 根据数据模式获取数据
        if self.nyquist_data_mode == 'averaged':
            nyquist_data = self.processor.get_platform_averaged_nyquist_data(segment_idx)
            data_label = "平台平均数据"
            marker_mode = 'markers+lines'  # 平均数据用线+标记
        else:
            nyquist_data = self.processor.get_nyquist_data(segment_idx)
            data_label = "原始数据"
            marker_mode = 'markers'  # 原始数据用散点

        # 创建图表
        fig = go.Figure()

        # 绘制Nyquist曲线，用颜色表示频率
        fig.add_trace(go.Scatter(
            x=nyquist_data['z_real'],
            y=nyquist_data['z_imag'],
            mode=marker_mode,
            name=f'{data_label} - 段{segment_idx+1}',
            marker=dict(
                size=8 if self.nyquist_data_mode == 'averaged' else 4,
                color=nyquist_data['frequency'],
                colorscale='Viridis',
                colorbar=dict(
                    title="频率 (Hz)"
                ),
                showscale=True
            ),
            line=dict(color='gray', width=2) if self.nyquist_data_mode == 'averaged' else None,
            text=[f"{f:.2f} Hz" for f in nyquist_data['frequency']],
            hovertemplate='实部: %{x:.4f} Ω<br>虚部: %{y:.4f} Ω<br>频率: %{text}<extra></extra>'
        ))

        # 标记起点和终点
        fig.add_trace(go.Scatter(
            x=[nyquist_data['z_real'][0]],
            y=[nyquist_data['z_imag'][0]],
            mode='markers',
            name='起点',
            marker=dict(size=12, color='green', symbol='circle'),
            hovertemplate='起点<br>实部: %{x:.4f} Ω<br>虚部: %{y:.4f} Ω<extra></extra>'
        ))

        fig.add_trace(go.Scatter(
            x=[nyquist_data['z_real'][-1]],
            y=[nyquist_data['z_imag'][-1]],
            mode='markers',
            name='终点',
            marker=dict(size=12, color='red', symbol='x'),
            hovertemplate='终点<br>实部: %{x:.4f} Ω<br>虚部: %{y:.4f} Ω<extra></extra>'
        ))

        # 更新布局
        # 根据数据模式显示不同标题
        data_mode_text = "平台平均" if self.nyquist_data_mode == 'averaged' else "原始数据"
        title_text = (f"段{segment_idx+1} - {seg_info['num_platforms']}个平台<br>"
                     f"平均电流: {seg_info['avg_current']:.4f} A | "
                     f"频率范围: {seg_info['start_freq']:.2f} - {seg_info['end_freq']:.2f} Hz<br>"
                     f"<sub>{data_mode_text}</sub>")

        fig.update_layout(
            title=dict(
                text=title_text,
                font=dict(size=12)
            ),
            xaxis_title="EIS阻抗实部 (Ω)",
            yaxis_title="EIS阻抗虚部 * -1 (Ω)",
            template='plotly_white',
            height=500,
            hovermode='closest',
            margin=dict(l=60, r=60, t=80, b=60),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=-0.15,
                xanchor="center",
                x=0.5
            )
        )

        # 确保比例相等
        fig.update_yaxes(
            scaleanchor="x",
            scaleratio=1
        )

        st.plotly_chart(fig, use_container_width=True, key=f"nyquist_{segment_idx}")

        # 显示数据表格（可折叠）
        with st.expander(f"📋 查看段{segment_idx+1}数据"):
            segment_data, _ = self.processor.get_segment_data(segment_idx)
            display_data = segment_data.copy()

            # 添加计算后的虚部取负列
            display_data['EIS阻抗虚部(-Z")'] = display_data['z_imag'] * -1

            # 显示平台边界信息
            st.markdown(f"**包含 {seg_info['num_platforms']} 个平台:**")
            for j, platform in enumerate(seg_info['platforms']):
                st.markdown(f"- 平台{j+1}: 索引 {platform['start_idx']}-{platform['end_idx']}, "
                          f"平均频率 {platform['avg_freq']:.2f} Hz, "
                          f"波动 {platform['variance']:.2f} Hz")

            st.dataframe(
                display_data,
                use_container_width=True
            )

    def _render_all_segments_comparison(self, valid_segments: List[int], data_mode: str = None):
        """
        绘制所有段的对比图（在一张图中）

        Args:
            valid_segments: 有效的段索引列表
            data_mode: 数据模式 ('raw' 或 'averaged')，默认使用 self.nyquist_data_mode
        """
        if data_mode is None:
            data_mode = self.nyquist_data_mode

        # 定义不同的标志符号
        symbols = ['circle', 'square', 'diamond', 'triangle-up',
                  'cross', 'x', 'star', 'pentagon', 'hexagram', 'hourglass']

        # 定义颜色
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
                  '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']

        # 创建图表
        fig = go.Figure()

        # 为每个段添加一条曲线
        for i, seg_idx in enumerate(valid_segments):
            seg_info = self.segments[seg_idx]

            # 根据数据模式获取数据
            if data_mode == 'averaged':
                nyquist_data = self.processor.get_platform_averaged_nyquist_data(seg_idx)
                marker_mode = 'markers+lines'
                marker_size = 10
            else:
                nyquist_data = self.processor.get_nyquist_data(seg_idx)
                marker_mode = 'lines+markers'
                marker_size = 6

            color = colors[i % len(colors)]
            symbol = symbols[i % len(symbols)]

            # 添加曲线（带线连接）
            fig.add_trace(go.Scatter(
                x=nyquist_data['z_real'],
                y=nyquist_data['z_imag'],
                mode=marker_mode,
                name=f"段{seg_idx+1} ({seg_info['avg_current']:.4f} A)",
                line=dict(color=color, width=2),
                marker=dict(
                    size=marker_size,
                    symbol=symbol,
                    color=color
                ),
                hovertemplate=f'<b>段{seg_idx+1}</b><br>' +
                             '平均电流: {:.4f} A<br>'.format(seg_info['avg_current']) +
                             '实部: %{x:.4f} Ω<br>' +
                             '虚部: %{y:.4f} Ω<br>' +
                             '<extra></extra>'
            ))

            # 标记每段的起点
            fig.add_trace(go.Scatter(
                x=[nyquist_data['z_real'][0]],
                y=[nyquist_data['z_imag'][0]],
                mode='markers',
                name=f'段{seg_idx+1}起点',
                marker=dict(
                    size=14 if data_mode == 'averaged' else 12,
                    symbol=symbol,
                    color=color,
                    line=dict(color='black', width=2)
                ),
                showlegend=False,
                hovertemplate=f'<b>段{seg_idx+1} 起点</b><br>' +
                             '实部: %{x:.4f} Ω<br>' +
                             '虚部: %{y:.4f} Ω<br>' +
                             '<extra></extra>'
            ))

        # 更新布局
        # 根据数据模式显示不同标题
        data_mode_text = "平台平均数据" if data_mode == 'averaged' else "原始数据"
        fig.update_layout(
            title=f"所有满足条件的段Nyquist图对比（{data_mode_text}，共{len(valid_segments)}个段）<br>"
                  f"<sub>图例显示各段的平均电流值</sub>",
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

        st.plotly_chart(fig, use_container_width=True, key="all_segments_comparison")

    def _render_frequency_real_scatter(self, valid_segments: List[int]):
        """
        绘制频率-阻抗实部散点图

        Args:
            valid_segments: 有效的段索引列表
        """
        # 定义不同的标志符号
        symbols = ['circle', 'square', 'diamond', 'triangle-up',
                  'cross', 'x', 'star', 'pentagon', 'hexagram', 'hourglass']

        # 定义颜色
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
                  '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']

        # 创建图表
        fig = go.Figure()

        # 为每个段添加散点
        for i, seg_idx in enumerate(valid_segments):
            seg_info = self.segments[seg_idx]

            # 获取该段的原始数据
            segment_data, _ = self.processor.get_segment_data(seg_idx)

            frequency = segment_data['frequency'].values
            z_real = segment_data['z_real'].values

            color = colors[i % len(colors)]
            symbol = symbols[i % len(symbols)]

            # 添加散点
            fig.add_trace(go.Scatter(
                x=frequency,
                y=z_real,
                mode='markers',
                name=f"段{seg_idx+1} ({seg_info['avg_current']:.4f} A)",
                marker=dict(
                    size=6,
                    symbol=symbol,
                    color=color,
                    opacity=0.7
                ),
                hovertemplate=f'<b>段{seg_idx+1}</b><br>' +
                             '平均电流: {:.4f} A<br>'.format(seg_info['avg_current']) +
                             '频率: %{x:.2f} Hz<br>' +
                             '实部: %{y:.4f} Ω<br>' +
                             '<extra></extra>'
            ))

        # 更新布局
        fig.update_layout(
            title=f"频率-阻抗实部关系图（共{len(valid_segments)}个段）<br>"
                  f"<sub>X轴：EIS频率反馈，Y轴：EIS阻抗实部，图例显示各段的平均电流值</sub>",
            xaxis_title="EIS频率反馈 (Hz)",
            yaxis_title="EIS阻抗实部 (Ω)",
            template='plotly_white',
            height=600,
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

        st.plotly_chart(fig, use_container_width=True, key="frequency_real_scatter")

    # ==================== 新增：等效电路拟合功能 ====================

    @property
    def fitting_results(self):
        """获取拟合结果"""
        return st.session_state.fitting_results

    @fitting_results.setter
    def fitting_results(self, value):
        """设置拟合结果"""
        st.session_state.fitting_results = value

    @property
    def fitter(self):
        """获取拟合器"""
        return st.session_state.fitter

    @fitter.setter
    def fitter(self, value):
        """设置拟合器"""
        st.session_state.fitter = value

    def render_fitting_control(self):
        """拟合控制面板"""
        st.markdown("### ⚡ 等效电路拟合")
        st.markdown("**Randles 电路模型**: Rs + (Rct || CPE) + W")

        # 确保已经检测到段
        if not self.segments:
            st.warning("⚠️ 请先在'📁 原始数据分析'标签页中上传文件并检测段")
            st.info("💡 拟合功能基于已检测到的段进行，每个段将单独拟合")
            return

        st.info(f"✅ 当前已检测到 {len(self.segments)} 个段，将对每个段分别拟合")

        # 文件选择模式
        mode = st.radio(
            "数据处理模式",
            ["拟合当前文件的段", "批量拟合目录中所有文件的段"],
            horizontal=True
        )

        if mode == "拟合当前文件的段":
            col1, col2 = st.columns([3, 1])

            with col1:
                st.markdown("#### 当前文件信息")
                if self.processor and self.processor.data is not None:
                    st.write(f"**数据点数**: {len(self.processor.data)}")
                    st.write(f"**检测到的段**: {len(self.segments)}")

                # 添加预处理和拟合参数配置
                with st.expander("🔧 数据预处理配置", expanded=True):
                    # 初始化session_state
                    if 'preprocess_config' not in st.session_state:
                        st.session_state.preprocess_config = {
                            'max_points': 5000,
                            'use_downsampling': True,
                            'frequency_bin_size': 0.02,
                            'drop_first': 0,
                            'drop_last': 0,
                            'use_freq_filter': False,
                            'min_frequency': 0.001,
                            'max_frequency': 1000000.0
                        }

                    config = st.session_state.preprocess_config

                    # 第一行：降采样设置
                    col1, col2 = st.columns(2)

                    with col1:
                        st.markdown("**降采样设置**")
                        config['max_points'] = st.number_input(
                            "最大数据点数",
                            min_value=100,
                            max_value=20000,
                            value=config['max_points'],
                            step=500,
                            help="降采样到指定点数。值越大保留越多数据，拟合越精确但速度越慢"
                        )
                        config['use_downsampling'] = st.checkbox(
                            "启用降采样",
                            value=config['use_downsampling'],
                            help="取消勾选以保留所有原始数据点（最精确，最慢）"
                        )

                    with col2:
                        st.markdown("**频率处理设置**")
                        config['frequency_bin_size'] = st.slider(
                            "频率分箱大小 (对数坐标)",
                            min_value=0.01,
                            max_value=0.20,
                            value=config['frequency_bin_size'],
                            step=0.01,
                            help="相近频率的分箱大小。值越小保留越多频率细节"
                        )

                        drop_col1, drop_col2 = st.columns(2)
                        with drop_col1:
                            config['drop_first'] = st.number_input(
                                "去除前N个点",
                                min_value=0,
                                max_value=10,
                                value=config['drop_first'],
                                step=1,
                                help="去除高频感性点。通常为0"
                            )
                        with drop_col2:
                            config['drop_last'] = st.number_input(
                                "去除后N个点",
                                min_value=0,
                                max_value=10,
                                value=config['drop_last'],
                                step=1,
                                help="去除低频噪声点。通常为0"
                            )

                    # 第二行：频率范围筛选
                    st.markdown("**频率范围筛选**")
                    config['use_freq_filter'] = st.checkbox(
                        "启用频率范围筛选",
                        value=config['use_freq_filter'],
                        help="只保留指定频率范围内的数据。通常不启用"
                    )

                    if config['use_freq_filter']:
                        freq_col1, freq_col2 = st.columns(2)
                        with freq_col1:
                            # 确保值在有效范围内
                            min_val = max(config['min_frequency'], 1e-6)
                            config['min_frequency'] = st.number_input(
                                "最小频率 (Hz)",
                                min_value=1e-6,
                                max_value=1e6,
                                value=min_val,
                                format="%.6f"
                            )
                        with freq_col2:
                            config['max_frequency'] = st.number_input(
                                "最大频率 (Hz)",
                                min_value=1e-6,
                                max_value=1e6,
                                value=config['max_frequency'],
                                format="%.1f"
                            )
                    else:
                        # 未启用筛选时，设置为全范围（使用有效默认值）
                        config['min_frequency'] = 1e-6
                        config['max_frequency'] = 1e6

                    # 第三行：快速预设
                    st.markdown("---")
                    st.markdown("**⚡ 快速预设**")
                    preset_col1, preset_col2, preset_col3, preset_col4 = st.columns(4)

                    with preset_col1:
                        if st.button("🎯 最高精度", use_container_width=True):
                            st.session_state.preprocess_config.update({
                                'max_points': 20000,
                                'use_downsampling': False,
                                'frequency_bin_size': 0.01,
                                'drop_first': 0,
                                'drop_last': 0,
                                'use_freq_filter': False
                            })
                            st.rerun()

                    with preset_col2:
                        if st.button("⚖️ 推荐设置", use_container_width=True):
                            st.session_state.preprocess_config.update({
                                'max_points': 5000,
                                'use_downsampling': True,
                                'frequency_bin_size': 0.02,
                                'drop_first': 0,
                                'drop_last': 0,
                                'use_freq_filter': False
                            })
                            st.rerun()

                    with preset_col3:
                        if st.button("🚀 快速拟合", use_container_width=True):
                            st.session_state.preprocess_config.update({
                                'max_points': 2000,
                                'use_downsampling': True,
                                'frequency_bin_size': 0.05,
                                'drop_first': 1,
                                'drop_last': 1,
                                'use_freq_filter': True,
                                'min_frequency': 0.01,
                                'max_frequency': 100000.0
                            })
                            st.rerun()

                    with preset_col4:
                        if st.button("🔧 自定义", use_container_width=True):
                            # 不做任何更改，用户自定义
                            pass

                    # 显示当前设置的说明
                    st.markdown("---")
                    if not config['use_downsampling'] and config['max_points'] >= 10000:
                        st.info("✅ **最高精度模式**：保留所有原始数据点，拟合最精确但速度最慢")
                    elif config['max_points'] >= 5000 and config['frequency_bin_size'] <= 0.02:
                        st.success("⚖️ **推荐设置**：精度与速度的良好平衡")
                    elif config['max_points'] <= 2000 or config['frequency_bin_size'] >= 0.05:
                        st.warning("🚀 **快速拟合模式**：数据经过较多处理，拟合速度较快但精度可能降低")
                    else:
                        st.info("🔧 **自定义设置**：根据您的需求调整")

                # 使用智能优化算法（无需选择，已优化为最佳方法）
                st.session_state.optimization_method = 'smart'
                st.info("💡 使用高精度智能优化算法：差分进化 (5000次迭代, 种群35) + 多起点局部精修 (10起点, ±15%扰动)")

            with col2:
                if st.button("🚀 拟合当前文件的所有段", type="primary", use_container_width=True):
                    self.fit_current_segments()

        else:
            # 批量拟合
            st.markdown("#### 批量拟合设置")

            data_dir = st.text_input(
                "数据目录",
                value="数据处理结果",
                help="包含 *-eis.csv 文件的目录"
            )

            col1, col2, col3 = st.columns(3)
            with col1:
                platform_variance = st.number_input(
                    "平台内最大波动 (Hz)",
                    min_value=1.0,
                    max_value=50.0,
                    value=5.0,
                    step=1.0,
                    key='fit_platform_variance'
                )
            with col2:
                min_platform_length = st.number_input(
                    "最小平台长度",
                    min_value=10,
                    max_value=500,
                    value=100,
                    step=10,
                    key='fit_min_platform_length'
                )
            with col3:
                platform_drop_threshold = st.number_input(
                    "平台间下降阈值 (Hz)",
                    min_value=1.0,
                    max_value=50.0,
                    value=5.0,
                    step=1.0,
                    key='fit_platform_drop_threshold'
                )

            if st.button("🚀 批量拟合所有文件", type="primary", use_container_width=True):
                self.fit_batch_all_segments(data_dir, platform_variance, min_platform_length, platform_drop_threshold)

        # 显示拟合结果摘要
        if self.fitting_results:
            st.markdown("---")
            self.display_fitting_summary()

    def fit_current_segments(self):
        """拟合当前文件的所有段"""
        try:
            with st.spinner(f"正在拟合 {len(self.segments)} 个段..."):
                # 获取预处理配置参数
                preprocess_config = st.session_state.get('preprocess_config', {
                    'max_points': 5000,
                    'use_downsampling': True,
                    'frequency_bin_size': 0.02,
                    'drop_first': 0,
                    'drop_last': 0,
                    'use_freq_filter': False,
                    'min_frequency': 1e-6,
                    'max_frequency': 1e6
                })

                optimization_method = st.session_state.get('optimization_method', 'auto')

                # 创建拟合器（使用预处理配置参数）
                self.fitter = EISCircuitFitter(
                    max_points=preprocess_config['max_points'],
                    drop_first=preprocess_config['drop_first'],
                    drop_last=preprocess_config['drop_last'],
                    frequency_bin_size=preprocess_config['frequency_bin_size'],
                    use_downsampling=preprocess_config['use_downsampling'],
                    min_frequency=preprocess_config['min_frequency'],
                    max_frequency=preprocess_config['max_frequency'],
                    use_smart_optimizer=True
                )

                # 显示优化方法信息
                if optimization_method == 'auto':
                    st.info("🤖 使用自动寻优算法（尝试多种方法，选择最优）...")
                elif optimization_method == 'smart':
                    st.info("🧠 使用高精度智能优化算法（5000次迭代 + 10起点精修）...")
                elif optimization_method == 'hybrid':
                    st.info("🔄 使用混合优化：智能优化 + impedance 精修...")
                else:
                    st.info("📊 使用传统方法拟合...")

                # 拟合所有段（使用选择的优化方法）
                results = []
                for seg_idx in range(len(self.processor.segments)):
                    try:
                        seg_data, _ = self.processor.get_segment_data(seg_idx)
                        freqs = seg_data['frequency'].values
                        Z_real = seg_data['z_real'].values
                        Z_imag = seg_data['z_imag'].values
                        segment_info = self.processor.segments[seg_idx]

                        result = self.fitter.fit_segment_data(
                            freqs, Z_real, Z_imag,
                            optimization_method=optimization_method,
                            segment_info=segment_info,  # 传递段信息（包含平台数据）
                            use_platform_averaging=False  # 禁用平台平均，使用改进的全局预处理
                        )
                        result.segment_idx = seg_idx
                        result.segment_info = segment_info.copy()
                        result.current_value = result.segment_info.get('avg_current', 0.0)
                        result.file_name = "current_file"

                        results.append(result)

                    except Exception as e:
                        logger.error(f"段 {seg_idx} 拟合失败: {str(e)}")

                # 保存到 session state
                self.fitting_results = results

                # 统计结果
                success_count = sum(1 for r in results if r.fitting_status == 'success')
                failed_count = len(results) - success_count

                st.success(f"✅ 拟合完成！")
                col1, col2, col3 = st.columns(3)
                col1.metric("总段数", len(results))
                col2.metric("成功", success_count, delta_color="normal")
                col3.metric("失败", failed_count, delta_color="inverse" if failed_count > 0 else "normal")

                # 显示优化方法说明
                with st.expander("📖 查看优化方法说明"):
                    if optimization_method == 'auto':
                        st.markdown("""
                        **🤖 自动寻优（推荐）**：

                        - **原理**：自动尝试多种优化方法，选择RMSE最小的结果
                        - **尝试的方法**：
                          1. 🧠 **神经网络预测**（最快，毫秒级响应）
                          2. 🧠 智能优化（差分进化）
                          3. 📊 传统单次拟合
                          4. 📊 传统多起点拟合
                        - **优点**：
                          - 无需手动选择优化方法
                          - 自动找到最优拟合结果
                          - 最大化拟合成功率
                          - **神经网络方法速度极快且准确度高**
                        - **适用场景**：不确定哪种方法最好，或希望自动获得最佳结果
                        - **输出**：会显示每种方法的RMSE和最终选择的方法
                        """)
                        st.info("💡 提示：如果已训练神经网络模型（neural_fitter_model.pth），自动寻优会优先使用神经网络预测，速度最快且精度最高！")
                    elif optimization_method == 'smart':
                        st.markdown("""
                        **🧠 智能优化（差分进化）**：

                        - **原理**：模拟生物进化过程，通过变异、交叉、选择等操作搜索全局最优解
                        - **优点**：
                          - 全局搜索能力强，不容易陷入局部最优
                          - 不需要梯度信息
                          - 适合复杂的非线性优化问题
                        - **适用场景**：拟合困难、初始值不确定的情况
                        """)
                    elif optimization_method == 'hybrid':
                        st.markdown("""
                        **🔄 混合优化**：

                        - **步骤1**：使用差分进化进行全局优化，找到较好的初始解
                        - **步骤2**：使用 impedance 库的局部优化算法进行精修
                        - **优点**：结合了全局搜索和局部优化的优势
                        - **适用场景**：需要高精度拟合的情况
                        """)
                    else:
                        st.markdown("""
                        **📊 传统方法（impedance 库）**：

                        - **原理**：使用 impedance 库的标准拟合算法
                        - **优点**：计算速度快，结果可复现
                        - **适用场景**：初始值比较确定的情况
                        """)

        except Exception as e:
            st.error(f"❌ 拟合失败: {str(e)}")
            import traceback
            st.error(traceback.format_exc())

    def fit_batch_all_segments(self, data_dir, platform_variance, min_platform_length, platform_drop_threshold):
        """批量拟合所有文件"""
        try:
            from pathlib import Path

            data_path = Path(data_dir)
            if not data_path.exists():
                st.error(f"❌ 目录不存在: {data_dir}")
                return

            # 发现文件
            files = EISCircuitFitter.discover_eis_files(data_path)

            if not files:
                st.warning(f"⚠️ 在 {data_dir} 中未找到匹配的文件 (*-eis.csv)")
                return

            st.info(f"📁 发现 {len(files)} 个文件，准备批量拟合...")

            # 创建拟合器
            self.fitter = EISCircuitFitter()

            # 批量拟合
            with st.spinner(f"正在批量拟合 {len(files)} 个文件..."):
                results = self.fitter.fit_batch_files(
                    files,
                    platform_variance=platform_variance,
                    min_platform_length=min_platform_length,
                    platform_drop_threshold=platform_drop_threshold,
                    use_platform_averaging=True  # 启用平台内频率平均
                )

            # 保存到 session state
            self.fitting_results = results

            # 统计结果
            success_count = sum(1 for r in results if r.fitting_status == 'success')
            failed_count = len(results) - success_count

            st.success(f"✅ 批量拟合完成！")
            col1, col2, col3 = st.columns(3)
            col1.metric("总段数", len(results))
            col2.metric("成功", success_count)
            col3.metric("失败", failed_count)

        except Exception as e:
            st.error(f"❌ 批量拟合失败: {str(e)}")
            import traceback
            st.error(traceback.format_exc())

    def display_fitting_summary(self):
        """显示拟合结果摘要"""
        st.markdown("#### 📊 拟合结果摘要")

        # 创建摘要表格
        summary_df = FittingVisualizer.create_fitting_summary_table(self.fitting_results)

        st.dataframe(
            summary_df,
            use_container_width=True,
            hide_index=True
        )

        # 状态统计
        success_count = sum(1 for r in self.fitting_results if r.fitting_status == 'success')
        if success_count > 0:
            st.success(f"✅ {success_count} 个段拟合成功")
            st.info("👉 请切换到 '📊 拟合曲线对比' 和 '📋 参数表格与趋势' 标签页查看详细结果")

        failed_count = sum(1 for r in self.fitting_results if r.fitting_status == 'failed')
        if failed_count > 0:
            with st.expander("⚠️ 查看失败的拟合"):
                for result in self.fitting_results:
                    if result.fitting_status == 'failed':
                        st.error(f"**{result.file_name} - 段{result.segment_idx + 1}**: {result.error_message}")

    def render_fitting_curves(self):
        """拟合曲线对比（使用分页避免内容过多）"""
        st.markdown("### 📊 拟合曲线对比")

        if not self.fitting_results:
            st.warning("⚠️ 请先在'⚡ 等效电路拟合'标签页中执行拟合")
            st.info("💡 完成拟合后，这里将显示原始数据和拟合曲线的对比图")
            return

        # 过滤出成功的结果
        successful_results = [r for r in self.fitting_results if r.fitting_status == 'success']

        if not successful_results:
            st.warning("⚠️ 没有成功的拟合结果")
            return

        st.info(f"共 {len(successful_results)} 个段的拟合结果")

        # 分页控制
        page_size = st.slider(
            "每页显示图数",
            min_value=2,
            max_value=10,
            value=6,
            step=2
        )

        total_pages = (len(successful_results) + page_size - 1) // page_size
        page = st.number_input(
            "页码",
            min_value=1,
            max_value=total_pages,
            value=1,
            step=1
        )

        start_idx = (page - 1) * page_size
        end_idx = min(start_idx + page_size, len(successful_results))
        page_results = successful_results[start_idx:end_idx]

        # 显示当前页信息
        st.caption(f"显示第 {start_idx + 1} - {end_idx} 个结果（共 {len(successful_results)} 个）")

        # 网格布局显示图（2列）
        for i in range(0, len(page_results), 2):
            cols = st.columns(2)

            for j in range(2):
                idx = i + j
                if idx < len(page_results):
                    with cols[j]:
                        self.render_single_fitting_curve(page_results[idx])

    def render_single_fitting_curve(self, result: FittingResult):
        """绘制单个拟合结果的曲线"""
        # 标题
        seg_info = result.segment_info
        title = (f"段{result.segment_idx + 1} - {result.file_name}<br>"
                f"电流: {result.current_value:.2f} A | "
                f"{seg_info.get('num_platforms', 0)} 个平台 | "
                f"频率: {seg_info.get('start_freq', 0):.1f} - {seg_info.get('end_freq', 0):.1f} Hz")

        # 绘制图（如果存在平均数据则优先显示）
        averaged_data = getattr(result, 'averaged_data', None)
        fig = FittingVisualizer.plot_nyquist_with_fit(
            result.original_data,
            result.fitted_data,
            title=title,
            show_residua=False,
            averaged_data=averaged_data  # 传递平均后的数据（如果有）
        )

        st.plotly_chart(fig, use_container_width=True, key=f"fit_curve_{result.file_name}_{result.segment_idx}")

        # 显示参数
        with st.expander("📋 查看拟合参数"):
            col1, col2 = st.columns(2)

            with col1:
                st.markdown("**电路参数**:")
                for param_name, (value, error) in result.parameters.items():
                    st.metric(param_name, f"{value:.6f}", delta=f"± {error:.6f}")

            with col2:
                st.markdown("**质量指标**:")
                for metric_name, metric_value in result.quality_metrics.items():
                    st.metric(metric_name, f"{metric_value:.6f}")

    def render_parameters_and_trends(self):
        """参数表格和趋势图"""
        st.markdown("### 📋 参数表格与趋势")

        if not self.fitting_results:
            st.warning("⚠️ 请先在'⚡ 等效电路拟合'标签页中执行拟合")
            return

        # 过滤出成功的结果
        successful_results = [r for r in self.fitting_results if r.fitting_status == 'success']

        if not successful_results:
            st.warning("⚠️ 没有成功的拟合结果")
            return

        # 使用子标签页分开展示
        subtab1, subtab2 = st.tabs(["📋 参数表格", "📈 参数趋势"])

        with subtab1:
            self.render_parameters_table(successful_results)

        with subtab2:
            self.render_parameter_trends(successful_results)

    def render_parameters_table(self, results: List[FittingResult]):
        """参数表格"""
        st.markdown("#### 等效电路参数表格")

        # 转换为 DataFrame
        df = self.fitter.results_to_dataframe(results)

        # 选择要显示的列
        display_columns = [
            'file_name', 'segment_idx', 'current', 'num_platforms',
            'Rs', 'Rs_error', 'Rct', 'Rct_error',
            'CPE_Q', 'CPE_Q_error', 'CPE_n', 'CPE_n_error',
            'W_sigma', 'W_sigma_error', 'W_n', 'W_n_error',
            'rmse', 'r_squared', 'fitting_status'
        ]

        df_display = df[[col for col in display_columns if col in df.columns]]

        # 重命名列
        column_renames = {
            'file_name': '文件名',
            'segment_idx': '段编号',
            'current': '电流 (A)',
            'num_platforms': '平台数',
            'Rs': 'Rs (Ω)',
            'Rs_error': 'Rs 误差',
            'Rct': 'Rct (Ω)',
            'Rct_error': 'Rct 误差',
            'CPE_Q': 'CPE_Q',
            'CPE_Q_error': 'CPE_Q 误差',
            'CPE_n': 'CPE_n',
            'CPE_n_error': 'CPE_n 误差',
            'W_sigma': 'W_sigma',
            'W_sigma_error': 'W_sigma 误差',
            'W_n': 'W_n',
            'W_n_error': 'W_n 误差',
            'rmse': 'RMSE',
            'r_squared': 'R²',
            'fitting_status': '状态'
        }

        df_display = df_display.rename(columns=column_renames)

        # 显示表格
        st.dataframe(
            df_display,
            use_container_width=True,
            hide_index=True
        )

        # 【新增】显示质量指标对比（原始数据 vs 处理后数据）
        with st.expander("📊 质量指标详细对比（原始数据 vs 处理后数据）"):
            st.markdown("**质量指标说明**:")
            st.info("- **原始数据指标**: 反映拟合曲线与真实数据的吻合度，这是最重要的指标")
            st.info("- **处理后数据指标**: 用于评估拟合算法的收敛性，供诊断参考")

            # 创建对比表格
            metrics_data = []
            for result in results:
                if result.fitting_status == 'success' and result.quality_metrics:
                    row = {
                        '文件名': result.file_name,
                        '段编号': result.segment_idx,
                        '电流 (A)': f"{result.current_value:.4f}"
                    }

                    # 原始数据指标
                    if result.quality_metrics:
                        row['RMSE (原始数据)'] = f"{result.quality_metrics.get('rmse', 0):.6f}"
                        row['MAE (原始数据)'] = f"{result.quality_metrics.get('mae', 0):.6f}"
                        row['R² (原始数据)'] = f"{result.quality_metrics.get('r_squared', 0):.6f}"
                    else:
                        row['RMSE (原始数据)'] = "N/A"
                        row['MAE (原始数据)'] = "N/A"
                        row['R² (原始数据)'] = "N/A"

                    # 处理后数据指标
                    if hasattr(result, 'quality_metrics_processed') and result.quality_metrics_processed:
                        row['RMSE (处理后)'] = f"{result.quality_metrics_processed.get('rmse', 0):.6f}"
                        row['MAE (处理后)'] = f"{result.quality_metrics_processed.get('mae', 0):.6f}"
                        row['R² (处理后)'] = f"{result.quality_metrics_processed.get('r_squared', 0):.6f}"

                        # 计算差异
                        rmse_orig = result.quality_metrics.get('rmse', 0)
                        rmse_proc = result.quality_metrics_processed.get('rmse', 0)
                        if rmse_proc > 0:
                            diff_pct = ((rmse_orig - rmse_proc) / rmse_proc) * 100
                            row['差异 (%)'] = f"{diff_pct:+.2f}%"
                        else:
                            row['差异 (%)'] = "N/A"
                    else:
                        row['RMSE (处理后)'] = "N/A"
                        row['MAE (处理后)'] = "N/A"
                        row['R² (处理后)'] = "N/A"
                        row['差异 (%)'] = "N/A"

                    metrics_data.append(row)

            if metrics_data:
                df_metrics = pd.DataFrame(metrics_data)
                st.dataframe(
                    df_metrics,
                    use_container_width=True,
                    hide_index=True
                )

                # 汇总统计
                st.markdown("**汇总统计**:")
                successful_results = [r for r in results if r.fitting_status == 'success' and r.quality_metrics]

                if successful_results:
                    avg_rmse_original = np.mean([r.quality_metrics.get('rmse', 0) for r in successful_results])
                    avg_r2_original = np.mean([r.quality_metrics.get('r_squared', 0) for r in successful_results])

                    metric_col1, metric_col2, metric_col3 = st.columns(3)
                    with metric_col1:
                        st.metric("平均 RMSE (原始数据)", f"{avg_rmse_original:.6f} Ω")
                    with metric_col2:
                        st.metric("平均 R² (原始数据)", f"{avg_r2_original:.6f}")
                    with metric_col3:
                        st.metric("成功拟合数", f"{len(successful_results)}/{len(results)}")

                    # 检查是否有处理后数据指标
                    has_processed = any(hasattr(r, 'quality_metrics_processed') and r.quality_metrics_processed for r in successful_results)
                    if has_processed:
                        avg_rmse_processed = np.mean([
                            r.quality_metrics_processed.get('rmse', 0)
                            for r in successful_results
                            if hasattr(r, 'quality_metrics_processed') and r.quality_metrics_processed
                        ])
                        st.info(f"💡 平均 RMSE 对比: 原始数据 = {avg_rmse_original:.6f} Ω, 处理后数据 = {avg_rmse_processed:.6f} Ω")
            else:
                st.warning("没有可用的质量指标数据")

        # 导出按钮
        col1, col2, col3 = st.columns(3)

        with col1:
            # CSV 导出（UTF-8 with BOM，适用于 Excel）
            csv = df_display.to_csv(index=False, encoding='utf-8-sig')
            st.download_button(
                "📥 下载 CSV (UTF-8)",
                csv,
                "fitting_parameters.csv",
                "text/csv; charset=utf-8-sig",
                key='download_csv'
            )

        with col2:
            # CSV 导出（GBK 编码，适用于旧版 Excel）
            try:
                csv_gbk = df_display.to_csv(index=False, encoding='gbk', errors='ignore')
                st.download_button(
                    "📥 下载 CSV (GBK)",
                    csv_gbk,
                    "fitting_parameters_gbk.csv",
                    "text/csv; charset=gbk",
                    key='download_csv_gbk'
                )
            except Exception as e:
                st.warning("GBK 导出失败")

        with col3:
            # Excel 导出
            import io
            buffer = io.BytesIO()
            with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
                df_display.to_excel(writer, index=False)
            buffer.seek(0)
            st.download_button(
                "📥 下载 Excel",
                buffer,
                "fitting_parameters.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key='download_excel'
            )

    def render_parameter_trends(self, results: List[FittingResult]):
        """参数趋势图（支持选择x轴）"""
        st.markdown("#### 等效电路参数趋势图")

        # 转换为 DataFrame
        df = self.fitter.results_to_dataframe(results)

        # 检查是否有工况数据
        condition_columns = []
        if self.processor and self.processor.condition_columns:
            condition_columns = self.processor.condition_columns

        # 获取可用的x轴选项
        x_axis_options = ['current'] + condition_columns
        x_axis_labels = {'current': '电流 (A)'}
        for col in condition_columns:
            x_axis_labels[col] = col

        # 选择x轴
        col1, col2 = st.columns([1, 2])
        with col1:
            x_axis = st.selectbox(
                "选择X轴",
                options=x_axis_options,
                format_func=lambda x: x_axis_labels.get(x, x),
                index=0
            )

        with col2:
            # 选择要绘制的参数
            params_to_plot = st.multiselect(
                "选择要绘制的参数",
                ['Rs', 'Rct', 'CPE_Q', 'CPE_n', 'W_sigma', 'W_n'],
                default=['Rs', 'Rct', 'CPE_Q']
            )

        if not params_to_plot:
            st.warning("请至少选择一个参数")
            return

        # 绘制趋势图（传入x_axis参数）
        fig = FittingVisualizer.plot_parameter_trends(df, params_to_plot, x_axis=x_axis)

        # 调整布局，增加子图间距（注意：vertical_spacing 在 make_subplots 中设置）
        n_params = len(params_to_plot)
        n_cols = min(2, n_params)
        n_rows = (n_params + n_cols - 1) // n_cols

        # 只更新高度和 hovermode，不设置 vertical_spacing
        fig.update_layout(
            height=400 * n_rows,  # 增加每行高度
            hovermode='closest'
        )

        st.plotly_chart(fig, use_container_width=True)

        # 显示解释
        with st.expander("💡 参数解释"):
            st.markdown("""
            **Randles 电路模型参数**:

            - **Rs (Ω)**: 溶液电阻/欧姆电阻，高频截距，代表质子交换膜和接触电阻
            - **Rct (Ω)**: 电荷传递电阻，半圆直径，代表电极反应动力学
            - **CPE_Q**: 常相位元件系数，与双电层电容相关
            - **CPE_n**: 常相位元件指数（0-1），n=1 时为理想电容
            - **W_sigma**: Warburg 系数，代表扩散传质阻力
            - **W_n**: Warburg 指数，通常为 0.5
            """)


def main():
    """主函数"""
    dashboard = EISNyquistDashboard()
    dashboard.render()


if __name__ == "__main__":
    main()
