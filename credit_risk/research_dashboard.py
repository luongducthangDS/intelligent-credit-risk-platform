"""Render the public, aggregate evidence from Home Credit cross-fitting."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


NAMES = {
    "rule": "Quy tắc trả góp / thu nhập",
    "application": "LightGBM · Hồ sơ",
    "relational": "LightGBM · Hồ sơ + lịch sử",
}
COLORS = {"rule": "#A26334", "application": "#526489", "relational": "#00746F"}
STYLES = {NAMES[model]: color for model, color in COLORS.items()}


def style(figure, *, title=None):
    return figure.update_layout(
        title=title, height=350, margin=dict(l=35, r=25, t=45, b=35),
        legend=dict(title_text="", orientation="h", y=-0.2), font=dict(color="#173753"),
    )


def render_research(evidence: dict) -> None:
    st.caption("Home Credit Default Risk · Đánh giá chéo 5 fold theo hồ sơ")
    ranking, review, diagnostics = st.tabs(["Xếp hạng rủi ro", "Tải rà soát", "Calibration và SHAP"])
    with ranking:
        scores = evidence["overall"]
        main = scores["relational"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Dự đoán ngoài mẫu", f"{evidence['rows']:,}")
        c2.metric("Tỷ lệ ca dương", f"{evidence['positives'] / evidence['rows']:.2%}")
        c3.metric("Average Precision", f"{main['ap']:.3f}")
        c4.metric("ROC-AUC", f"{main['roc_auc']:.3f}")
        summary = pd.DataFrame([
            {
                "Phương án": name,
                "AP ngoài mẫu": round(scores[model]["ap"], 4),
                "ROC-AUC ngoài mẫu": round(scores[model]["roc_auc"], 4),
                "Brier sau hiệu chỉnh": round(scores[model]["brier"], 5) if model != "rule" else None,
            }
            for model, name in NAMES.items()
        ])
        st.dataframe(summary, hide_index=True, width="stretch")
        points = pd.DataFrame([
            {"fold": f"Fold {fold['fold']}", "AP": fold["models"][model]["ap"], "Phương án": name}
            for fold in evidence["folds"] for model, name in NAMES.items()
        ])
        plot = px.line(points, x="fold", y="AP", color="Phương án", color_discrete_map=STYLES, markers=True,
                       labels={"fold": "Tập đánh giá ngoài", "AP": "Average Precision"})
        st.plotly_chart(style(plot, title="AP theo fold"), width="stretch")
        st.caption("Mỗi hồ sơ được dự đoán một lần bởi mô hình không thấy hồ sơ đó khi fit, dừng sớm hoặc hiệu chỉnh xác suất.")

    with review:
        options = {f"{r['capacity']:.0%}": r for r in evidence["capacity"]}
        choice = st.select_slider("Tỷ lệ hồ sơ đội rà soát có thể xử lý", list(options), value="10%")
        result = options[choice]["models"]
        main = result["relational"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Hồ sơ rà soát / phương án", f"{main['reviewed']:,}")
        c2.metric("Ca phát hiện · hồ sơ + lịch sử", f"{main['captured']:,}")
        c3.metric("Recall", f"{main['recall']:.1%}")
        c4.metric("Precision", f"{main['precision']:.1%}")
        st.dataframe(
            pd.DataFrame([
                {"Phương án": label, "Rà soát": result[model]["reviewed"], "Ca phát hiện": result[model]["captured"],
                 "Recall": f"{result[model]['recall']:.1%}", "Precision": f"{result[model]['precision']:.1%}",
                 "Lift": f"{result[model]['lift']:.2f}×"}
                for model, label in NAMES.items()
            ]), hide_index=True, width="stretch",
        )
        points = pd.DataFrame([
            {"Tải rà soát": row["capacity"], "Recall": row["models"][model]["recall"], "Phương án": label}
            for row in evidence["capacity"] for model, label in NAMES.items()
        ])
        plot = px.line(points, x="Tải rà soát", y="Recall", color="Phương án",
                       color_discrete_map=STYLES, markers=True)
        plot.add_vline(x=options[choice]["capacity"], line_dash="dot", line_color="#8294A6")
        plot.update_xaxes(tickformat=".0%")
        plot.update_yaxes(tickformat=".0%")
        st.plotly_chart(style(plot, title="Mức bao phủ ca dương theo năng lực rà soát"), width="stretch")
        st.caption("Trong mỗi fold, mọi phương án có cùng số lượt rà soát. Kịch bản đo hiệu quả ưu tiên offline.")

    with diagnostics:
        left, right = st.columns(2)
        with left:
            df = pd.DataFrame(r for r in evidence["calibration"] if r["model"] == "relational")
            df["Giai đoạn"] = df["kind"].map({"raw": "Trước hiệu chỉnh", "score": "Sau hiệu chỉnh"})
            plot = px.line(df, x="mean_risk", y="observed", color="Giai đoạn", markers=True, hover_data=["rows"],
                           color_discrete_sequence=["#526489", "#00746F"],
                           labels={"mean_risk": "Xác suất trung bình", "observed": "Tỷ lệ quan sát"})
            limit = max(df.mean_risk.max(), df.observed.max()) * 1.06
            plot.add_trace(go.Scatter(x=[0, limit], y=[0, limit], name="Đường lý tưởng",
                                      line=dict(dash="dot", color="#9AA9B8")))
            plot.update_xaxes(tickformat=".0%")
            plot.update_yaxes(tickformat=".0%")
            st.plotly_chart(style(plot, title="Độ tin cậy theo 10 nhóm xác suất"), width="stretch")
            brier = evidence["overall"]["relational"]
            st.caption(f"Brier trước {brier['brier_raw']:.5f} · sau {brier['brier']:.5f} · baseline tỷ lệ ca dương "
                       f"{evidence['overall']['prevalence_brier']:.5f}")
        with right:
            values = pd.DataFrame(evidence["explainability"]["importance"][:7][::-1])
            plot = px.bar(values, x="mean_abs_shap", y="feature", orientation="h", color_discrete_sequence=["#00746F"],
                          labels={"mean_abs_shap": "|SHAP| trung bình", "feature": ""})
            st.plotly_chart(style(plot, title="Đặc trưng có đóng góp lớn nhất"), width="stretch")
            st.caption(f"TreeSHAP trên {evidence['explainability']['sample_size']:,} hồ sơ ngoài mẫu. "
                       "Đóng góp được đo trên raw margin.")
