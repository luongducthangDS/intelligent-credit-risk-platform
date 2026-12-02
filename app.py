"""Read a completed run locally and explore portfolio, evaluation and policy."""

import json
from pathlib import Path

import duckdb
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from credit_risk.policy import policy_summary
from credit_risk.research_dashboard import render_research


ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
NAVY = "#183A5A"
TEAL = "#007F80"
ORANGE = "#C46724"

st.set_page_config(page_title="Intelligent Credit Risk", page_icon="📊", layout="wide")


@st.cache_data
def load_run(directory: Path) -> dict:
    frames = {}
    with duckdb.connect() as con:
        for name in ("holdout", "explanations"):
            frames[name] = con.execute(
                "SELECT * FROM read_parquet(?)", [str(directory / f"{name}.parquet")]
            ).df()
    for name in ("metrics", "quality"):
        frames[name] = json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))
    for name in ("segments", "calibration", "policy", "feature_importance"):
        frames[name] = pd.read_csv(directory / f"{name}.csv")
    return frames


def percent(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def chart_style(figure: go.Figure) -> go.Figure:
    return figure.update_layout(
        margin=dict(l=35, r=30, t=30, b=40),
        legend_title_text="",
        height=365,
        font=dict(color=NAVY),
    )


st.title("Intelligent Credit Risk")
runs = sorted(
    [
        item for item in REPORTS.iterdir()
        if item.is_dir() and not item.name.startswith(".") and (item / "metrics.json").is_file()
    ],
    reverse=True,
)
public_evidence = ROOT / "docs/home-credit-crossfit-evidence.json"
research_run = REPORTS / "home-credit-crossfit" / "evaluation.json"
if research_run.is_file():
    runs.insert(0, research_run)
elif public_evidence.is_file():
    runs.insert(0, public_evidence)
if not runs:
    st.info("Tạo báo cáo trước bằng lệnh trong README, rồi mở lại ứng dụng.")
    st.stop()

preferred_runs = ("home-credit-hf-enriched", "home-credit-hf")
default_index = 0 if runs[0].is_file() else next(
    (runs.index(REPORTS / name) for name in preferred_runs if REPORTS / name in runs), 0
)
run_path = st.sidebar.selectbox(
    "Lượt chạy", runs, index=default_index,
    format_func=lambda item: "Home Credit · OOF 5 fold" if item.is_file() else item.name,
)
if run_path.is_file():
    render_research(json.loads(run_path.read_text(encoding="utf-8")))
    st.stop()
data = load_run(run_path)
metrics = data["metrics"]
quality = data["quality"]
holdout = data["holdout"]
selected = metrics["selected_model"]
model_labels = (
    {"lightgbm": "LightGBM tinh chỉnh", "lightgbm_fixed": "LightGBM cố định"}
    if "lightgbm_tuning" in metrics else {}
)
uci = metrics["data_source"] == "uci_card_clients"
reference_score = metrics.get("reference_score", "annuity_to_income")
segment_field = f"{reference_score}_band"
segment_label = "Số dư sao kê / hạn mức" if uci else "Trả góp / thu nhập"
event_label = "Không trả đúng hạn" if uci else "Biến cố"
priority_label = "Rà soát ưu tiên" if uci else "Duyệt mô phỏng"
remainder_label = "Không trả đúng hạn ngoài nhóm ưu tiên" if uci else "Biến cố trong nhóm duyệt"
if uci:
    st.caption("UCI Default of Credit Card Clients · Dự báo nhãn không trả đúng hạn tháng tới.")

demo = metrics["data_source"] == "synthetic_demo"
if demo:
    st.warning("Demo trên dữ liệu mô phỏng. Các chỉ số chỉ minh họa quy trình.")
elif metrics["data_source"] == "home_credit_hf":
    st.caption("Home Credit Default Risk · Bản Hugging Face · Holdout chia stratified.")
elif not uci:
    st.caption("Home Credit Default Risk · Đánh giá offline trên holdout chia stratified.")

overview, evaluation, simulator = st.tabs(["Danh mục", "Đánh giá mô hình", "Mô phỏng rà soát" if uci else "Mô phỏng xét duyệt"])

with overview:
    apps = quality["mart_rows"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Khách hàng trong mart" if uci else "Hồ sơ trong mart", f"{apps:,}")
    c2.metric(f"{event_label} quan sát", percent(quality["target_events"] / apps))
    c3.metric("Hồ sơ holdout", f"{len(holdout):,}")
    selected_coverage = metrics["selected_policy"]["approval_rate"]
    c4.metric(
        "Rà soát theo ngưỡng khóa" if uci else "Duyệt theo ngưỡng khóa",
        percent(1 - selected_coverage if uci else selected_coverage),
    )

    st.subheader("Tỷ lệ không trả đúng hạn theo mức sử dụng hạn mức" if uci else "Khó khăn thanh toán theo gánh nặng trả góp")
    segments = data["segments"].copy()
    segments["upper"] = segments.wilson_high - segments.event_rate
    segments["lower"] = segments.event_rate - segments.wilson_low
    figure = px.bar(
        segments, x=segment_field, y="event_rate",
        color_discrete_sequence=[TEAL], error_y="upper", error_y_minus="lower",
        hover_data=["applications", "events"],
        labels={segment_field: segment_label, "event_rate": f"Tỷ lệ {event_label.lower()}"},
    )
    figure.update_yaxes(tickformat=".0%")
    st.plotly_chart(chart_style(figure), width="stretch")
    st.caption("Thanh sai số là khoảng Wilson 95%. Mẫu số ở mỗi cột là số hồ sơ trong nhóm.")
    with st.expander("Số dòng và kiểm tra chất lượng dữ liệu"):
        st.json(quality)

with evaluation:
    st.subheader("Benchmark trên cùng holdout")
    st.caption(f"Mô hình được chọn trên tập policy · {model_labels.get(selected, selected)}")
    model_table = []
    for name, model in metrics["models"].items():
        raw, calibrated = model["holdout_uncalibrated"], model["holdout_calibrated"]
        model_table.append(
            {
                "Mô hình": model_labels.get(name, name),
                "Average Precision": calibrated["average_precision"],
                "ROC-AUC": calibrated["roc_auc"],
                "KS": calibrated["ks"],
                "Brier gốc": raw["brier"],
                "Brier sau calibration": calibrated["brier"],
                "Recall rà soát": model["holdout_policy"]["review_recall"],
            }
        )
    st.dataframe(pd.DataFrame(model_table).round(4), hide_index=True, width="stretch")
    calibration, explanations = st.columns(2)
    with calibration:
        st.subheader("Calibration của mô hình được chọn")
        label = {"mean_probability": "Xác suất trung bình", "event_rate": "Tỷ lệ quan sát"}
        figure = px.line(
            data["calibration"], x="mean_probability", y="event_rate", color="model",
            markers=True, hover_data=["observations"], labels=label,
            color_discrete_sequence=[TEAL, ORANGE],
        )
        figure.add_trace(
            go.Scatter(x=[0, 1], y=[0, 1], name="Khớp hoàn toàn", line=dict(color=NAVY, dash="dot"))
        )
        figure.update_xaxes(tickformat=".0%")
        figure.update_yaxes(tickformat=".0%")
        st.plotly_chart(chart_style(figure), width="stretch")
    with explanations:
        st.subheader("Đặc trưng chi phối LightGBM")
        importance = data["feature_importance"].head(8).sort_values("mean_absolute_shap")
        figure = px.bar(
            importance, x="mean_absolute_shap", y="feature", color_discrete_sequence=[TEAL],
            labels={"mean_absolute_shap": "|SHAP| trung bình", "feature": "Đặc trưng"},
        )
        st.plotly_chart(chart_style(figure), width="stretch")

    with st.expander("Giải thích một hồ sơ trên máy"):
        local = data["explanations"]
        record_index = st.number_input(
            "Số thứ tự hồ sơ trong holdout", min_value=1, max_value=len(local), value=1, step=1
        )
        row = local.iloc[record_index - 1]
        contributions = row.drop(["application_id", "base_value", "raw_margin"])
        contributions = contributions.reindex(contributions.abs().sort_values(ascending=False).index)
        st.caption(
            f"Điểm gốc {row.base_value:.4f} + tổng đóng góp {contributions.sum():.4f} "
            f"= raw margin {row.raw_margin:.4f}. Raw margin thuộc LightGBM."
        )
        st.bar_chart(contributions.rename("Đóng góp"), horizontal=True)

with simulator:
    st.subheader("Đánh đổi giữa tải rà soát và rủi ro còn lại" if uci else "Đánh đổi giữa tỷ lệ duyệt và rủi ro")
    frozen = metrics["selected_policy"]
    reference = metrics["reference_policy"]
    fixed = st.checkbox("Dùng đúng ngưỡng đã khóa trên tập policy", value=True)
    threshold_column, lgd_column = st.columns(2)
    with threshold_column:
        threshold = st.slider(
            "Ngưỡng xác suất tối đa để theo dõi thường kỳ (%)" if uci else "Ngưỡng xác suất tối đa (%)",
            min_value=0.0, max_value=100.0, value=float(round(frozen["threshold"] * 100, 4)),
            step=0.01, format="%.2f%%", disabled=fixed,
        ) / 100
    with lgd_column:
        lgd = st.slider("LGD giả định (%)", 0, 100, 45, format="%d%%") / 100
    summary = policy_summary(holdout, frozen["threshold"] if fixed else threshold, lgd)
    rule = policy_summary(holdout, reference["threshold"], lgd, score=reference_score)

    c1, c2, c3, c4 = st.columns(4)
    priority_rate = 1 - summary["approval_rate"] if uci else summary["approval_rate"]
    priority_count = summary["applications"] - summary["approved"] if uci else summary["approved"]
    c1.metric(priority_label, percent(priority_rate), help=f"{priority_count:,} hồ sơ")
    c2.metric(remainder_label, percent(summary["approved_event_rate"]))
    c3.metric("Recall rà soát", percent(summary["review_recall"]))
    c4.metric("Tổn thất mô phỏng", f"{summary['simulated_loss']:,.0f}")
    if uci:
        st.caption(
            "Tổn thất minh họa của nhóm theo dõi thường kỳ dùng xác suất dự báo × LGD giả định "
            "× số dư sao kê tháng 9 làm đại diện cho mức phơi nhiễm. Đơn vị NTD."
        )
    else:
        st.caption(
            "Tổn thất dùng xác suất biến cố × LGD giả định × số tiền tín dụng làm EAD đại diện. "
            "Các giá trị theo đơn vị tiền nguồn và phục vụ so sánh kịch bản."
        )

    curve = data["policy"].dropna(subset=["approved_event_rate"]).copy()
    curve["display_rate"] = 1 - curve.approval_rate if uci else curve.approval_rate
    figure = px.line(
        curve, x="display_rate", y="approved_event_rate", hover_data=["threshold"],
        color_discrete_sequence=[TEAL],
        labels={"display_rate": priority_label, "approved_event_rate": remainder_label},
    )
    if summary["approved"]:
        figure.add_trace(go.Scatter(
            x=[priority_rate], y=[summary["approved_event_rate"]],
            mode="markers", name="Kịch bản đang xem", marker=dict(size=12, color=ORANGE),
        ))
    figure.update_xaxes(tickformat=".0%")
    figure.update_yaxes(tickformat=".0%")
    st.plotly_chart(chart_style(figure), width="stretch")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Chính sách": name,
                    priority_label: percent(1 - item["approval_rate"] if uci else item["approval_rate"]),
                    remainder_label: percent(item["approved_event_rate"]),
                    "Recall rà soát": percent(item["review_recall"]),
                    "Hồ sơ tốt vào rà soát": percent(item["good_review_rate"]),
                    "Tổn thất mô phỏng": round(item["simulated_loss"]),
                }
                for name, item in [("Điểm dự báo", summary), (f"Quy tắc {segment_label.lower()}", rule)]
            ]
        ),
        width="stretch", hide_index=True,
    )
    st.caption(
        "Cả hai ngưỡng được khóa trên tập policy. Hai chính sách có thể có tải rà soát khác nhau trên holdout."
    )
