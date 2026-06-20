import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def line_chart(df: pd.DataFrame, y_column: str, title: str):
    return px.line(
        df,
        x="timestamp",
        y=y_column,
        color="machine_id",
        title=title,
    )


def histogram(df: pd.DataFrame, x_column: str, title: str):
    return px.histogram(
        df,
        x=x_column,
        color="defect",
        nbins=40,
        title=title,
        barmode="overlay",
    )


def defect_rate_by_category(df: pd.DataFrame, category: str, title: str):
    grouped = (
        df.groupby(category)["defect"]
        .mean()
        .reset_index()
        .rename(columns={"defect": "defect_rate"})
    )

    grouped["defect_rate_percent"] = grouped["defect_rate"] * 100

    return px.bar(
        grouped,
        x=category,
        y="defect_rate_percent",
        title=title,
        text="defect_rate_percent",
    )


def confusion_matrix_chart(confusion_matrix_values: list[list[int]]):
    labels = ["Good", "Defect"]

    fig = px.imshow(
        confusion_matrix_values,
        x=labels,
        y=labels,
        text_auto=True,
        title="Confusion Matrix",
        labels=dict(x="Predicted", y="Actual", color="Count"),
    )

    return fig


def feature_importance_chart(importance_df: pd.DataFrame, top_n: int = 10):
    top_features = importance_df.head(top_n).copy()
    top_features["feature"] = (
        top_features["feature"]
        .str.replace("numeric__", "", regex=False)
        .str.replace("categorical__", "", regex=False)
    )

    return px.bar(
        top_features.sort_values("importance", ascending=True),
        x="importance",
        y="feature",
        orientation="h",
        title=f"Top {top_n} Model Feature Importances",
    )


def risk_gauge(defect_probability: float):
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=defect_probability * 100,
            number={"suffix": "%"},
            title={"text": "Predicted Defect Probability"},
            gauge={
                "axis": {"range": [0, 100]},
                "steps": [
                    {"range": [0, 25], "color": "lightgray"},
                    {"range": [25, 55], "color": "gray"},
                    {"range": [55, 100], "color": "darkgray"},
                ],
                "threshold": {
                    "line": {"width": 4},
                    "thickness": 0.75,
                    "value": 55,
                },
            },
        )
    )

    return fig