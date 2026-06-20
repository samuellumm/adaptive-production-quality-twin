import json

import pandas as pd
import streamlit as st

from src.config import (
    CSV_PATH,
    DATABASE_PATH,
    FEATURE_IMPORTANCE_PATH,
    METRICS_PATH,
    MODEL_PATH,
)
from src.data_generator import save_production_data
from src.database import initialize_database, load_production_data
from src.model_training import train_quality_model
from src.prediction import predict_quality
from src.recommendations import generate_recommendations
from src.visualization import (
    confusion_matrix_chart,
    defect_rate_by_category,
    feature_importance_chart,
    histogram,
    line_chart,
    risk_gauge,
)


st.set_page_config(
    page_title="Adaptive Production Quality Twin",
    page_icon="🏭",
    layout="wide",
)


def ensure_project_artifacts_exist() -> None:
    if not CSV_PATH.exists():
        save_production_data(n_rows=2500)

    if not DATABASE_PATH.exists():
        initialize_database()

    if not MODEL_PATH.exists() or not METRICS_PATH.exists() or not FEATURE_IMPORTANCE_PATH.exists():
        train_quality_model()


@st.cache_data
def get_data() -> pd.DataFrame:
    return load_production_data()


@st.cache_data
def get_metrics() -> dict:
    with open(METRICS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def get_feature_importance() -> pd.DataFrame:
    return pd.read_csv(FEATURE_IMPORTANCE_PATH)


def show_header():
    st.title("Adaptive Production Quality Twin")
    st.caption(
        "A compact industrial data-science prototype for adaptive production, "
        "quality prediction, and process recommendations."
    )


def production_overview_page(df: pd.DataFrame):
    show_header()

    st.subheader("Production Overview")

    total_parts = len(df)
    defect_rate = df["defect"].mean() * 100
    avg_temp = df["temperature_c"].mean()
    avg_vibration = df["vibration_mm_s"].mean()
    avg_tool_wear = df["tool_wear_percent"].mean()

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric("Produced Parts", f"{total_parts:,}")
    col2.metric("Defect Rate", f"{defect_rate:.1f}%")
    col3.metric("Avg. Temperature", f"{avg_temp:.1f} °C")
    col4.metric("Avg. Vibration", f"{avg_vibration:.2f} mm/s")
    col5.metric("Avg. Tool Wear", f"{avg_tool_wear:.1f}%")

    st.divider()

    col_left, col_right = st.columns(2)

    with col_left:
        st.plotly_chart(
            line_chart(df, "temperature_c", "Temperature Trend by Machine"),
            use_container_width=True,
        )

    with col_right:
        st.plotly_chart(
            line_chart(df, "vibration_mm_s", "Vibration Trend by Machine"),
            use_container_width=True,
        )

    st.subheader("Sample Production Data")
    st.dataframe(df.head(50), use_container_width=True)


def process_data_explorer_page(df: pd.DataFrame):
    show_header()

    st.subheader("Process Data Explorer")

    machine_filter = st.multiselect(
        "Select machines",
        options=sorted(df["machine_id"].unique()),
        default=sorted(df["machine_id"].unique()),
    )

    material_filter = st.multiselect(
        "Select materials",
        options=sorted(df["material"].unique()),
        default=sorted(df["material"].unique()),
    )

    filtered_df = df[
        (df["machine_id"].isin(machine_filter))
        & (df["material"].isin(material_filter))
    ]

    st.write(f"Showing {len(filtered_df):,} production runs.")

    col_left, col_right = st.columns(2)

    with col_left:
        st.plotly_chart(
            histogram(filtered_df, "tool_wear_percent", "Tool Wear Distribution"),
            use_container_width=True,
        )

        st.plotly_chart(
            defect_rate_by_category(
                filtered_df,
                "machine_id",
                "Defect Rate by Machine",
            ),
            use_container_width=True,
        )

    with col_right:
        st.plotly_chart(
            histogram(filtered_df, "spindle_load_percent", "Spindle Load Distribution"),
            use_container_width=True,
        )

        st.plotly_chart(
            defect_rate_by_category(
                filtered_df,
                "material",
                "Defect Rate by Material",
            ),
            use_container_width=True,
        )


def ml_model_page():
    show_header()

    st.subheader("Machine Learning Model Performance")

    metrics = get_metrics()
    importance_df = get_feature_importance()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", f"{metrics['accuracy']:.3f}")
    col2.metric("Precision", f"{metrics['precision']:.3f}")
    col3.metric("Recall", f"{metrics['recall']:.3f}")
    col4.metric("F1 Score", f"{metrics['f1_score']:.3f}")

    st.caption(
        f"Training samples: {metrics['n_train']} | "
        f"Test samples: {metrics['n_test']} | "
        f"Overall defect rate: {metrics['defect_rate_total'] * 100:.1f}%"
    )

    col_left, col_right = st.columns(2)

    with col_left:
        st.plotly_chart(
            confusion_matrix_chart(metrics["confusion_matrix"]),
            use_container_width=True,
        )

    with col_right:
        st.plotly_chart(
            feature_importance_chart(importance_df, top_n=10),
            use_container_width=True,
        )

    st.subheader("Feature Importance Table")
    st.dataframe(importance_df, use_container_width=True)


def digital_twin_page():
    show_header()

    st.subheader("Digital Twin Simulation")

    st.write(
        "Adjust the production parameters below. The model predicts the defect risk "
        "and the expert system suggests possible corrective actions."
    )

    col_left, col_right = st.columns([1, 1])

    with col_left:
        machine_id = st.selectbox("Machine", ["CNC-01", "CNC-02", "CNC-03"])
        material = st.selectbox("Material", ["Aluminium", "Steel", "Titanium"])

        spindle_speed_rpm = st.slider(
            "Spindle Speed [rpm]",
            min_value=3000,
            max_value=10000,
            value=6500,
            step=100,
        )

        feed_rate_mm_min = st.slider(
            "Feed Rate [mm/min]",
            min_value=150,
            max_value=750,
            value=420,
            step=10,
        )

        cutting_depth_mm = st.slider(
            "Cutting Depth [mm]",
            min_value=0.5,
            max_value=3.2,
            value=1.8,
            step=0.1,
        )

        coolant_flow_l_min = st.slider(
            "Coolant Flow [L/min]",
            min_value=3.0,
            max_value=15.0,
            value=9.0,
            step=0.5,
        )

    with col_right:
        tool_wear_percent = st.slider(
            "Tool Wear [%]",
            min_value=0.0,
            max_value=100.0,
            value=35.0,
            step=1.0,
        )

        vibration_mm_s = st.slider(
            "Vibration [mm/s]",
            min_value=0.2,
            max_value=16.0,
            value=4.5,
            step=0.1,
        )

        spindle_load_percent = st.slider(
            "Spindle Load [%]",
            min_value=10.0,
            max_value=100.0,
            value=60.0,
            step=1.0,
        )

        temperature_c = st.slider(
            "Temperature [°C]",
            min_value=25.0,
            max_value=130.0,
            value=70.0,
            step=1.0,
        )

    input_data = {
        "spindle_speed_rpm": spindle_speed_rpm,
        "feed_rate_mm_min": feed_rate_mm_min,
        "cutting_depth_mm": cutting_depth_mm,
        "coolant_flow_l_min": coolant_flow_l_min,
        "tool_wear_percent": tool_wear_percent,
        "vibration_mm_s": vibration_mm_s,
        "spindle_load_percent": spindle_load_percent,
        "temperature_c": temperature_c,
        "machine_id": machine_id,
        "material": material,
    }

    prediction_result = predict_quality(input_data)
    defect_probability = prediction_result["defect_probability"]
    risk_class = prediction_result["risk_class"]

    st.divider()

    result_col1, result_col2 = st.columns([1, 1])

    with result_col1:
        st.plotly_chart(
            risk_gauge(defect_probability),
            use_container_width=True,
        )

    with result_col2:
        if risk_class == "Good":
            st.success(f"Quality Status: {risk_class}")
        elif risk_class == "Warning":
            st.warning(f"Quality Status: {risk_class}")
        else:
            st.error(f"Quality Status: {risk_class}")

        st.metric(
            "Predicted Defect Probability",
            f"{defect_probability * 100:.1f}%",
        )

        st.subheader("Expert Recommendations")

        recommendations = generate_recommendations(
            input_data=input_data,
            defect_probability=defect_probability,
        )

        for recommendation in recommendations:
            st.write(f"- {recommendation}")

    st.subheader("Current Digital Twin Input State")
    st.json(input_data)


def project_architecture_page():
    show_header()

    st.subheader("Project Architecture")

    st.markdown(
        """
        This prototype follows a compact industrial data pipeline:

        1. **Production Data Generation**  
           Simulated CNC production runs with process parameters, sensor values, and quality outcomes.

        2. **Database Layer**  
           Production data is stored in a local SQLite database through SQLAlchemy.

        3. **Machine Learning Layer**  
           A Random Forest model predicts defect risk from production parameters and sensor signals.

        4. **Digital Twin Simulation**  
           Users can adjust production parameters and immediately see predicted quality risk.

        5. **Expert Recommendation Layer**  
           Rule-based recommendations translate model results into possible process actions.
        """
    )

    st.code(
        """
production data
    ↓
SQLite database
    ↓
ML training pipeline
    ↓
quality prediction model
    ↓
Streamlit dashboard
    ↓
digital twin simulation + expert recommendations
        """,
        language="text",
    )

    st.subheader("Why this project exists")

    st.write(
        "The goal is to demonstrate how mechanical engineering process knowledge "
        "can be combined with software development, data science, machine learning, "
        "and adaptive production systems."
    )


def main():
    ensure_project_artifacts_exist()

    df = get_data()

    page = st.sidebar.radio(
        "Navigation",
        [
            "Production Overview",
            "Process Data Explorer",
            "ML Model Performance",
            "Digital Twin Simulation",
            "Project Architecture",
        ],
    )

    st.sidebar.divider()

    st.sidebar.write("Project stack:")
    st.sidebar.write("- Python")
    st.sidebar.write("- Streamlit")
    st.sidebar.write("- pandas")
    st.sidebar.write("- scikit-learn")
    st.sidebar.write("- SQLAlchemy")
    st.sidebar.write("- SQLite")
    st.sidebar.write("- Plotly")

    if page == "Production Overview":
        production_overview_page(df)
    elif page == "Process Data Explorer":
        process_data_explorer_page(df)
    elif page == "ML Model Performance":
        ml_model_page()
    elif page == "Digital Twin Simulation":
        digital_twin_page()
    elif page == "Project Architecture":
        project_architecture_page()


if __name__ == "__main__":
    main()