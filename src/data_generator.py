import numpy as np
import pandas as pd

from src.config import CSV_PATH, DATA_DIR, RANDOM_STATE


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def generate_production_data(n_rows: int = 2500) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_STATE)

    materials = ["Aluminium", "Steel", "Titanium"]
    machines = ["CNC-01", "CNC-02", "CNC-03"]

    material = rng.choice(materials, size=n_rows, p=[0.45, 0.35, 0.20])
    machine_id = rng.choice(machines, size=n_rows, p=[0.40, 0.35, 0.25])

    spindle_speed_rpm = rng.normal(6500, 1200, n_rows).clip(3000, 10000)
    feed_rate_mm_min = rng.normal(420, 110, n_rows).clip(150, 750)
    cutting_depth_mm = rng.normal(1.8, 0.45, n_rows).clip(0.5, 3.2)
    coolant_flow_l_min = rng.normal(9.0, 2.0, n_rows).clip(3.0, 15.0)

    time_index = np.arange(n_rows)
    tool_wear_percent = (
        10
        + 0.035 * time_index
        + rng.normal(0, 6, n_rows)
    ).clip(0, 100)

    material_temp_factor = np.select(
        [material == "Aluminium", material == "Steel", material == "Titanium"],
        [-5, 4, 9],
    )

    material_vibration_factor = np.select(
        [material == "Aluminium", material == "Steel", material == "Titanium"],
        [-0.4, 0.3, 0.8],
    )

    machine_vibration_factor = np.select(
        [machine_id == "CNC-01", machine_id == "CNC-02", machine_id == "CNC-03"],
        [-0.2, 0.15, 0.35],
    )

    temperature_c = (
        35
        + 0.0035 * spindle_speed_rpm
        + 0.020 * feed_rate_mm_min
        + 5.5 * cutting_depth_mm
        - 1.8 * coolant_flow_l_min
        + 0.18 * tool_wear_percent
        + material_temp_factor
        + rng.normal(0, 5, n_rows)
    ).clip(25, 130)

    vibration_mm_s = (
        0.8
        + 0.0065 * feed_rate_mm_min
        + 1.15 * cutting_depth_mm
        + 0.045 * tool_wear_percent
        + material_vibration_factor
        + machine_vibration_factor
        + rng.normal(0, 0.6, n_rows)
    ).clip(0.2, 16)

    spindle_load_percent = (
        25
        + 0.006 * feed_rate_mm_min
        + 12 * cutting_depth_mm
        + 0.25 * tool_wear_percent
        + np.where(material == "Titanium", 12, 0)
        + np.where(material == "Steel", 6, 0)
        + rng.normal(0, 7, n_rows)
    ).clip(10, 100)

    surface_roughness_ra = (
        0.35
        + 0.0032 * feed_rate_mm_min
        + 0.018 * tool_wear_percent
        + 0.18 * vibration_mm_s
        + 0.12 * cutting_depth_mm
        + np.where(material == "Titanium", 0.45, 0)
        + rng.normal(0, 0.25, n_rows)
    ).clip(0.2, 8)

    defect_score = (
        -5.2
        + 0.040 * (temperature_c - 70)
        + 0.38 * (vibration_mm_s - 5)
        + 0.045 * (tool_wear_percent - 45)
        + 0.030 * (spindle_load_percent - 65)
        + 0.70 * (surface_roughness_ra - 2.5)
        + np.where(material == "Titanium", 0.45, 0)
        + np.where(machine_id == "CNC-03", 0.25, 0)
    )

    defect_probability = sigmoid(defect_score)
    defect = rng.binomial(1, defect_probability)

    timestamps = pd.date_range(
        start="2026-01-01 06:00:00",
        periods=n_rows,
        freq="min",
    )

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "machine_id": machine_id,
            "material": material,
            "spindle_speed_rpm": spindle_speed_rpm.round(0).astype(int),
            "feed_rate_mm_min": feed_rate_mm_min.round(1),
            "cutting_depth_mm": cutting_depth_mm.round(2),
            "coolant_flow_l_min": coolant_flow_l_min.round(2),
            "tool_wear_percent": tool_wear_percent.round(1),
            "vibration_mm_s": vibration_mm_s.round(2),
            "spindle_load_percent": spindle_load_percent.round(1),
            "temperature_c": temperature_c.round(1),
            "surface_roughness_ra": surface_roughness_ra.round(2),
            "defect_probability_simulated": defect_probability.round(3),
            "defect": defect,
        }
    )

    return df


def save_production_data(n_rows: int = 2500) -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_production_data(n_rows=n_rows)
    df.to_csv(CSV_PATH, index=False)
    return df


if __name__ == "__main__":
    data = save_production_data()
    print(f"Generated {len(data)} rows of production data.")
    print(f"Saved to: {CSV_PATH}")


