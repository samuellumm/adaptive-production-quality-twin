import pandas as pd
from sqlalchemy import create_engine, text

from src.config import CSV_PATH, DATABASE_URL, DATABASE_PATH, DATA_DIR


def get_engine():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return create_engine(DATABASE_URL)


def initialize_database() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"CSV file not found at {CSV_PATH}. Run: python -m src.data_generator"
        )

    df = pd.read_csv(CSV_PATH)
    engine = get_engine()

    with engine.begin() as connection:
        df.to_sql(
            "production_runs",
            connection,
            if_exists="replace",
            index=False,
        )


def load_production_data() -> pd.DataFrame:
    if not DATABASE_PATH.exists():
        initialize_database()

    engine = get_engine()

    query = "SELECT * FROM production_runs"

    with engine.connect() as connection:
        df = pd.read_sql(text(query), connection)

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


if __name__ == "__main__":
    initialize_database()
    loaded_df = load_production_data()
    print(f"Database initialized at: {DATABASE_PATH}")
    print(f"Loaded {len(loaded_df)} rows from database.")