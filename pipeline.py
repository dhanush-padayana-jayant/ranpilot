"""Run the SQL feature build in DuckDB and return a pandas DataFrame."""
import os
import duckdb
import pandas as pd

SQL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build_features.sql")

FEATURES = ["prb_util", "dl_throughput_mbps", "active_users",
            "prb_lag_1h", "prb_lag_24h", "prb_lag_168h",
            "prb_mean_24h", "prb_std_24h", "prb_mean_168h", "prb_z_to_date",
            "tput_per_user", "hour_sin", "hour_cos", "dow", "is_weekend", "cell_code"]


def build_features(kpis: pd.DataFrame) -> pd.DataFrame:
    con = duckdb.connect()
    con.register("kpis", kpis)
    df = con.execute(open(SQL_PATH).read()).df()
    con.close()
    df["cell_code"] = df["cell_id"].str.extract(r"(\d+)").astype(int)
    df["tput_per_user"] = df["tput_per_user"].fillna(0.0)
    return df
