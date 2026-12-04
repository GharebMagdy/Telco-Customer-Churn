"""تحميل وتنضيف الداتا. أي مكان محتاج الداتا يستخدم الدالة دي بس."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent          # فولدر المشروع
RAW_PATH = ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"
MODEL_DIR = ROOT / "model"


def load_clean_data(path: Path = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    # TotalCharges فيها مسافات فاضية (عملاء tenure=0) فبتتقري نص
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip(), errors="coerce").fillna(0)
    df["SeniorCitizen"] = df["SeniorCitizen"].map({1: "Yes", 0: "No"})
    return df


def split_xy(df: pd.DataFrame):
    X = df.drop(columns=["customerID", "Churn"])
    y = (df["Churn"] == "Yes").astype(int)
    return X, y