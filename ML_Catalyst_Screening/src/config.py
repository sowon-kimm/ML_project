from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

CATALYSIS_HUB_GRAPHQL = "https://api.catalysis-hub.org/graphql"

RAW_HER_PATH = RAW_DIR / "cathub_her.csv"
FEATURE_PATH = PROCESSED_DIR / "her_features.csv"
GENERATED_PATH = PROCESSED_DIR / "generated_candidates.csv"
METRICS_PATH = REPORT_DIR / "model_metrics.csv"
PRIORITY_PATH = REPORT_DIR / "priority_list.csv"


def ensure_dirs() -> None:
    for path in [RAW_DIR, PROCESSED_DIR, MODEL_DIR, REPORT_DIR]:
        path.mkdir(parents=True, exist_ok=True)
