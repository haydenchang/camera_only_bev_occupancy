from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# nuScenes
NUSCENES_ROOT = Path(r"C:\DS\TPV\nuScenes")
NUSCENES_VERSION = "v1.0-trainval"

# Outputs
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
RESULTS_DIR = PROJECT_ROOT / "results"
REPORTS_DIR = PROJECT_ROOT / "reports"
