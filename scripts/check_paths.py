import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.utils.paths import PROJECT_ROOT, NUSCENES_ROOT, ARTIFACTS_DIR

print("PROJECT_ROOT:", PROJECT_ROOT)
print("NUSCENES_ROOT exists:", NUSCENES_ROOT.exists(), NUSCENES_ROOT)
print("ARTIFACTS_DIR:", ARTIFACTS_DIR)
