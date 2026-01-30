from pathlib import Path
import numpy as np
import cv2

from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import LidarPointCloud
from nuscenes.utils.geometry_utils import view_points
from pyquaternion import Quaternion

from src.utils.paths import NUSCENES_ROOT, NUSCENES_VERSION, ARTIFACTS_DIR

def transform_pointcloud(pc: LidarPointCloud, rotation_q, translation):
    """
    Applies a rigid transform to point cloud in place:
    points_new = R * points + t
    where rotation_q is a quaternion (wxyz format as in nuScenes fields).
    """
    R = Quaternion(rotation_q).rotation_matrix
    t = np.array(translation).reshape(3, 1)
    pc.rotate(R)
    pc.translate(t)

def inverse_transform_pointcloud(pc: LidarPointCloud, rotation_q, translation):
    """
    Applies inverse of rigid transform defined by (rotation_q, translation):
    points_new = R^T * (points - t)
    """
    R = Quaternion(rotation_q).rotation_matrix
    t = np.array(translation).reshape(3, 1)
    pc.translate(-t)
    pc.rotate(R.T)

def project_lidar_to_cam_front(nusc: NuScenes, sample_token: str, out_path: Path):
    sample = nusc.get('sample', sample_token)

    cam_token = sample["data"]["CAM_FRONT"]
    lidar_token = sample["data"]["LIDAR_TOP"]

    cam_sd = nusc.get("sample_data", cam_token)
    lidar_sd = nusc.get("sample_data", lidar_token)

    # Load image
    img_path = Path(nusc.dataroot) / cam_sd["filename"]
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Failed to read image: {img_path}")

    H, W = img_bgr.shape[:2]

    lidar_path = Path(nusc.dataroot) / lidar_sd["filename"]
    pc = LidarPointCloud.from_file(str(lidar_path))

    # 1) Lidar -> ego
    lidar_cs = nusc.get("calibrated_sensor", lidar_sd["calibrated_sensor_token"])
    transform_pointcloud(pc, lidar_cs["rotation"], lidar_cs["translation"])

    # 2) Ego -> global
    lidar_pose = nusc.get("ego_pose", lidar_sd["ego_pose_token"])
    transform_pointcloud(pc, lidar_pose["rotation"], lidar_pose["translation"])

    # 3) Global -> ego
    cam_pose = nusc.get("ego_pose", cam_sd["ego_pose_token"])
    inverse_transform_pointcloud(pc, cam_pose["rotation"], cam_pose["translation"])

    # 4) Ego -> camera
    cam_cs = nusc.get("calibrated_sensor", cam_sd["calibrated_sensor_token"])
    inverse_transform_pointcloud(pc, cam_cs["rotation"], cam_cs["translation"])

    # pc.points is in camera frame, keep only XYZ
    pts_cam = pc.points[:3, :]

    # Filter points behind the camera
    in_front = pts_cam[2, :] > 0.1
    pts_cam = pts_cam[:, in_front]

    # Project to pixels using intrinsics
    K = np.array(cam_cs["camera_intrinsic"])
    pts_img = view_points(pts_cam, K, normalize=True)

    u = pts_img[0, :]
    v = pts_img[1, :]

    valid = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u = u[valid].astype(np.int32)
    v = v[valid].astype(np.int32)

    overlay = img_bgr.copy()
    for x, y in zip(u, v):
        cv2.circle(overlay, (x, y), 1, (0, 0, 255), thickness=-1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), overlay)

def main():
    out_dir = ARTIFACTS_DIR / "projections_check"
    out_dir.mkdir(parents=True, exist_ok=True)

    nusc = NuScenes(version = NUSCENES_VERSION, dataroot = str(NUSCENES_ROOT), verbose = False)

    scene = nusc.scene[0]
    tok = scene["first_sample_token"]
    tokens = []
    for _ in range(3):
        tokens.append(tok)
        sample = nusc.get("sample", tok)
        tok = sample["next"]
        if tok == "":
            break

    print("Using sample tokens:", tokens)
    for t in tokens:
        print(" ", t)

    for i, token in enumerate(tokens):
        out_path = out_dir / f"proj_{i}_{token[:8]}.png"
        project_lidar_to_cam_front(nusc, token, out_path)
        print("Wrote:", out_path)

if __name__ == "__main__":
    main()