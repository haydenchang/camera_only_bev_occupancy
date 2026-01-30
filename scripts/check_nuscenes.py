from nuscenes.nuscenes import NuScenes

def main():
    dataroot = 'C:/DS/TPV/nuScenes/'
    version = "v1.0-trainval"

    nusc = NuScenes(version=version, dataroot = dataroot, verbose = True)

    print("\n=== BASIC STATS ===")
    print("Scenes:", len(nusc.scene))
    print("Samples:", len(nusc.sample))
    print("SampleData:", len(nusc.sample_data))
    print("Calibrated sensors:", len(nusc.calibrated_sensor))
    print("Ego poses:", len(nusc.ego_pose))

    first_scene = nusc.scene[0]
    print("\n=== FIRST SCENE ===")
    print("scene name:", first_scene["name"])
    print("first sample token:", first_scene["first_sample_token"])

    sample = nusc.get("sample", first_scene["first_sample_token"])
    print("\n=== SAMPLE KEYS ===")
    print("sample keys:", list(sample.keys()))
    print("available sensors in sample['data']:", list(sample['data'].keys()))

    cam_front = sample["data"].get("CAM_FRONT", None)
    lidar_top = sample["data"].get("LIDAR_TOP", None)
    print("\nCAM_FRONT token exists:", cam_front is not None)
    print("LIDAR_TOP token exists:", lidar_top is not None)

if __name__ == "__main__":
    main()