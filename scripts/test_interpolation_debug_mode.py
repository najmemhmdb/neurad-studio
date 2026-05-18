from nerfstudio.utils import poses as pose_utils


inspected_camera = "back_camera"
time_offset = -0.050045



lidar_poses_list = []
lidar_times = []
for i in range(PANDASET_SEQ_LEN):
    front_cam = self.sequence.camera["front_camera"]
    front_cam2w = _pandaset_pose_to_matrix(front_cam.poses[i])
    front_cam_extrinsics = self.extrinsics["front_camera"]
    front_cam_extrinsics["position"] = front_cam_extrinsics["extrinsic"]["transform"]["translation"]
    front_cam_extrinsics["heading"] = front_cam_extrinsics["extrinsic"]["transform"]["rotation"]
    l2front_cam = _pandaset_pose_to_matrix(front_cam_extrinsics)
    l2w = torch.from_numpy(front_cam2w @ l2front_cam)
    lidar_poses_list.append(l2w)
    time = front_cam.timestamps[i]
    lidar_times.append(time)
lidar_poses = torch.stack(lidar_poses_list)
lidar_times = torch.tensor(lidar_times, dtype=torch.float64)
 

camera_poses = []
camera_times = []
for i in range(PANDASET_SEQ_LEN):
    curr_cam = self.sequence.camera[inspected_camera]
    pose = _pandaset_pose_to_matrix(curr_cam.poses[i])
    camera_poses.append(pose)
    camera_times.append(curr_cam.timestamps[i])
camera_poses = torch.tensor(np.array(camera_poses), dtype=torch.float64)
camera_times = torch.tensor(camera_times, dtype=torch.float64) 



extrinsics = self.extrinsics[inspected_camera]
extrinsics["position"] = extrinsics["extrinsic"]["transform"]["translation"]
extrinsics["heading"] = extrinsics["extrinsic"]["transform"]["rotation"]
l2cam = _pandaset_pose_to_matrix(extrinsics)
cam2l = np.linalg.inv(l2cam)


query_times = camera_times


torch.sum(query_times - camera_times)

interpolated_lidar = pose_utils.to4x4(pose_utils.vectorized_interpolate(lidar_poses, lidar_times, query_times, atol=0.0))

pred_camera_poses = interpolated_lidar @ cam2l


err = pred_camera_poses[:, :3, 3] - camera_poses[:, :3, 3].to(pred_camera_poses)
print("mean xyz error:", err.mean(dim=0)) 
print("max abs xyz error:", err.abs().max(dim=0).values) 
print("mean translation norm:", err.norm(dim=-1).mean()) 
print("max translation norm:", err.norm(dim=-1).max())







# from nerfstudio.utils import poses as pose_utils


# inspected_camera = "front_camera"
# front_camera_poses = []
# front_camera_times = []
# for i in range(PANDASET_SEQ_LEN):
#     curr_cam = self.sequence.camera["front_camera"]
#     pose = _pandaset_pose_to_matrix(curr_cam.poses[i])
#     front_camera_poses.append(pose)
#     front_camera_times.append(curr_cam.timestamps[i])
# front_camera_poses = torch.tensor(np.array(front_camera_poses), dtype=torch.float64)
# front_camera_times = torch.tensor(front_camera_times, dtype=torch.float64) 


# lidar_poses_list = []
# lidar_times = []
# for i in range(PANDASET_SEQ_LEN):
#     lidar = self.sequence.lidar
#     pose =  _pandaset_pose_to_matrix(lidar.poses[i])
#     lidar_poses_list.append(pose)
#     time = lidar.timestamps[i]
#     lidar_times.append(time)
# lidar_poses = torch.tensor(np.array(lidar_poses_list), dtype=torch.float64)
# lidar_times = torch.tensor(lidar_times, dtype=torch.float64)
 
# interpolated_front_camera_poses = pose_utils.to4x4(pose_utils.vectorized_interpolate(front_camera_poses, front_camera_times, lidar_times, atol=0.0))

# extrinsics = self.extrinsics[inspected_camera]
# extrinsics["position"] = extrinsics["extrinsic"]["transform"]["translation"]
# extrinsics["heading"] = extrinsics["extrinsic"]["transform"]["rotation"]
# l2cam = _pandaset_pose_to_matrix(extrinsics)
# l2w = interpolated_front_camera_poses @ torch.from_numpy(l2cam)
# err = l2w[:, :3, 3] - lidar_poses[:, :3, 3].to(l2w)
# print("mean xyz error:", err.mean(dim=0)) 
# print("max abs xyz error:", err.abs().max(dim=0).values) 
# print("mean translation norm:", err.norm(dim=-1).mean()) 
# print("max translation norm:", err.norm(dim=-1).max())
