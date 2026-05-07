from .base import BASE
import glob
from pathlib import Path
import os
import numpy as np
import torch
from configs.paths import dataset_root

class WORLDPOSE(BASE):
    def __init__(self, split='train', **kwargs):
        super(WORLDPOSE, self).__init__(**kwargs)
        assert split in ['train', 'validation']

        self.ds_name = 'worldpose'
        self.split = split
        self.dataset_path = os.path.join(dataset_root,'worldpose')

        # 80:20 training:validation split
        self.filestems = sorted([Path(f).stem for f in glob.glob(os.path.join(self.dataset_path, 'videos', '*.mp4'))])
        split_idx = int(len(self.filestems) * 0.8)
        if split == 'train':
            self.filestems = self.filestems[:split_idx]
        else:
            self.filestems = self.filestems[split_idx:]

        pose_files = [os.path.join(self.dataset_path, 'poses', f'{stem}.npz') for stem in self.filestems]
        camera_files = [os.path.join(self.dataset_path, 'cameras', f'{stem}.npz') for stem in self.filestems]
        self.poses_data = []
        self.cameras_data = []
        self.frames_sum = []
        for i in range(len(self.filestems)):
            # poses
            pose_file = pose_files[i]
            pose_data = np.load(pose_file, allow_pickle=True)
            self.poses_data.append({
                'global_orient': pose_data['global_orient'],
                'body_pose': pose_data['body_pose'],
                'transl': pose_data['transl'],
                'betas': pose_data['betas'],
            })

            # cameras
            camera_file = camera_files[i]
            camera_data = np.load(camera_file, allow_pickle=True)
            self.cameras_data.append({
                'K': camera_data['K'],
                'R': camera_data['R'],
                't': camera_data['t'],
            })

            # frames
            num_frames = len(pose_data['global_orient'][0])
            self.frames_sum.append(self.frames_sum[i - 1] 
            + num_frames if i > 0 else num_frames)
        
        self.frames_sum = np.array(self.frames_sum)
        
    def __len__(self):
        return self.frames_sum[-1];

    def get_raw_data(self, idx):
        video_idx = np.searchsorted(self.frames_sum, idx, side="right")
        frame_idx = idx - self.frames_sum[video_idx - 1] if video_idx > 0 else idx

        filestem = self.filestems[video_idx]
        img_path = os.path.join(self.dataset_path, 'frames_undistorted', filestem, f'{filestem}_{frame_idx:06d}.jpg')
        
        pose_data = self.poses_data[video_idx]
        betas = torch.from_numpy(pose_data['betas']);
        poses = torch.from_numpy(np.concatenate([pose_data['global_orient'][:, frame_idx, :], pose_data['body_pose'][:, frame_idx, :]], axis=1))
        transl = torch.from_numpy(pose_data['transl'][:, frame_idx, :])

        pnum = pose_data['global_orient'].shape[0]  # actual number of players

        cam_rot = torch.from_numpy(self.cameras_data[video_idx]['R'][frame_idx]).unsqueeze(0).repeat(pnum, 1, 1)
        cam_trans = torch.from_numpy(self.cameras_data[video_idx]['t'][frame_idx]).unsqueeze(0).repeat(pnum, 1)
        cam_intrinsics = torch.from_numpy(self.cameras_data[video_idx]['K'][frame_idx]).unsqueeze(0)

        raw_data={
                'img_path': img_path,
                'ds': 'worldpose',
                'pnum': pnum,
                'betas': betas.float(),
                'poses': poses.float(),
                'transl': transl.float(),
                'cam_rot': cam_rot.float(),
                'cam_trans': cam_trans.float(),
                'cam_intrinsics':cam_intrinsics.float(),
                '3d_valid': True,
                'detect_all_people':True
            }
        return raw_data