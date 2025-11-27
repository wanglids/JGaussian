import jittor as jt
from jittor.dataset import Dataset
from scene_stgs.cameras import Camera
import numpy as np
from utils.graphics_utils import fov2focal, focal2fov
from utils.graphics_utils import focal2fov

def PILtoJittor(pil_image, resolution = None):
    if resolution is not None:
        pil_image = pil_image.resize(resolution)
    resized_image = jt.array(np.array(pil_image),dtype='float32') / 255.0
    if len(resized_image.shape) == 3:
        return resized_image.permute(2, 0, 1)
    else:
        return resized_image.unsqueeze(dim=-1).permute(2, 0, 1)


class FourDGSdataset(Dataset):
    def __init__(self, dataset, args, dataset_type):
        super().__init__()
        self.dataset = dataset
        self.args = args
        self.dataset_type = dataset_type

    def collate_batch(self, batch):
        cameras = []
        for cam in batch:
            cameras.append(cam)
        return cameras


    def __getitem__(self, index):
        try:
            image, flow, w2c, focal, time, per_time = self.dataset[index]
            R,T = w2c

            image =PILtoJittor(image)
            flow =PILtoJittor(flow)
            

            width = image.shape[2]
            height = image.shape[1]

            focal_length_x = focal[0]
            focal_length_y = focal[1]

            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)

        except:
            caminfo = self.dataset[index]
            image = caminfo.image
            flow = caminfo.flow

            image =PILtoJittor(image)
            flow =PILtoJittor(flow)
            
            R = caminfo.R
            T = caminfo.T
            FovX = caminfo.FovX
            FovY = caminfo.FovY
            time = caminfo.time

            focal = caminfo.focal
            per_time = caminfo.per_time
            
        return Camera(colmap_id=index,R=R,T=T,FoVx=FovX,FoVy=FovY,image=image,flow=flow,focal = focal,gt_alpha_mask=None,image_name=f"{index}",uid=index,time=time,per_time = per_time)


    def __len__(self):
        
        return len(self.dataset)
