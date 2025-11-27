import jittor as jt
from jittor.dataset import Dataset
from scene_4dgs.cameras import Camera
import numpy as np
from utils.graphics_utils import fov2focal, focal2fov
from utils.camera_utils import loadCam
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
        # breakpoint()

        if self.dataset_type != "PanopticSports":
            try:
                image, w2c, time = self.dataset[index]
                R,T = w2c
                FovX = focal2fov(self.dataset.focal[0], image.size[0])
                FovY = focal2fov(self.dataset.focal[0], image.size[1])
                mask=None
            except:
                caminfo = self.dataset[index]
                image = caminfo.image
                R = caminfo.R
                T = caminfo.T
                FovX = caminfo.FovX
                FovY = caminfo.FovY
                time = caminfo.time
    
                mask = caminfo.mask

            image =PILtoJittor(image)

            return Camera(colmap_id=index,R=R,T=T,FoVx=FovX,FoVy=FovY,image=image,gt_alpha_mask=None,
                              image_name=f"{index}",uid=index,time=time,
                              mask=mask)
        else:
            return self.dataset[index]

    def __len__(self):
        
        return len(self.dataset)
