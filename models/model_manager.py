import torch

name0 = torch.cuda.get_device_name(0)
name1 = torch.cuda.get_device_name(1)

GPU_5070 = 0 if "5070" in name0 else 1
GPU_3090 = 0 if "3090" in name0 else 1