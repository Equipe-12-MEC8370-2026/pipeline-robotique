"""
Testing Depth Pro 2 from Apple research team
"""
from functools import partial

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from depth_pro_2 import DepthPro2, load_rgb, upright
from depth_pro_2.model import to_normalized_tensor
from depth_pro_2.network.fov import FOVEstimator

from PIL import Image

# apple/DepthPro2-S, -B, -L or -H; bfloat16 is how the models run on a GPU.
model = DepthPro2.from_pretrained("apple/DepthPro2-S", precision=torch.bfloat16)
# The focal length estimator all sizes share, for photos and videos without a focal length.
weights = hf_hub_download("apple/DepthPro2-focal", "model.safetensors")
model.fov = FOVEstimator(torch.bfloat16)
model.fov.load_state_dict(load_file(weights))
model = model.to("cuda").eval()
transform = partial(to_normalized_tensor, device=torch.device("cuda"))

# f_px is the focal length recorded in the photo, or None.
image, f_px = load_rgb("../../../assets/images/christopher_profiles_alu.jpg")
depth = model.infer(transform(image), f_px=f_px)["depth"]  # meters, (H, W)

# normaliser profondeur
depth_np = (depth / depth.max() * 255).cpu().numpy()

im = Image.fromarray(depth_np)
im = im.convert(mode="L")
im.save("../temp/output.jpg", quality=95)