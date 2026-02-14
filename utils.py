import torch
from datetime import datetime
import torchvision.utils as vutils
import os

def save_tensor(tensor_images, nrow=8, save_dir="images", name=None):
	os.makedirs(save_dir, exist_ok=True)

	tensor_images = tensor_images * 0.5 + 0.5
	tensor_images = torch.clamp(tensor_images, 0, 1)

	if name == None: name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
	filename = f"{name}.png"
	save_path = os.path.join(save_dir, filename)

	vutils.save_image(tensor_images, save_path, nrow=nrow, padding=0)