import torch

from diffusion import Diffusion
from unet import UNet
from utils import save_tensor

img_size = 64
grid_size = 16

device = 'cuda' if torch.cuda.is_available() else 'cpu'

diffusion = Diffusion(device)
model = UNet().to(device)
model.load_state_dict(torch.load('model.pt', weights_only=True))

steps = [1, 5, 20, 100]

for i in steps:
	images = diffusion.sampling(model, n_samples=grid_size**2, img_size=img_size, seed=1, n_steps=i)
	save_tensor(images, grid_size, save_dir="generated", name=f'{i}_steps')