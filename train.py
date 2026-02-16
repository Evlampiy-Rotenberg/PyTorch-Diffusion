import torch
from torchvision.datasets import CelebA
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from diffusion import Diffusion
from unet import UNet
from ema import EMA
from utils import save_tensor


img_size = 64
grid_size = 8

epochs = 10
learning_rate = 2e-4

device = 'cuda' if torch.cuda.is_available() else 'cpu'
diffusion = Diffusion(device)
model = UNet().to(device)

model.load_state_dict(torch.load('model.pt', weights_only=True))

optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
ema = EMA(model, 0.8)

transform = transforms.Compose([
	transforms.Resize((img_size, img_size)),
	transforms.ToTensor(),
	transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

dataset = CelebA(root='/data/CelebA', split='train', transform=transform, download=True)
dataloader = DataLoader(dataset, batch_size=128, shuffle=True)

for epoch in range(epochs):
	epoch_loss = 0
	for i, (img, _) in enumerate(tqdm(dataloader)):
		x0 = img.to(device)
		loss = diffusion.train_step(model, x0)

		optimizer.zero_grad()
		loss.backward()
		optimizer.step()
		ema.update(model)

		epoch_loss += loss.item()

		if (i + 1)%100 == 0:
			ema.apply_shadow(model)
			torch.save(model.state_dict(), 'model.pt')
			images = diffusion.sampling(model, n_samples=grid_size**2, img_size=img_size, seed=1, n_steps=20, eta=0)
			save_tensor(images, grid_size, save_dir="train_eta_0")
			images = diffusion.sampling(model, n_samples=grid_size**2, img_size=img_size, seed=1, n_steps=20, eta=1)
			save_tensor(images, grid_size, save_dir="train_eta_1")

	print(epoch_loss/len(dataloader))