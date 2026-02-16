import torch
from utils import save_tensor

class Diffusion:
	def __init__(self, device, T=1000, beta_start=1e-4, beta_end=0.01):
		self.T = T
		self.device = device
		self.betas = torch.linspace(beta_start, beta_end, T).to(device)
		self.alphas = 1. - self.betas
		self.alpha_bar = torch.cumprod(self.alphas, dim=0)

	def train_step(self, model, x0):
		t = torch.randint(0, self.T, (x0.shape[0],), device=self.device)

		alpha_bar_t = self.alpha_bar[t]
		alpha_bar_t_img = alpha_bar_t.view(-1, 1, 1, 1)

		eps = torch.randn_like(x0)
		xt = alpha_bar_t_img.sqrt() * x0 + (1 - alpha_bar_t_img).sqrt() * eps
		eps_pred = model(xt, alpha_bar_t)

		loss = ((eps_pred - eps)**2).mean()

		return loss

	def sampling(self, model, n_samples=64, img_size=64, n_steps=50, eta=1.0, seed=None):
		model.eval()

		timesteps = torch.linspace(self.T - 1, 0, n_steps + 1, device=self.device)[:-1]
		timesteps = timesteps.round().long()

		if seed is not None: torch.manual_seed(seed)
		with torch.no_grad():
			rand = torch.randn([n_samples, 3, img_size, img_size], device=self.device)
			x = rand.clone()

			for i in range(n_steps):
				t = torch.full((n_samples,), timesteps[i], device=self.device)

				alpha_bar_t = self.alpha_bar[t]
				alpha_bar_t_img = alpha_bar_t.view(-1, 1, 1, 1)

				eps_pred = model(x, alpha_bar_t)

				x0_pred = (x - (1 - alpha_bar_t_img).sqrt() * eps_pred) / (alpha_bar_t_img).sqrt()
				#x0_pred = x0_pred.clamp(-1, 1)

				if i < n_steps - 1:
					t_next = torch.full((n_samples,), timesteps[i + 1], device=self.device)
					alpha_bar_t_next = self.alpha_bar[t_next].view(-1, 1, 1, 1)

					sigma = eta * ((1 - alpha_bar_t_next) / (1 - alpha_bar_t_img)).sqrt() * (1 - alpha_bar_t_img / alpha_bar_t_next).sqrt()
					coef = (1 - alpha_bar_t_next - sigma**2).sqrt()
					noise = torch.randn_like(x)
					
					x = (alpha_bar_t_next).sqrt() * x0_pred + coef * eps_pred + sigma * noise
				else:
					x = x0_pred

				#save_tensor(eps_pred, 8, save_dir="test", name=f'{i}_step_x')

		model.train()
		torch.seed()
		return x
