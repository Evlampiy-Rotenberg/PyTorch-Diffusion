import torch

class Diffusion:
	def __init__(self, device, T=100, beta_start=0.03, beta_end=0.1):
		self.T = T
		self.device = device
		self.betas = torch.linspace(beta_start, beta_end, T).to(device)
		self.alphas = 1. - self.betas
		self.alpha_bar = torch.cumprod(self.alphas, dim=0)

	def train_step(self, model, x0):
		t = torch.randint(1, self.T, (x0.shape[0],), device=self.device)
		alpha_bar = self.alpha_bar[t].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)

		eps = torch.randn_like(x0)
		xt = alpha_bar.sqrt() * x0 + (1 - alpha_bar).sqrt() * eps
		eps_pred = model(xt, t/self.T)

		loss = ((eps_pred - eps)**2).mean()

		return loss

	def sampling(self, model, n_samples=64, img_size=64, n_steps=50, eta=1.0, seed=None):
		model.eval()

		timesteps = torch.linspace(self.T - 1, 0, n_steps, device=self.device)
		timesteps = timesteps.round().long()

		if seed is not None: torch.manual_seed(seed)
		x = torch.randn([n_samples, 3, img_size, img_size], device=self.device)

		with torch.no_grad():
			for i in range(n_steps):
				t = torch.full((n_samples,), timesteps[i], device=self.device)
				alpha_bar_t = self.alpha_bar[t].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)

				eps_pred = model(x, t / self.T)
				x0_pred = (x - (1 - alpha_bar_t).sqrt() * eps_pred) / (alpha_bar_t).sqrt()

				if i < n_steps - 1:
					t_next = torch.full((n_samples,), timesteps[i + 1], device=self.device)
					alpha_bar_t_next = self.alpha_bar[t_next].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)

					sigma = eta * ((1 - alpha_bar_t_next) / (1 - alpha_bar_t)).sqrt() * (1 - alpha_bar_t / alpha_bar_t_next).sqrt()
					coef = (1 - alpha_bar_t_next - sigma**2).sqrt()
					noise = torch.randn_like(x)

					x = (alpha_bar_t_next).sqrt() * x0_pred + coef * eps_pred + sigma * noise
				else:
					x = x0_pred

		model.train()
		torch.seed()
		return x
