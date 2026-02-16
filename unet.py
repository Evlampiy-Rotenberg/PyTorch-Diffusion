import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class UNet(nn.Module):
	def __init__(self, in_channels=3, out_channels=3, emb_channels=64):
		super(UNet, self).__init__()
		self.emb_channels = emb_channels

		self.down1 = self.conv_block(in_channels + emb_channels, 64)
		self.down2 = self.conv_block(64 + emb_channels, 128)
		self.down3 = self.conv_block(128 + emb_channels, 256)
		self.down4 = self.conv_block(256 + emb_channels, 512)

		self.bottleneck = self.conv_block(512 + emb_channels, 1024)
		
		self.decoder4 = self.upconv_block(1024 + emb_channels, 512)
		self.decoder3 = self.upconv_block(512 + emb_channels + 512, 256)
		self.decoder2 = self.upconv_block(256 + emb_channels + 256, 128)
		self.decoder1 = self.upconv_block(128 + emb_channels + 128, 64)
		
		self.final_conv = nn.Conv2d(64 + emb_channels + 64, out_channels, kernel_size=1, bias=False)


	def conv_block(self, in_channels, out_channels):
		return nn.Sequential(
			nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
			nn.SELU(inplace=True),
			nn.GroupNorm(8, out_channels),
			nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
			nn.SELU(inplace=True)
		)

	def upconv_block(self, in_channels, out_channels):
		return nn.Sequential(
			nn.Conv2d(in_channels, out_channels*4, kernel_size=3, padding=1),
			nn.SELU(inplace=True),
			nn.GroupNorm(8, out_channels*4),
			nn.PixelShuffle(2),
		)

	def forward(self, x, abt):
		abt = abt.view(-1, 1, 1, 1)
		sin_emb = [torch.sin(abt * np.pi / 2 * (i + 1)) for i in range(self.emb_channels//2)]
		cos_emb = [torch.cos(abt * np.pi / 2 * (i + 1)) for i in range(self.emb_channels//2)]
		emb = torch.cat(sin_emb + cos_emb, dim=1)

		# encoder
		emb1 = emb.expand(-1, -1, x.shape[2], x.shape[3])
		x = torch.cat([x, emb1], dim=1)
		x1 = self.down1(x)
		x = F.avg_pool2d(x1, 2)

		emb2 = emb.expand(-1, -1, x.shape[2], x.shape[3])
		x = torch.cat([x, emb2], dim=1)
		x2 = self.down2(x)
		x = F.avg_pool2d(x2, 2)

		emb3 = emb.expand(-1, -1, x.shape[2], x.shape[3])
		x = torch.cat([x, emb3], dim=1)
		x3 = self.down3(x)
		x = F.avg_pool2d(x3, 2)

		emb4 = emb.expand(-1, -1, x.shape[2], x.shape[3])
		x = torch.cat([x, emb4], dim=1)
		x4 = self.down4(x)
		x = F.avg_pool2d(x4, 2)

		emb_b = emb.expand(-1, -1, x.shape[2], x.shape[3])
		x = torch.cat([x, emb_b], dim=1)
		x = self.bottleneck(x)

		# decoder
		emb_d4 = emb.expand(-1, -1, x.shape[2], x.shape[3])
		x = torch.cat([x, emb_d4], dim=1)
		x = self.decoder4(x)
		x = torch.cat([x, x4], dim=1)

		emb_d3 = emb.expand(-1, -1, x.shape[2], x.shape[3])
		x = torch.cat([x, emb_d3], dim=1)
		x = self.decoder3(x)
		x = torch.cat([x, x3], dim=1)

		emb_d2 = emb.expand(-1, -1, x.shape[2], x.shape[3])
		x = torch.cat([x, emb_d2], dim=1)
		x = self.decoder2(x)
		x = torch.cat([x, x2], dim=1)

		emb_d1 = emb.expand(-1, -1, x.shape[2], x.shape[3])
		x = torch.cat([x, emb_d1], dim=1)
		x = self.decoder1(x)
		x = torch.cat([x, x1], dim=1)

		emb_final = emb.expand(-1, -1, x.shape[2], x.shape[3])
		x = torch.cat([x, emb_final], dim=1)

		return self.final_conv(x)