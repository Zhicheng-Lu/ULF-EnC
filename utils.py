import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import nibabel as nib
import math
import glob


sequences = ['FLAIR', 'T1', 'T2']

def data_reader(path, mode=''):
	case = path.split('/')[-1]

	multimodal_data = []

	for sequence in sequences:
		if mode == '':
			nii_path = glob.glob(f'{path}/*{sequence}.nii.gz')[0]
		else:
			nii_path = f'{path}/{mode}/{case}_{sequence}.nii.gz'
		img = nib.load(nii_path)
		data = img.get_fdata()


		# Normalize image
		# mask = data > 0
		# mean = data[mask].mean()
		# std = data[mask].std()
		# data[mask] = (data[mask] - mean) / std
		data = data / 255.0

		multimodal_data.append(data)

	multimodal_data = np.array(multimodal_data)
	multimodal_data = multimodal_data[np.newaxis, :]
	
	return torch.from_numpy(multimodal_data).to(dtype=torch.float32, device='cuda')


class SSIM3D(nn.Module):
	def __init__(self, window_size=11, size_average=True):
		super(SSIM3D, self).__init__()
		self.window_size = window_size
		self.size_average = size_average
		self.channel = 1  # will update dynamically
		self.window = self.create_window(window_size).cuda()

	def create_window(self, window_size, channel=1):
		def gauss(window_size, sigma):
			gauss = torch.Tensor([
				math.exp(-(x - window_size // 2)**2 / float(2 * sigma**2)) 
				for x in range(window_size)
			])
			return gauss / gauss.sum()

		_1D_window = gauss(window_size, 1.5).unsqueeze(1)
		_3D_window = _1D_window @ _1D_window.t()
		_3D_window = _3D_window.unsqueeze(0) * _1D_window.view(-1, 1, 1)
		_3D_window = _3D_window.unsqueeze(0).unsqueeze(0)
		window = _3D_window.expand(channel, 1, window_size, window_size, window_size).contiguous()
		return window

	def forward(self, img1, img2):
		"""
		img1, img2: shape (B, C, H, W, D)
		"""
		(_, channel, _, _, _) = img1.size()
		if channel != self.channel or self.window.data.type() != img1.data.type():
			self.window = self.create_window(self.window_size, channel=channel).to(img1.device).type(img1.dtype)
			self.channel = channel

		mu1 = F.conv3d(img1, self.window, padding=self.window_size//2, groups=channel)
		mu2 = F.conv3d(img2, self.window, padding=self.window_size//2, groups=channel)

		mu1_sq = mu1 ** 2
		mu2_sq = mu2 ** 2
		mu1_mu2 = mu1 * mu2

		sigma1_sq = F.conv3d(img1 * img1, self.window, padding=self.window_size//2, groups=channel) - mu1_sq
		sigma2_sq = F.conv3d(img2 * img2, self.window, padding=self.window_size//2, groups=channel) - mu2_sq
		sigma12 = F.conv3d(img1 * img2, self.window, padding=self.window_size//2, groups=channel) - mu1_mu2

		C1 = 0.01 ** 2
		C2 = 0.03 ** 2

		ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
				   ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

		if self.size_average:
			return ssim_map.mean()
		else:
			return ssim_map.mean([1, 2, 3, 4])