import os
import glob
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from utils import data_reader, SSIM3D
from model import UNet3D


epochs = 20


def main():
	case_paths = glob.glob('Training/*')
	case_paths = [path.replace(os.sep, '/') for path in case_paths]
	training_paths = case_paths[:40]
	validation_paths = case_paths[40:]

	# Model and parameters
	model = UNet3D().to('cuda')
	model.load_state_dict(torch.load("checkpoints/001.pt"))
	# optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
	optimizer = torch.optim.RMSprop(model.parameters(), lr=1e-5, weight_decay=1e-5)
	ssim_loss_fn = SSIM3D(window_size=11).cuda()


	stdout_file = open('checkpoints/train.txt', 'a')

	for epoch in range(1,epochs):
		# ----- Training -----
		model.train()
		total_train_loss = 0.0

		for i,training_path in enumerate(training_paths):
			x = data_reader(training_path, '64mT')
			y = data_reader(training_path, '3T')

			optimizer.zero_grad()
			pred = model(x)
			loss = loss_fn(ssim_loss_fn, pred, y)
			print(f'Epoch {epoch+1}, iteration {i+1}: {loss.item()}')
			# stdout_file.write(f'Epoch {epoch+1}, iteration {i+1}: {loss.item()}\n')
			loss.backward()
			optimizer.step()

			total_train_loss += loss.item()

		avg_train_loss = total_train_loss / len(training_paths)
		torch.save(model.state_dict(), f'checkpoints/{str(epoch+1).zfill(3)}.pt')


		# ----- Validation -----
		model.eval()
		total_val_loss = 0.0

		with torch.no_grad():
			for i,validation_path in enumerate(validation_paths):
				x = data_reader(validation_path, '64mT')
				y = data_reader(validation_path, '3T')

				pred = model(x)
				loss = loss_fn(ssim_loss_fn, pred, y)
				total_val_loss += loss.item()

		avg_val_loss = total_val_loss / len(validation_paths)

		print(f'Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}')
		stdout_file.write(f'Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}\n')

	stdout_file.close()


def loss_fn(ssim_loss_fn, pred, target):
	l1 = F.l1_loss(pred, target)
	mse_loss_fn = nn.MSELoss()
	l2 = mse_loss_fn(pred, target)
	ssim = 1 - ssim_loss_fn(pred, target)
	return 0.25 * l1 + 0.25 * l2 + 0.5 * ssim





if __name__ == '__main__':
	main()