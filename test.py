import os
import glob
import numpy as np
import nibabel as nib
import torch
import torch.nn as nn
import torch.optim as optim
from utils import data_reader, SSIM3D
from model import UNet3D
import matplotlib.pyplot as plt
# import cv2


sequences = ['FLAIR', 'T1', 'T2']


def visualize():
	model = UNet3D().to('cuda')
	model.load_state_dict(torch.load("checkpoints/006.pt"))

	with torch.no_grad():
		x = data_reader('test_input')
		pred = model(x)[0]
		pred = pred.detach().to('cpu').numpy()
		pred = np.moveaxis(pred, 3, 1)
		pred = pred * 255 - 40
		pred = np.clip(pred, 0.0, 255.0)
		pred = pred.astype(np.uint8)

		for i,modality in enumerate(pred):
			for j,slce in enumerate(modality):
				plt.imsave(f'test_output/{sequences[i]}_{j}.png', slce, cmap='gray')
				# cv2.imwrite(f'test_output/{sequences[i]}_{j}.png', slce)



def to_nii():
	model = UNet3D().to('cuda')
	model.load_state_dict(torch.load("checkpoints/006.pt"))

	with torch.no_grad():
		validation_cases = glob.glob('Validation/*')
		validation_cases = [path.replace(os.sep, '/') for path in validation_cases]
		for validation_case in validation_cases:
			x = data_reader(validation_case, '64mT')
			pred = model(x)[0]
			pred = pred.detach().to('cpu').numpy()
			pred = pred.astype(np.float64)

			for i,volume in enumerate(pred):
				modality = sequences[i]

				ref_img_path = glob.glob(f'{validation_case}/64mT/*_{modality}.nii.gz')[0]
				ref_img_filename = os.path.basename(ref_img_path)
				case_name = ref_img_filename.split('_')[0]
				ref_img = nib.load(ref_img_path)

				ref_affine = ref_img.affine
				ref_header = ref_img.header.copy()

				gen_nifti = nib.Nifti1Image(volume, affine=ref_affine, header=ref_header)

				gen_nifti.header['descrip'] = 'Generated image using LF-UNet'

				out_dir = f'test_output/validation/{case_name}/Enhanced'
				if not os.path.exists(out_dir):
					os.makedirs(out_dir)

				nib.save(gen_nifti, f'{out_dir}/{ref_img_filename}')






if __name__ == '__main__':
	to_nii()