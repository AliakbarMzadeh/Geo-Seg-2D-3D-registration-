import torch
from torch.utils.data import Dataset
import nibabel as nib
from PIL import Image
import numpy as np
import SimpleITK as sitk

def normalize_numpy_array(np_array, min_val=None, max_val=None):
    """Normalize a NumPy array to the [0, 1] range."""
    if min_val is None:
        min_val = np_array.min()
    if max_val is None:
        max_val = np_array.max()
    
    if max_val == min_val: # Avoid division by zero
        return np.zeros_like(np_array) if max_val == 0 else np.ones_like(np_array) * (np_array - min_val)
        
    return (np_array - min_val) / (max_val - min_val)

class CTXRayRegistrationDataset(Dataset):
    def __init__(self, data_list, ct_target_size=(64, 64, 64), xray_target_size=(128, 128)):
        """
        Args:
            data_list (list of tuples): Each tuple contains 
                                        (nifti_file_path, xray_file_path, transform_params_array_3_elements).
            ct_target_size (tuple): Target size for CT volumes (D, H, W) after resizing/padding.
            xray_target_size (tuple): Target size for X-ray images (H, W) after resizing.
            ct_resample_spacing (list, optional): Target spacing for CT resampling e.g., [2.0, 2.0, 2.0]. 
                                                  If None, no resampling.
        """
        self.data_list = data_list
        self.ct_target_size = ct_target_size
        self.xray_target_size = xray_target_size

        self.processed_data = []

        for nifti_path, xray_path, label_path in data_list:
            print(nifti_path, xray_path, label_path)
            # image = sitk.ReadImage(nifti_path)
            # ct_resampled_to1m=resample_img(image, out_spacing=[2, 2, 2], is_label=False)
            # ct_resampled_to1m=sitk.GetArrayFromImage(ct_resampled_to1m)

            # img_cropped = resize_image_with_crop_or_pad(ct_resampled_to1m, [64, 64, 64], mode='constant', constant_values=0)
            # img_normalized = normalize_image(img_cropped)
            
            # Add channel dimension and convert to tensor
            ct_tensor = torch.load(nifti_path)

            xray_img = Image.open(xray_path).convert('L')  # Grayscale
            xray_img = xray_img.resize(self.xray_target_size, Image.Resampling.LANCZOS) # Use LANCZOS for quality
            
            xray_np = np.array(xray_img)
            xray_np = normalize_numpy_array(xray_np) # Normalize to [0,1]
            
            # Add channel dimension and convert to tensor
            xray_tensor = torch.from_numpy(xray_np).float().unsqueeze(0)  # Shape: [1, H, W]
        
            # --- Transformation Parameters ---
            # Assuming transform_params is already a list/array of 3 rotation angles
            transform_params = np.loadtxt(label_path)
            gt_params_tensor = torch.tensor(transform_params, dtype=torch.float32)

            self.processed_data.append((ct_tensor, xray_tensor, gt_params_tensor))


    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        ct_tensor, xray_tensor, gt_params_tensor = self.processed_data[idx]

        return ct_tensor, xray_tensor, gt_params_tensor