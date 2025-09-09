import SimpleITK as sitk
import numpy as np
import os
import torch
from PIL import Image

def resample_img(itk_image, out_spacing=[2.0, 2.0, 2.0], is_label=False):
    # resample images to 2mm spacing with simple itk

    original_spacing = itk_image.GetSpacing()
    original_size = itk_image.GetSize()

    out_size = [
        int(np.round(original_size[0] * (original_spacing[0] / out_spacing[0]))),
        int(np.round(original_size[1] * (original_spacing[1] / out_spacing[1]))),
        int(np.round(original_size[2] * (original_spacing[2] / out_spacing[2])))]

    resample = sitk.ResampleImageFilter()
    resample.SetOutputSpacing(out_spacing)
    resample.SetSize(out_size)
    resample.SetOutputDirection(itk_image.GetDirection())
    resample.SetOutputOrigin(itk_image.GetOrigin())
    resample.SetTransform(sitk.Transform())
    resample.SetDefaultPixelValue(itk_image.GetPixelIDValue())

    if is_label:
        resample.SetInterpolator(sitk.sitkNearestNeighbor)
    else:
        resample.SetInterpolator(sitk.sitkBSpline)

    return resample.Execute(itk_image)

def resize_image_with_crop_or_pad(image, img_size=(64, 64, 64), **kwargs):
    """Image resizing. Resizes image by cropping or padding dimension
     to fit specified size.
    Args:
        image (np.ndarray): image to be resized
        img_size (list or tuple): new image size
        kwargs (): additional arguments to be passed to np.pad
    Returns:
        np.ndarray: resized image
    """

    assert isinstance(image, (np.ndarray, np.generic))
    assert (image.ndim - 1 == len(img_size) or image.ndim == len(img_size)), \
        'Example size doesnt fit image size'

    # Get the image dimensionality
    rank = len(img_size)

    # Create placeholders for the new shape
    from_indices = [[0, image.shape[dim]] for dim in range(rank)]
    to_padding = [[0, 0] for dim in range(rank)]

    slicer = [slice(None)] * rank

    # For each dimensions find whether it is supposed to be cropped or padded
    for i in range(rank):
        if image.shape[i] < img_size[i]:
            to_padding[i][0] = (img_size[i] - image.shape[i]) // 2
            to_padding[i][1] = img_size[i] - image.shape[i] - to_padding[i][0]
        else:
            from_indices[i][0] = int(np.floor((image.shape[i] - img_size[i]) / 2.))
            from_indices[i][1] = from_indices[i][0] + img_size[i]

        # Create slicer object to crop or leave each dimension
        slicer[i] = slice(from_indices[i][0], from_indices[i][1])
    print(slicer)
    # Pad the cropped image to extend the missing dimension
    return np.pad(image[tuple(slicer)], to_padding, **kwargs)

def normalize_image(image):
    """Normalize image to [0, 1] range."""
    normalized= image
    # Values close to 0 are set to 0 and values close to 1 are set to 1
    normalized[normalized < 0.1] = 0
    normalized[normalized > 0.9] = 1
    return normalized

def normalize_numpy_array(np_array, min_val=None, max_val=None):
    """Normalize a NumPy array to the [0, 1] range."""
    if min_val is None:
        min_val = np_array.min()
    if max_val is None:
        max_val = np_array.max()
    
    if max_val == min_val: # Avoid division by zero
        return np.zeros_like(np_array) if max_val == 0 else np.ones_like(np_array) * (np_array - min_val)
        
    return (np_array - min_val) / (max_val - min_val)

def preprocess(data_path, nifti_path):
    nifti_files = os.listdir(nifti_path)
    for file in nifti_files:
        if file.endswith('.nii.gz'):
            name = file.split('.')[0]
            nifti_path_ = os.path.join(nifti_path, file)

            if os.path.join(data_path, name, "volume.pt"):
                print(f"File {os.path.join(data_path, name, 'volume.pt')} already exists. Skipping...")
                continue

            image = sitk.ReadImage(nifti_path_)
            ct_resampled_to1m=resample_img(image, out_spacing=[2, 2, 2], is_label=False)
            ct_resampled_to1m=sitk.GetArrayFromImage(ct_resampled_to1m)

            img_cropped = resize_image_with_crop_or_pad(ct_resampled_to1m, [64, 64, 64], mode='constant', constant_values=0)
            img_normalized = normalize_image(img_cropped)
            
            # Add channel dimension and convert to tensor
            ct_tensor = torch.from_numpy(img_normalized).float().unsqueeze(0) # Shape: [1, D, H, W]

            # Save the tensor to a file
            torch.save(ct_tensor, os.path.join(data_path, name, "volume.pt"))