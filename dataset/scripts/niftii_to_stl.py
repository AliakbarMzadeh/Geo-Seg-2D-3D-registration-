import nibabel as nib
import numpy as np
from stl import mesh
from skimage import measure
import os

def nifti_to_stl(nifti_dir, stl_dir):
    files = [f for f in os.listdir(nifti_dir) if f.endswith('.nii') or f.endswith('.nii.gz')]
    for file in files:

        # Check if the STL file already exists
        stl_file_path = os.path.join(stl_dir, file.split('.')[0] + '.stl')
        if os.path.exists(stl_file_path):
            continue
        # Extract the numpy array
        nifti_file = nib.load(os.path.join(nifti_dir, file))
        np_array = nifti_file.get_fdata()

        verts, faces, normals, values = measure.marching_cubes(np_array, 0)
        obj_3d = mesh.Mesh(np.zeros(faces.shape[0], dtype=mesh.Mesh.dtype))

        for i, f in enumerate(faces):
            obj_3d.vectors[i] = verts[f]

        # Save the STL file with the name and the path
        obj_3d.save(stl_file_path)