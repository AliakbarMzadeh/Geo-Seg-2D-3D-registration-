import vtk
import os, random
import numpy as np

def generate_stl_xray_projection(
    stl_file_path,
    output_image_path,
    label_file_path=None,
    image_resolution=(64, 64),
    voxels_on_longest_axis=128, # Determines voxel grid density
    material_opacity_contribution=0.02, # Crucial for X-ray look (0.01-0.1 is a good range)
    view_axis='Z', # 'X', 'Y', or 'Z' - axis the camera looks along
    invert_view_direction=False, # Look from positive (False) or negative (True) end of axis
    background_color=(0.0, 0.0, 0.0), # Black background
    random_rotation_x_range=None, # Tuple (min_angle, max_angle) or None
    random_rotation_y_range=None, # Tuple (min_angle, max_angle) or None
    random_rotation_z_range=None  # Tuple (min_angle, max_angle) or None
    ):
    """
    Generates a simplified X-ray like projection (DRR) from an STL file
    by voxelizing it and using volume rendering, saving it as a 2D image.

    Args:
        stl_file_path (str): Path to the input STL file.
        output_image_path (str): Path to save the generated 2D image (e.g., "xray.png").
        image_resolution (tuple): (width, height) of the output 2D image.
        voxels_on_longest_axis (int): Number of voxels along the longest dimension of the STL's
                                      bounding box. Higher values increase detail and processing time.
        material_opacity_contribution (float): Opacity contributed by each "material" voxel
                                               along a ray. Small values (e.g., 0.01-0.1) allow
                                               see-through and accumulation, essential for X-ray look.
        view_axis (str): The primary axis the camera will look along ('X', 'Y', or 'Z').
        invert_view_direction (bool): If True, looks from the negative side of the view_axis;
                                     otherwise, from the positive side.
        background_color (tuple): RGB tuple for the image background.
    """
    # 1. Load STL File
    reader = vtk.vtkSTLReader()
    reader.SetFileName(stl_file_path)
    try:
        reader.Update()
        poly_data = reader.GetOutput()
        if not poly_data or poly_data.GetNumberOfPoints() == 0:
            raise ValueError("STL file is empty or invalid.")
    except Exception as e:
        print(f"Error loading STL '{stl_file_path}': {e}. Using a dummy sphere instead.")
        source = vtk.vtkSphereSource()
        source.SetRadius(20.0) # A bit larger for visibility
        source.SetPhiResolution(30)
        source.SetThetaResolution(30)
        source.Update()
        poly_data = source.GetOutput()

    applied_transform = vtk.vtkTransform() # Start with an identity transform
    applied_transform.Identity()

    angle_x = angle_y = angle_z = 0.0
    if random_rotation_x_range and isinstance(random_rotation_x_range, tuple) and len(random_rotation_x_range) == 2:
        angle_x = random.randint(random_rotation_x_range[0], random_rotation_x_range[1])
        applied_transform.RotateX(angle_x)
        # print(f"Applied random X rotation: {angle_x:.2f} degrees")

    if random_rotation_y_range and isinstance(random_rotation_y_range, tuple) and len(random_rotation_y_range) == 2:
        angle_y = random.randint(random_rotation_y_range[0], random_rotation_y_range[1])
        applied_transform.RotateY(angle_y)
        # print(f"Applied random Y rotation: {angle_y:.2f} degrees")

    if random_rotation_z_range and isinstance(random_rotation_z_range, tuple) and len(random_rotation_z_range) == 2:
        angle_z = random.randint(random_rotation_z_range[0], random_rotation_z_range[1])
        applied_transform.RotateZ(angle_z)
        # print(f"Applied random Z rotation: {angle_z:.2f} degrees")

    transformed_poly_data = poly_data
    if random_rotation_x_range or random_rotation_y_range or random_rotation_z_range:
        transform_filter = vtk.vtkTransformPolyDataFilter()
        transform_filter.SetInputData(poly_data)
        transform_filter.SetTransform(applied_transform)
        transform_filter.Update()
        transformed_poly_data = transform_filter.GetOutput()
        # print("Random rotations applied to the model.")
    
    # Get the matrix of the applied transform
    applied_transform_matrix = vtk.vtkMatrix4x4()
    applied_transform_matrix.DeepCopy(applied_transform.GetMatrix())

    bounds = transformed_poly_data.GetBounds()
    # print(f"STL Model Bounds: {bounds}")

    # 2. Voxelize the STL
    # Determine spacing for the voxel grid based on the longest axis
    max_dim_length = max(bounds[1]-bounds[0], bounds[3]-bounds[2], bounds[5]-bounds[4])
    if max_dim_length <= 0: # Handle cases where bounds are problematic (e.g. single point)
        max_dim_length = 1.0
        # Adjust bounds to have some volume if they are flat/zero
        for i in range(0, 6, 2):
            if bounds[i+1] == bounds[i]:
                bounds[i+1] = bounds[i] + 1.0
        print(f"Adjusted STL Model Bounds due to zero dimension: {bounds}")


    spacing_val = max_dim_length / (voxels_on_longest_axis - 1) if voxels_on_longest_axis > 1 else max_dim_length
    if spacing_val <= 0: spacing_val = 0.1 # Prevent zero or negative spacing

    voxel_volume = vtk.vtkImageData()
    voxel_volume.SetSpacing(spacing_val, spacing_val, spacing_val)

    dim = [0,0,0]
    for i in range(3):
        dim[i] = int((bounds[i*2+1] - bounds[i*2]) / spacing_val + 1.5) # +1.5 for robust rounding up
        if dim[i] < 3: dim[i] = 3 # Ensure at least 3x3x3 grid

    voxel_volume.SetDimensions(dim)
    voxel_volume.SetExtent(0, dim[0]-1, 0, dim[1]-1, 0, dim[2]-1)
    voxel_volume.SetOrigin(bounds[0], bounds[2], bounds[4])
    # Allocate scalars: 0 for empty space, 255 for material (arbitrary choice)
    material_scalar_value = 255 
    voxel_volume.AllocateScalars(vtk.VTK_UNSIGNED_CHAR, 1)
    # Fill initially with 0 (empty)
    voxel_volume.GetPointData().GetScalars().Fill(0)


    # Stencil setup to mark voxels inside the STL
    poly_to_stencil = vtk.vtkPolyDataToImageStencil()
    poly_to_stencil.SetInputData(transformed_poly_data)
    poly_to_stencil.SetOutputOrigin(voxel_volume.GetOrigin())
    poly_to_stencil.SetOutputSpacing(voxel_volume.GetSpacing())
    poly_to_stencil.SetOutputWholeExtent(voxel_volume.GetExtent())
    poly_to_stencil.Update()

    image_stencil = vtk.vtkImageStencil()
    image_stencil.SetInputData(voxel_volume) # Input is the empty volume
    image_stencil.SetStencilConnection(poly_to_stencil.GetOutputPort())
    image_stencil.ReverseStencilOff() # Keep foreground (inside STL)
    image_stencil.SetBackgroundValue(0) # Voxels outside remain 0
    
    # Fill the inside of the stencil with the material_scalar_value
    # To do this, we make the "foreground" value of the stencil be the material_scalar_value
    # First, create a temporary volume filled with the material value
    temp_material_volume = vtk.vtkImageData()
    temp_material_volume.DeepCopy(voxel_volume)
    temp_material_volume.GetPointData().GetScalars().Fill(material_scalar_value)
    image_stencil.SetInputData(temp_material_volume) # Stencil will use this as "inside"
    image_stencil.Update()
    
    final_voxel_volume = image_stencil.GetOutput()
    # print(f"Voxelized Volume Dimensions: {final_voxel_volume.GetDimensions()}")
    # print(f"Voxelized Volume Scalar Range: {final_voxel_volume.GetScalarRange()}")

    # 3. Setup Volume Rendering
    renderer = vtk.vtkRenderer()
    render_window = vtk.vtkRenderWindow()
    render_window.AddRenderer(renderer)
    render_window.SetSize(image_resolution[0], image_resolution[1])
    render_window.SetOffScreenRendering(1) # No interactive window
    render_window.SetAlphaBitPlanes(1)     # Enable alpha for compositing

    # Volume Mapper
    volume_mapper = vtk.vtkSmartVolumeMapper()
    # volume_mapper = vtk.vtkGPUVolumeRayCastMapper() # Alternative for GPU
    volume_mapper.SetInputData(final_voxel_volume)
    volume_mapper.SetBlendModeToComposite() # For summing opacity contributions

    # Volume Property: Transfer Functions
    volume_property = vtk.vtkVolumeProperty()
    volume_property.ShadeOff() # X-rays don't typically show external light shading
    volume_property.SetIndependentComponents(True)

    # Color Transfer Function (CTF): Grayscale
    color_tf = vtk.vtkColorTransferFunction()
    color_tf.AddRGBPoint(0, 0.0, 0.0, 0.0)  # Background (value 0) is black
    color_tf.AddRGBPoint(material_scalar_value, 1.0, 1.0, 1.0) # Material is white
    volume_property.SetColor(color_tf)

    # Opacity Transfer Function (OTF): Key for X-ray look
    opacity_tf = vtk.vtkPiecewiseFunction()
    opacity_tf.AddPoint(0, 0.0) # Background is fully transparent
    # Material contributes a small amount of opacity per voxel.
    # Thicker sections accumulate more opacity, appearing brighter/whiter.
    opacity_tf.AddPoint(material_scalar_value, material_opacity_contribution)
    volume_property.SetScalarOpacity(opacity_tf)
    # volume_property.SetInterpolationTypeToLinear() # Default

    # Assign properties to volume actor
    volume_actor = vtk.vtkVolume()
    volume_actor.SetMapper(volume_mapper)
    volume_actor.SetProperty(volume_property)
    renderer.AddVolume(volume_actor)

    # 4. Setup Camera for Orthographic (Parallel) Projection
    camera = renderer.GetActiveCamera()
    volume_center = final_voxel_volume.GetCenter()
    camera.SetFocalPoint(volume_center)
    camera.ParallelProjectionOn()

    # Position camera based on view_axis and invert_view_direction
    cam_distance = final_voxel_volume.GetLength() * 1.5 # Ensure camera is outside the volume
    view_up = [0, 1, 0] # Default view up

    if view_axis.upper() == 'X':
        cam_pos_val = volume_center[0] + (cam_distance if not invert_view_direction else -cam_distance)
        camera.SetPosition(cam_pos_val, volume_center[1], volume_center[2])
        view_up = [0, 0, 1] if invert_view_direction else [0,0,-1] # Adjust view_up if needed
        if abs(transformed_poly_data.GetBounds()[5] - transformed_poly_data.GetBounds()[4]) > abs(transformed_poly_data.GetBounds()[3] - transformed_poly_data.GetBounds()[2]):
             view_up = [0, (1 if not invert_view_direction else -1), 0] # If taller in Y
        else: # Default view up for X-axis view might be Y or Z
            view_up = [0, 1, 0] # Or [0,0,1] depending on desired orientation

    elif view_axis.upper() == 'Y':
        cam_pos_val = volume_center[1] + (cam_distance if not invert_view_direction else -cam_distance)
        camera.SetPosition(volume_center[0], cam_pos_val, volume_center[2])
        view_up = [0, 0, -1] # Looking along Y, Z is often up/down
    elif view_axis.upper() == 'Z': # Default case
        cam_pos_val = volume_center[2] + (cam_distance if not invert_view_direction else -cam_distance)
        camera.SetPosition(volume_center[0], volume_center[1], cam_pos_val)
        view_up = [0, 1, 0] # Looking along Z, Y is up
    else:
        print(f"Warning: Invalid view_axis '{view_axis}'. Defaulting to Z-axis view.")
        cam_pos_val = volume_center[2] + cam_distance
        camera.SetPosition(volume_center[0], volume_center[1], cam_pos_val)
        view_up = [0, 1, 0]

    camera.SetViewUp(view_up[0], view_up[1], view_up[2])

    # Set parallel scale to fit the volume
    # This is half the height of the view plane in world coordinates
    # A simple heuristic: use half of the longest dimension of the bounds perpendicular to view.
    max_bound_dim_in_view_plane = 0
    if view_axis.upper() == 'X':
        max_bound_dim_in_view_plane = max(bounds[3]-bounds[2], bounds[5]-bounds[4])
    elif view_axis.upper() == 'Y':
        max_bound_dim_in_view_plane = max(bounds[1]-bounds[0], bounds[5]-bounds[4])
    else: # Z-axis view
        max_bound_dim_in_view_plane = max(bounds[1]-bounds[0], bounds[3]-bounds[2])
    
    parallel_scale = max_bound_dim_in_view_plane / 2.0
    if parallel_scale <= 0: parallel_scale = 1.0 # Prevent zero or negative scale
    camera.SetParallelScale(parallel_scale)

    renderer.SetBackground(background_color[0], background_color[1], background_color[2])

    # 5. Render and Save Image
    render_window.Render()

    window_to_image_filter = vtk.vtkWindowToImageFilter()
    window_to_image_filter.SetInput(render_window)
    window_to_image_filter.SetInputBufferTypeToRGB() # For opaque background
    window_to_image_filter.Update()

    # Determine writer based on output file extension
    writer = None
    file_ext = os.path.splitext(output_image_path)[1].lower()
    if file_ext == ".png": writer = vtk.vtkPNGWriter()
    elif file_ext in [".jpg", ".jpeg"]: writer = vtk.vtkJPEGWriter()
    elif file_ext == ".bmp": writer = vtk.vtkBMPWriter()
    elif file_ext in [".tif", ".tiff"]: writer = vtk.vtkTIFFWriter()
    else:
        print(f"Unsupported output image extension '{file_ext}'. Defaulting to PNG.")
        output_image_path = os.path.splitext(output_image_path)[0] + ".png"
        writer = vtk.vtkPNGWriter()

    writer.SetFileName(output_image_path)
    writer.SetInputConnection(window_to_image_filter.GetOutputPort())
    writer.Write()
    # print(f"X-ray projection saved to: {output_image_path}")

    # Save transformation matrix if label_file_path is provided
    np_transform_matrix = np.array([angle_x, angle_y, angle_z])
    if label_file_path:
        with open(label_file_path, 'w') as label_file:
            np.savetxt(label_file_path, np_transform_matrix, fmt='%d')

def generate_xray_projections(stl_dir, data_dir):
    files = [f for f in os.listdir(stl_dir) if f.endswith('.stl')]
    for file in files:
        # Create directory
        new_dir = os.path.join(data_dir, file.split('.')[0])
        if os.path.exists(new_dir) and os.path.exists(os.path.join(new_dir, 'xray0.png')) and os.path.exists(os.path.join(new_dir, 'xray1.png')) and os.path.exists(os.path.join(new_dir, 'xray2.png')) and os.path.exists(os.path.join(new_dir, 'xray3.png')) and os.path.exists(os.path.join(new_dir, 'xray4.png')):
            print(f"Directory '{new_dir}' already exists. Skipping.")
            continue
        print(f"Generating X-ray projections for '{file}' in '{new_dir}'")
        os.makedirs(new_dir, exist_ok=True)
        for i in range(5):
            generate_stl_xray_projection(
                stl_file_path=os.path.join(stl_dir, file),
                output_image_path=new_dir + '/xray'+str(i)+'.png',
                label_file_path=new_dir + '/label'+str(i)+'.txt',
                voxels_on_longest_axis=150,
                material_opacity_contribution=0.05,
                view_axis='Z',
                invert_view_direction=False,
                random_rotation_x_range=(-20, 20),
                random_rotation_z_range=(-20, 20),
                random_rotation_y_range=(-20, 20),
            )

# --- Example Usage ---
if __name__ == "__main__":
    stl_file = "1.stl"  # <<< REPLACE THIS WITH YOUR STL FILE PATH

    # Create a dummy STL file if 'your_model.stl' doesn't exist for easy testing
    if not os.path.exists(stl_file):
        print(f"STL file '{stl_file}' not found. Creating a dummy cube for testing.")
        cube = vtk.vtkCubeSource()
        cube.SetXLength(30); cube.SetYLength(40); cube.SetZLength(20)
        cube.SetCenter(0,0,0)
        cube.Update()
        writer = vtk.vtkSTLWriter()
        writer.SetFileName(stl_file)
        writer.SetInputData(cube.GetOutput())
        writer.Write()
        print(f"Dummy cube saved as '{stl_file}'")

    print("\n--- Generating Frontal X-ray Projection ---")
    generate_stl_xray_projection(
        stl_file_path=stl_file,
        output_image_path="xray_projection_front.png",
        label_file_path="label.txt", # Optional: Save transformation matrix
        voxels_on_longest_axis=150, # More voxels for better detail
        material_opacity_contribution=0.05, # Experiment with this value
        view_axis='Z',
        invert_view_direction=False, # Look from +Z towards origin
        random_rotation_x_range=(-20, 20), # Optional: Random rotation for variability
        random_rotation_z_range=(-20, 20), # Optional: Random rotation for variability
        random_rotation_y_range=(-20, 20), # Optional: Random rotation for variability
    )

    # print("\n--- Generating Side X-ray Projection (View along X) ---")
    # generate_stl_xray_projection(
    #     stl_file_path=stl_file,
    #     output_image_path="xray_projection_side_X.png",
    #     voxels_on_longest_axis=150,
    #     material_opacity_contribution=0.1,
    #     view_axis='X',
    #     invert_view_direction=False # Look from +X towards origin
    # )

    # print("\n--- Generating Top X-ray Projection (View along Y, inverted) ---")
    # generate_stl_xray_projection(
    #     stl_file_path=stl_file,
    #     output_image_path="xray_projection_top_Y_inv.png",
    #     voxels_on_longest_axis=150,
    #     material_opacity_contribution=0.03,
    #     view_axis='Y',
    #     invert_view_direction=True # Look from -Y towards origin
    # )