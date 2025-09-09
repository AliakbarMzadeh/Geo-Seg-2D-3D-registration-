import vtk, os
import numpy as np
import argparse

class StaticDRROverlayApp:
    def __init__(self, stl_file_path, drr_image_file_path, 
                 drr_view_axis='Z', drr_invert_view_direction=False, transform_matrix_file_path=None):
        self.stl_file_path = stl_file_path
        self.transform_matrix_file_path = transform_matrix_file_path
        self.drr_image_file_path = drr_image_file_path
        self.drr_view_axis = drr_view_axis
        self.drr_invert_view_direction = drr_invert_view_direction
        self.poly_data = None
        self.drr_image_data = None
        self.applied_transform_matrix_vtk = None
        self.transform = vtk.vtkTransform()
        self.transform.Identity()

        # --- Main Rendering Setup ---
        self.render_window = vtk.vtkRenderWindow()
        self.render_window.SetSize(800, 600)
        self.render_window.SetWindowName("3D Model with Static X-Ray Overlay")
        self.render_window.SetNumberOfLayers(2)

        self.render_window_interactor = vtk.vtkRenderWindowInteractor()
        self.render_window_interactor.SetRenderWindow(self.render_window)
        style = vtk.vtkInteractorStyleTrackballCamera()
        self.render_window_interactor.SetInteractorStyle(style)

        # --- Background Renderer (for 2D DRR Image) ---
        self.bg_renderer = vtk.vtkRenderer()
        self.bg_renderer.SetLayer(0); self.bg_renderer.InteractiveOff()
        self.render_window.AddRenderer(self.bg_renderer)
        self.drr_image_actor = vtk.vtkImageActor()
        self.bg_renderer.AddActor(self.drr_image_actor)

        # --- Foreground Renderer (for 3D STL Model) ---
        self.fg_renderer = vtk.vtkRenderer()
        self.fg_renderer.SetLayer(1); self.fg_renderer.SetBackgroundAlpha(0.0)
        self.render_window.AddRenderer(self.fg_renderer)
        self.model_actor = None

        # --- Load Data and Setup Actors ---
        self.load_transform_matrix()
        self.load_data_and_setup_actors()

        # --- Setup Initial Foreground Camera to Match DRR ---
        if self.model_actor and self.poly_data:
            self._setup_initial_foreground_camera()

    def load_transform_matrix(self):
        """Loads the transformation matrix from the specified .npy file."""
        if self.transform_matrix_file_path and os.path.exists(self.transform_matrix_file_path):
            try:
                numpy_matrix = np.loadtxt(self.transform_matrix_file_path)
                self.transform.RotateX(numpy_matrix[0])
                self.transform.RotateY(numpy_matrix[1])
                self.transform.RotateZ(numpy_matrix[2])
            except Exception as e:
                print(f"Error loading transformation matrix from {self.transform_matrix_file_path}: {e}")
        else:
            if self.transform_matrix_file_path: # Path was given but file not found
                 print(f"Warning: Transformation matrix file not found at {self.transform_matrix_file_path}. Model will not be transformed.")
        
    def _setup_initial_foreground_camera(self):
        """Sets up the foreground camera to match the DRR generation view."""
        if not self.poly_data:
            print("Cannot setup foreground camera: poly_data not loaded.")
            return

        fg_cam = self.fg_renderer.GetActiveCamera()

        current_bounds = list(self.poly_data.GetBounds()) # Bounds of original model
        current_center = list(self.poly_data.GetCenter()) # Center of original model

        if self.transform:
            # transform = vtk.vtkTransform()
            # transform.SetMatrix(self.applied_transform_matrix_vtk)
            
            # Create a temporary transformed polydata to get its center and bounds
            # for camera setup, as the actor's transform might not be fully applied yet for GetCenter().
            temp_transform_filter = vtk.vtkTransformPolyDataFilter()
            temp_transform_filter.SetInputData(self.poly_data)
            temp_transform_filter.SetTransform(self.transform)
            temp_transform_filter.Update()
            transformed_poly_data_for_cam = temp_transform_filter.GetOutput()
            
            effective_center = list(transformed_poly_data_for_cam.GetCenter())
            effective_bounds = list(transformed_poly_data_for_cam.GetBounds())
        else:
            effective_center = current_center
            effective_bounds = current_bounds

        fg_cam.SetFocalPoint(effective_center[0], effective_center[1], effective_center[2])
        fg_cam.ParallelProjectionOn()

        length_x = effective_bounds[1] - effective_bounds[0]
        length_y = effective_bounds[3] - effective_bounds[2]
        length_z = effective_bounds[5] - effective_bounds[4]
        model_diagonal_length = (length_x**2 + length_y**2 + length_z**2)**0.5
        if model_diagonal_length == 0: model_diagonal_length = 1.0

        cam_distance_factor = 1.5 
        fg_cam_distance = model_diagonal_length * cam_distance_factor
        
        standard_view_up = [0, 1, 0] # Default for Z and X views

        if self.drr_view_axis.upper() == 'X':
            cam_pos_val = effective_center[0] + (fg_cam_distance if not self.drr_invert_view_direction else -fg_cam_distance)
            fg_cam.SetPosition(cam_pos_val, effective_center[1], effective_center[2])
            standard_view_up = [0, 1, 0] # Y is up
        elif self.drr_view_axis.upper() == 'Y':
            cam_pos_val = effective_center[1] + (fg_cam_distance if not self.drr_invert_view_direction else -fg_cam_distance)
            fg_cam.SetPosition(effective_center[0], cam_pos_val, effective_center[2])
            standard_view_up = [0, 0, -1] # Negative Z is "up" in view plane
        elif self.drr_view_axis.upper() == 'Z':
            cam_pos_val = effective_center[2] + (fg_cam_distance if not self.drr_invert_view_direction else -fg_cam_distance)
            fg_cam.SetPosition(effective_center[0], effective_center[1], cam_pos_val)
            standard_view_up = [0, 1, 0] # Y is up
        else:
            print(f"Warning: Invalid drr_view_axis '{self.drr_view_axis}'. Defaulting to Z-axis view for overlay.")
            cam_pos_val = effective_center[2] + fg_cam_distance
            fg_cam.SetPosition(effective_center[0], effective_center[1], cam_pos_val)
            standard_view_up = [0, 1, 0]
        
        fg_cam.SetViewUp(standard_view_up[0], standard_view_up[1], standard_view_up[2])

        max_bound_dim_in_view_plane = 0
        if self.drr_view_axis.upper() == 'X': max_bound_dim_in_view_plane = max(length_y, length_z)
        elif self.drr_view_axis.upper() == 'Y': max_bound_dim_in_view_plane = max(length_x, length_z)
        else: max_bound_dim_in_view_plane = max(length_x, length_y) # Z-axis view

        parallel_scale = max_bound_dim_in_view_plane / 2.0
        if parallel_scale <= 0: parallel_scale = 1.0
        fg_cam.SetParallelScale(parallel_scale)

        self.fg_renderer.ResetCameraClippingRange()


    def load_data_and_setup_actors(self):
        """Loads STL and DRR image, then sets up their respective actors."""
        # 1. Load STL Model
        stl_reader = vtk.vtkSTLReader()
        stl_reader.SetFileName(self.stl_file_path)
        try:
            stl_reader.Update()
            self.poly_data = stl_reader.GetOutput()
            if not self.poly_data or self.poly_data.GetNumberOfPoints() == 0:
                raise ValueError("STL file is empty or invalid.")
        except Exception as e:
            print(f"Error loading STL '{self.stl_file_path}': {e}. Using a dummy sphere.")
            source = vtk.vtkSphereSource()
            source.SetRadius(20.0); source.SetPhiResolution(30); source.SetThetaResolution(30)
            source.Update()
            self.poly_data = source.GetOutput()

        model_mapper = vtk.vtkPolyDataMapper(); model_mapper.SetInputData(self.poly_data)
        self.model_actor = vtk.vtkActor(); self.model_actor.SetMapper(model_mapper)
        prop = self.model_actor.GetProperty()
        prop.SetOpacity(0.4); prop.SetColor(0.6, 0.8, 1.0)
        prop.EdgeVisibilityOn(); prop.SetEdgeColor(0.5,0.7,0.9)
        print(self.applied_transform_matrix_vtk)
        if self.transform:
            # model_transform = vtk.vtkTransform()
            # model_transform.SetMatrix(self.applied_transform_matrix_vtk)
            self.model_actor.SetUserTransform(self.transform)
            print("Applied loaded transformation to 3D model actor.")

        self.fg_renderer.AddActor(self.model_actor)

        # 2. Load DRR Image
        file_ext = os.path.splitext(self.drr_image_file_path)[1].lower()
        image_reader = None
        if file_ext == ".png": image_reader = vtk.vtkPNGReader()
        elif file_ext in [".jpg", ".jpeg"]: image_reader = vtk.vtkJPEGReader()
        elif file_ext == ".bmp": image_reader = vtk.vtkBMPReader()
        elif file_ext in [".tif", ".tiff"]: image_reader = vtk.vtkTIFFReader()
        else:
            print(f"Unsupported DRR image extension '{file_ext}'. Using dummy image.")
            self.drr_image_data = vtk.vtkImageData(); self.drr_image_data.SetDimensions(100,100,1)
            self.drr_image_data.AllocateScalars(vtk.VTK_UNSIGNED_CHAR,3); self.drr_image_data.GetPointData().GetScalars().Fill(0)
            
        if image_reader:
            image_reader.SetFileName(self.drr_image_file_path)
            try:
                image_reader.Update()
                self.drr_image_data = image_reader.GetOutput()
                if not self.drr_image_data: raise ValueError("Image reader produced no output.")
            except Exception as e:
                print(f"Error loading DRR image '{self.drr_image_file_path}': {e}. Using dummy image.")
                self.drr_image_data = vtk.vtkImageData(); self.drr_image_data.SetDimensions(self.render_window.GetSize()[0], self.render_window.GetSize()[1],1)
                self.drr_image_data.AllocateScalars(vtk.VTK_UNSIGNED_CHAR,3); self.drr_image_data.GetPointData().GetScalars().Fill(10)

        self.drr_image_actor.SetInputData(self.drr_image_data)
        
        # 3. Setup Background Camera for DRR Image
        if self.drr_image_data:
            bg_cam = self.bg_renderer.GetActiveCamera(); bg_cam.ParallelProjectionOn()
            img_dims = self.drr_image_data.GetDimensions()
            img_origin = self.drr_image_data.GetOrigin(); img_spacing = self.drr_image_data.GetSpacing()
            focal_x = img_origin[0] + (img_dims[0] - 1) * img_spacing[0] / 2.0
            focal_y = img_origin[1] + (img_dims[1] - 1) * img_spacing[1] / 2.0
            bg_cam.SetFocalPoint(focal_x, focal_y, 0)
            bg_cam.SetPosition(focal_x, focal_y, 1) 
            bg_cam.SetViewUp(0, 1, 0)
            parallel_scale_val = (img_dims[1] -1 ) * img_spacing[1] / 2.0
            if parallel_scale_val <=0 : parallel_scale_val = 1.0
            bg_cam.SetParallelScale(parallel_scale_val)
            self.bg_renderer.ResetCameraClippingRange()

    def start(self):
        self.render_window.Render()
        self.render_window_interactor.Initialize()
        self.render_window_interactor.Start()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Overlay STL model on DRR image.")
    parser.add_argument('--stl_path', dest="stl_path", type=str, required=False, help='Path to STL file.', default='labels/stl/1.stl')
    parser.add_argument('--data_path', dest="data_path", type=str, required=False, help='Path to data dir.', default='data')
    args = parser.parse_args()

    # data path
    name = args.stl_path.split('/')[-1].split('.')[0]
    data_path = os.path.join(args.data_path, name)

    # --- Step 1: Generate the X-Ray DRR Image File ---
    # You need to run this part (or have the image ready) before running the interactive app.
    # Make sure 'your_model.stl' exists or a dummy will be created by generate_stl_xray_projection.
    
    drr_output_file = os.path.join(data_path, "xray.png")
    label_file = os.path.join(data_path, "label.txt")

    app = StaticDRROverlayApp(
        stl_file_path=args.stl_path,
        transform_matrix_file_path=label_file,
        drr_image_file_path=drr_output_file,
        drr_view_axis='Z', # Pass the view axis used for DRR
            drr_invert_view_direction=False # Pass inversion flag
    )
    app.start()