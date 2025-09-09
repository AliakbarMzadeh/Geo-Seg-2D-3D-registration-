from scripts.niftii_to_stl import nifti_to_stl
from scripts.generate_stl_xray_projection import generate_xray_projections
from scripts.preprocess import preprocess
import sys 
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate dataset from NIfTI files.")
    parser.add_argument('--nifti_dir', dest="nifti_dir", type=str, required=False, help='Directory containing NIfTI files.', default='labels/niftii')
    parser.add_argument('--stl_dir', dest="stl_dir", type=str, required=False, help='Directory to save STL files.', default='labels/stl')
    parser.add_argument('--data_dir', dest="data_dir", type=str, required=False, help='Directory to save data.', default='data')
    args = parser.parse_args()

    print("Generating STL files from NIfTI files...")
    nifti_to_stl(args.nifti_dir, args.stl_dir)
    print("Generating X-ray projections from STL files...")
    generate_xray_projections(args.stl_dir, args.data_dir)
    print("Preprocessing 3D volumes...")
    preprocess(args.data_dir, args.nifti_dir)
    print("Dataset generation completed.")
    sys.exit(0)
