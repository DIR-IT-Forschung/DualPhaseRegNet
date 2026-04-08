import subprocess
import os

def run_mrsegmentator(input_dir, output_dir):
    """
    Execute MRSegmentator CLI to generate organ masks from NIfTI images.

    Parameters
    ----------
    input_dir : str
        Path to the directory containing resampled .nii.gz scans.
    output_dir : str
        Path where the generated segmentation masks will be saved.
    
    Raises
    ------
    subprocess.CalledProcessError
        If the mrsegmentator command fails.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")

    print(f"Starting segmentation for: {input_dir}")
    
    # Executing the external CLI tool
    subprocess.run([
        "mrsegmentator",
        "--input", input_dir,
        "--outdir", output_dir
    ], check=True)
    
    print(f"Successfully saved masks to: {output_dir}")

def main():
    """
    Main entry point to run segmentation on both AP and PVP phases.
    """
    base_path = "/home/hanyi/liver_project/full_dataset"

    # Define phase configurations: (input_folder, output_folder)
    phases = [
        ("AP_correction_resampled", "AP_correction_resampled_masks"),
        ("PVP_correction_resampled", "PVP_correction_resampled_masks")
    ]

    for in_name, out_name in phases:
        input_path = os.path.join(base_path, in_name)
        output_path = os.path.join(base_path, out_name)
        
        try:
            run_mrsegmentator(input_path, output_path)
        except subprocess.CalledProcessError as e:
            print(f"Error during segmentation of {in_name}: {e}")
        except Exception as e:
            print(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    main()