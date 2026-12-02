import os
import urllib.request
import zipfile
import time

def download_and_extract():
    url = "https://physionet.org/static/published-projects/ptb-xl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip"
    zip_path = "ptb-xl.zip"
    dataset_dir = os.path.join("datasets", "ECG")
    
    print(f"Starting download of full PTB-XL dataset (approx 1.8 GB)...")
    start_time = time.time()
    urllib.request.urlretrieve(url, zip_path)
    end_time = time.time()
    
    print(f"Download completed in {end_time - start_time:.2f} seconds.")
    
    print("Extracting zip file...")
    start_time = time.time()
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall("datasets")
    end_time = time.time()
    
    print(f"Extraction completed in {end_time - start_time:.2f} seconds.")
    
    # Physionet zip typically extracts to a folder with the dataset name
    extracted_folder = os.path.join("datasets", "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3")
    
    if os.path.exists(extracted_folder):
        # We need to move the contents to datasets/ECG/
        import shutil
        print(f"Moving contents from {extracted_folder} to {dataset_dir}...")
        
        for item in os.listdir(extracted_folder):
            s = os.path.join(extracted_folder, item)
            d = os.path.join(dataset_dir, item)
            if os.path.isdir(s):
                if os.path.exists(d):
                    shutil.rmtree(d)
                shutil.copytree(s, d)
            else:
                shutil.copy2(s, d)
                
        shutil.rmtree(extracted_folder)
        print("Move completed.")
    else:
        print(f"Extracted folder {extracted_folder} not found. Check structure.")
        
    os.remove(zip_path)
    print("Cleaned up zip file.")

if __name__ == "__main__":
    download_and_extract()
