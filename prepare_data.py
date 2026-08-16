import pandas as pd
import shutil
import os

def prepare(csv_path, images_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)
    
    df = pd.read_csv(csv_path, encoding='utf-8')
    
    success = 0
    missing = 0
    
    for _, row in df.iterrows():
        filename = str(row['file_name'])
        text = str(row['text'])
        
        # Find image file
        img_src = os.path.join(images_folder, filename + '.png')
        
        if not os.path.exists(img_src):
            missing += 1
            continue
        
        # Copy image to output folder
        img_dst = os.path.join(output_folder, filename + '.png')
        shutil.copy(img_src, img_dst)
        
        # Create ground truth text file
        gt_file = os.path.join(output_folder, filename + '.gt.txt')
        with open(gt_file, 'w', encoding='utf-8') as f:
            f.write(text)
        
        success += 1
    
    print(f"Done! {success} pairs created, {missing} images missing.")

# Prepare handwritten train data
print("Preparing handwritten training data...")
prepare(
    'data/train/hw_labels.csv',
    'data/train/handwritten',
    'output/hw_train'
)

# Prepare printed train data
print("Preparing printed training data...")
prepare(
    'data/train/printed_labels.csv',
    'data/train/printed',
    'output/printed_train'
)

print("All done!")