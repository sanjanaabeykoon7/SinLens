import pandas as pd
from PIL import Image
import os

base = r"D:\Downloads\SinOCR-handwritten\handwritten-data\train"

# Look at the CSV
df = pd.read_csv(os.path.join(base, "data.csv"))
print(df.head(10))
print(df.shape)
print(df.columns.tolist())

# Check a few image sizes
img_folder = os.path.join(base, "images")
sample_files = os.listdir(img_folder)[:5]
for f in sample_files:
    img = Image.open(os.path.join(img_folder, f))
    print(f, img.size, img.mode)