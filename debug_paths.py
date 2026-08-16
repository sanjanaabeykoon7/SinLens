import pandas as pd
import os

df = pd.read_csv('data/test/printed_labels.csv', encoding='utf-8')
print("Columns:", df.columns.tolist())
print("First row:", df.iloc[0])
print()

# Check first 5 image paths
for _, row in df.head(5).iterrows():
    img_path = f"data/test/printed/{row['file_name']}.png"
    print(f"Path: {img_path} | Exists: {os.path.exists(img_path)}")