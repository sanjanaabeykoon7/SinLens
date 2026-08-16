import pandas as pd

# Check handwritten
hw = pd.read_csv('data/train/hw_labels.csv', encoding='utf-8')
print("Handwritten columns:", hw.columns.tolist())
print(hw.head(3))

print("---")

# Check printed
pr = pd.read_csv('data/train/printed_labels.csv', encoding='utf-8')
print("Printed columns:", pr.columns.tolist())
print(pr.head(3))