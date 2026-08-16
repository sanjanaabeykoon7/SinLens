import os

project_dir = r"D:\Assignments\BSc\Sem2\Research\SinLens"
train_dir = os.path.join(project_dir, "output", "printed_train")

listfile_path = os.path.join(project_dir, "output", "printed_train.txt")

lines = []
for filename in os.listdir(train_dir):
    if filename.endswith('.png'):
        full_path = os.path.join(train_dir, filename)
        lines.append(full_path)

with open(listfile_path, 'w', encoding='utf-8') as f:
    for line in lines:
        f.write(line + '\n')

print(f"List file created with {len(lines)} entries.")
print(f"Saved to: {listfile_path}")