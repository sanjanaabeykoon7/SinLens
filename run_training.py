import os
import subprocess

TESSERACT_DIR = r"D:\Program Files\Tesseract-OCR"
PROJECT_DIR = r"D:\Assignments\BSc\Sem2\Research\SinLens"

os.makedirs(f"{PROJECT_DIR}/output/checkpoints", exist_ok=True)

cmd = [
    f"{TESSERACT_DIR}/lstmtraining.exe",
    "--continue_from", f"{PROJECT_DIR}/tessdata/sin.lstm",
    "--model_output", f"{PROJECT_DIR}/output/checkpoints/sin_sinlens",
    "--traineddata", f"{PROJECT_DIR}/tessdata/sin.traineddata",
    "--train_listfile", f"{PROJECT_DIR}/output/printed_train.txt",
    "--max_iterations", "400"
]

print("Starting fine-tuning...")
print("This will take 30-60 minutes. Do not close the terminal.")
print("---")

subprocess.run(cmd)