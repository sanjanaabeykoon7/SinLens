import pytesseract
from PIL import Image

pytesseract.pytesseract.tesseract_cmd = r'D:\Program Files\Tesseract-OCR\tesseract.exe'

# Replace with your actual image filename
image_path = 'image_91.png'

image = Image.open(image_path)

# Run OCR with Sinhala language
result = pytesseract.image_to_string(image, lang='sin')

print("OCR Result:")
print(result)