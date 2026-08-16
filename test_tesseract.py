import pytesseract
from PIL import Image

# Tell pytesseract where tesseract is installed
pytesseract.pytesseract.tesseract_cmd = r'D:\Program Files\Tesseract-OCR\tesseract.exe'

# Check available languages
langs = pytesseract.get_languages()
print("Available languages:", langs)

# Check if Sinhala is available
if 'sin' in langs:
    print("Sinhala language pack is ready!")
else:
    print("Sinhala NOT found - need to install language pack")