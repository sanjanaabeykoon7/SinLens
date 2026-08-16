import pytesseract
from PIL import Image
from jiwer import cer

pytesseract.pytesseract.tesseract_cmd = r'D:\Program Files\Tesseract-OCR\tesseract.exe'

TESSDATA = r'D:\Assignments\BSc\Sem2\Research\SinLens\tessdata'

# Printed text test
image = Image.open('test_images/00a09262-fa58-4906-9246-b22f11aec691.png')
result = pytesseract.image_to_string(
    image,
    lang='sin_sinlens',
    config=f'--tessdata-dir {TESSDATA}'
)

actual = "සබද අපි කදු නොවෙමු උනුන් පරයා නැගෙන"
predicted = result.strip()

print("Actual:   ", actual)
print("Predicted:", predicted)
print(f"CER: {cer(actual, predicted):.2%}")