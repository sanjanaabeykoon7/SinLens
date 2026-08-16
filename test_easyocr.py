import easyocr

reader = easyocr.Reader(['si'])

result = reader.readtext('test_images/image_895.png', detail=0)
print("EasyOCR Result:", result)