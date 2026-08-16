from jiwer import cer

actual = "සබද අපි කදු නොවෙමු උනුන් පරයා නැගෙන"
predicted = "ප්බඋ ගති කළ ගා ~හුක්‌ අරයා භැගගාක"

result = cer(actual, predicted)
print(f"CER: {result:.2%}")