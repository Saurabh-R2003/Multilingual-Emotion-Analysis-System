import pytesseract
from PIL import Image
import numpy as np
import cv2
import langid
from langdetect import detect

# Path to tesseract executable (adjust if needed)
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# Supported language code mapping
tesseract_lang_map = {
    'en': 'eng',
    'hi': 'hin',
    'kn': 'kan',
    'te': 'tel',
    'bn': 'ben'
}

def extract_text_from_image(image_file):
    try:
        image = preprocess_image(image_file)

        # First OCR run with all known languages
        raw_text = pytesseract.image_to_string(image, lang='+'.join(tesseract_lang_map.values()))

        # Detect language
        try:
            lang_detected = detect(raw_text)
        except:
            lang_detected = langid.classify(raw_text)[0]

        print(f"[INFO] Detected language in image: {lang_detected}")

        tesseract_lang = tesseract_lang_map.get(lang_detected, 'eng')

        # Final refined OCR with detected language only
        refined_text = pytesseract.image_to_string(image, lang=tesseract_lang)

        return refined_text.strip()

    except Exception as e:
        print(f"[ERROR] OCR failed: {e}")
        return ""

def preprocess_image(image_file):
    image_file.seek(0)  # rewind the stream
    file_bytes = np.asarray(bytearray(image_file.read()), dtype=np.uint8)

    # Convert to grayscale
    image = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)

    # Simple threshold
    _, thresh = cv2.threshold(image, 150, 255, cv2.THRESH_BINARY)

    # Convert to PIL image for pytesseract
    return Image.fromarray(thresh).convert('RGB')
