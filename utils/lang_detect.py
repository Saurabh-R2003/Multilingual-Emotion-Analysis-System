from langdetect import detect
import langid

SUPPORTED_LANGS = ['en', 'hi', 'kn', 'te', 'bn']

# Optionally, add fasttext fallback here

def detect_language(text):
    try:
        lang = detect(text)
        if lang in SUPPORTED_LANGS:
            return lang
        # Map similar codes if needed
        if lang == 'ta':
            return 'te'  # fallback for Telugu
        if lang == 'gu':
            return 'bn'  # fallback for Bengali
        return 'en'  # default fallback
    except Exception:
        pass
    # Fallback to langid
    lang, _ = langid.classify(text)
    if lang in SUPPORTED_LANGS:
        return lang
    return 'en'  # default fallback 