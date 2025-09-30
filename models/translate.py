from transformers import pipeline

# Use NLLB for more languages
try:
    translator = pipeline(
        'translation',
        model='facebook/nllb-200-distilled-600M',
        # force_download=True   # Uncomment if needed
    )
except Exception:
    translator = None

# Map ISO codes to NLLB codes
LANG_MAP = {
    'en': 'eng_Latn',
    'hi': 'hin_Deva',
    'kn': 'kan_Knda',
    'te': 'tel_Telu',
    'bn': 'ben_Beng',
}

def translate_text(text, src_lang, tgt_lang):
    if not translator or src_lang == tgt_lang:
        return text
    src = LANG_MAP.get(src_lang, 'eng_Latn')
    tgt = LANG_MAP.get(tgt_lang, 'eng_Latn')
    return translator(text, src_lang=src, tgt_lang=tgt)[0]['translation_text']