from flask import Flask, request, jsonify, render_template
from models.emotion_model import detect_emotion
from models.translate import translate_text
from models.explain import generate_explanation
from utils.lang_detect import detect_language
from audio.whisper_transcribe import transcribe_audio
from models.ocr import extract_text_from_image
import os
from langdetect import detect, DetectorFactory
import langid

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    input_type = request.form.get('type')
    target_lang = request.form.get('target_lang', 'en') # Retrieve target_lang here
    if input_type == 'text':
        text = request.form.get('text')
        return process_text(text, target_lang)
    elif input_type == 'audio':
        if 'file' not in request.files:
            return jsonify({'error': 'No audio file uploaded'}), 400
        audio_file = request.files['file']
        return process_audio(audio_file, target_lang) # Pass target_lang
    elif input_type == 'image':
        if 'file' not in request.files:
            return jsonify({'error': 'No image file uploaded'}), 400
        image_file = request.files['file']
        return process_image(image_file, target_lang) # Pass target_lang
    else:
        return jsonify({'error': 'Invalid input type'}), 400

def process_text(text, target_lang='en'):
    lang = detect_language(text)
    
    text_en = translate_text(text, src_lang=lang, tgt_lang='en') if lang != 'en' else text
    emotion = detect_emotion(text_en)
    
    explanation_en = generate_explanation(text_en, emotion)
    
    # Translate explanation back to original detected language (if needed)
    explanation_orig = translate_text(explanation_en, src_lang='en', tgt_lang=lang) if lang != 'en' else explanation_en

    # Translate explanation to user-selected target language (if different)
    explanation_translated = translate_text(explanation_en, src_lang='en', tgt_lang=target_lang) if target_lang != 'en' else explanation_en

    translated_text = translate_text(text_en, src_lang='en', tgt_lang=target_lang) if target_lang != 'en' else text_en

    return jsonify({
        'emotion': emotion,
        'explanation': explanation_orig,
        'explanation_translated': explanation_translated,
        'translated_text': translated_text
    })

def process_audio(audio_file, target_lang='en', spoken_lang=''):
    """
    Process audio file with improved transcription and optional diagnostics.
    
    Args:
        audio_file: Uploaded audio file object
        target_lang: Target language for translation ('en', 'hi', etc.)
        spoken_lang: Specific language code if known, empty string for auto-detect
    
    Returns:
        JSON response with transcription, emotion analysis, and translations
    """
    try:
        # Optional: Add audio quality diagnostics for troubleshooting
        # Uncomment these lines if you want to see audio quality info in logs
        # from audio.whisper_transcribe import diagnose_audio_quality
        # diagnostics = diagnose_audio_quality(audio_file)
        # print(f"Audio diagnostics: {diagnostics}")
        # audio_file.seek(0)  # Reset file pointer after diagnostics
        
        # Use user-selected spoken language if provided, else let the model auto-detect
        language_param = spoken_lang if spoken_lang else None
        text, detected_lang = transcribe_audio(audio_file, language=language_param)

        if not text:
            return jsonify({"error": "Could not extract text from audio"}), 400

        print(f"Transcribed text: {text[:100]}...")  # Log first 100 chars
        print(f"Detected language: {detected_lang}")

        # Convert detected language to match your translation system if needed
        # Whisper returns 2-letter ISO codes ('en', 'hi') but your translate function might expect different format
        lang_mapping = {
            'en': 'en',
            'hi': 'hi', 
            'kn': 'kn',
            'te': 'te',
            'bn': 'bn'
        }
        
        # Use mapped language or fallback to detected_lang
        mapped_detected_lang = lang_mapping.get(detected_lang, detected_lang)

        # Translate to target language if different from detected
        if mapped_detected_lang != target_lang:
            try:
                translated_text = translate_text(text, src_lang=mapped_detected_lang, tgt_lang=target_lang)
            except Exception as e:
                print(f"Translation error: {e}")
                translated_text = text  # Fallback to original text
        else:
            translated_text = text

        # Convert to English for emotion detection (if not already English)
        if mapped_detected_lang != 'en':
            try:
                text_en = translate_text(text, src_lang=mapped_detected_lang, tgt_lang='en')
            except Exception as e:
                print(f"English translation error: {e}")
                text_en = text  # Fallback to original text
        else:
            text_en = text

        # Detect emotion and generate explanation
        try:
            emotion = detect_emotion(text_en)
            explanation_en = generate_explanation(text_en, emotion)
        except Exception as e:
            print(f"Emotion detection error: {e}")
            emotion = "neutral"  # Fallback emotion
            explanation_en = "Unable to analyze emotion at this time."

        # Translate explanation to target language if necessary
        if target_lang != 'en':
            try:
                explanation_translated = translate_text(explanation_en, src_lang='en', tgt_lang=target_lang)
            except Exception as e:
                print(f"Explanation translation error: {e}")
                explanation_translated = explanation_en  # Fallback to English
        else:
            explanation_translated = explanation_en

        # Return comprehensive response
        response_data = {
            "original_text": text,                           # In detected language
            "detected_language": detected_lang,              # Language code detected by Whisper
            "emotion": emotion,                              # Detected emotion
            "explanation": explanation_en,                   # Always in English
            "translated_text": translated_text,              # In target language
            "explanation_translated": explanation_translated, # In target language
            "success": True
        }
        
        return jsonify(response_data)

    except Exception as e:
        print(f"❌ Process audio error: {e}")
        return jsonify({
            "error": f"Audio processing failed: {str(e)}",
            "success": False
        }), 500

def process_image(image_file, target_lang='en'): # Accept target_lang
    original_text = extract_text_from_image(image_file)
    text_result = process_text(original_text, target_lang)
    text_result_data = text_result.get_json()

    # Add original OCR text in the response
    text_result_data['original_text'] = original_text

    return jsonify(text_result_data)


if __name__ == '__main__':
    app.run(debug=True)