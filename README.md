# Multilingual Emotion Analysis System 🎭

A comprehensive Flask-based web application that performs intelligent emotion detection and analysis across multiple input modalities (text, audio, and images) with support for multiple Indian and international languages. Features a modern, gradient-themed UI with real-time processing and translation capabilities.

## 🌟 Key Features

### Multi-Modal Input Support
- **Text Analysis**: Direct text input for emotion detection with real-time translation
- **Audio Transcription**: High-quality speech-to-text using Faster-Whisper with advanced preprocessing
  - Support for file upload (MP3, WAV, M4A, etc.)
  - Optional spoken language selection or auto-detection
  - Real-time transcription display
- **OCR Processing**: Extract and analyze text from images using Tesseract
  - Multi-language OCR support
  - Post-extraction translation capability
  - Drag-and-drop file upload

### Advanced Emotion Detection
- Emotion classification using fine-tuned T5 model (mrm8488/t5-base-finetuned-emotion)
- AI-powered explanations via Google Gemini API
- Context-aware analysis with detailed reasoning
- Dual-language explanations (source language + target language)

### Multilingual Capabilities
- **Supported Languages**: English, Hindi, Kannada, Telugu, Bengali
- Automatic language detection using langdetect and langid
- Neural machine translation using Facebook's NLLB-200 model
- Seamless translation between any supported language pairs
- Independent source and target language selection
- Translated text preview before emotion analysis

### Audio Processing Excellence
- Voice Activity Detection (VAD) for noise filtering
- Automatic audio normalization and preprocessing
- High-quality resampling and mono conversion
- Confidence-based segment filtering
- Support for multiple audio formats
- Audio quality diagnostics for troubleshooting

### Modern Web Interface
- Clean, gradient-themed UI with smooth transitions
- Tab-based navigation (Text, Audio, Image)
- Drag-and-drop file upload with visual feedback
- Real-time loading indicators
- Responsive design for all screen sizes
- Color-coded results (success/error states)

## 🖥️ User Interface Features

- **Intuitive Tab Navigation**: Seamlessly switch between Text, Audio, and Image analysis modes
- **Drag-and-Drop Upload**: Easy file upload with visual feedback and file name display
- **Language Selection**: 
  - Target language selection for translation output
  - Spoken language selection for audio (with auto-detection option)
  - Post-extraction translation for OCR results
- **Real-Time Feedback**:
  - Loading spinner with status messages
  - Color-coded results (green for success, red for errors)
  - Translated text preview before analysis
  - Original transcription display for audio files
- **Responsive Design**: Works seamlessly on desktop and mobile devices
- **Gradient Theme**: Modern purple gradient design with smooth transitions
- **Accessibility**: Clear labels, high contrast, and semantic HTML

## 🛠️ Technology Stack

**Backend:**
- Flask (Python web framework)

**Machine Learning Models:**
- Faster-Whisper (speech recognition)
- Transformers (Hugging Face)
  - T5-base emotion detection
  - Facebook NLLB-200 translation
- Google Gemini API (explanation generation)

**Image Processing:**
- Tesseract OCR
- OpenCV
- PIL (Python Imaging Library)

**Audio Processing:**
- PyDub
- FFmpeg
- NumPy

**Language Detection:**
- langdetect
- langid

**Frontend:**
- HTML5/CSS3/JavaScript
- Vanilla JavaScript (no frameworks)
- Modern gradient-based UI design
- Responsive layout with flexbox

## 📦 Installation Requirements

### System Dependencies
```bash
# Ubuntu/Debian
sudo apt-get install ffmpeg tesseract-ocr tesseract-ocr-eng tesseract-ocr-hin tesseract-ocr-kan tesseract-ocr-tel tesseract-ocr-ben

# macOS
brew install ffmpeg tesseract tesseract-lang

# Windows
# Download and install FFmpeg from https://ffmpeg.org/download.html
# Download and install Tesseract from https://github.com/UB-Mannheim/tesseract/wiki
```

### Python Dependencies
Create a `requirements.txt` file:
```txt
flask
transformers
faster-whisper
pydub
pytesseract
opencv-python
langdetect
langid
google-generativeai
Pillow
numpy
torch
sentencepiece
```

## 🚀 Quick Start

### Access the Application

1. Clone and set up:
```bash
git clone https://github.com/yourusername/multilingual-emotion-analysis.git
cd multilingual-emotion-analysis
pip install -r requirements.txt
```

2. Configure environment:
```bash
export GEMINI_API_KEY="your_gemini_api_key_here"
```

3. Run the application:
```bash
python app.py
```

4. Open your browser and navigate to `http://localhost:5000`

### Using the Interface

**Text Analysis:**
1. Select the "Text" tab
2. Enter or paste your text
3. Choose target translation language
4. Click "Analyze Emotion"
5. View emotion, explanation, and translated text

**Audio Analysis:**
1. Select the "Audio" tab
2. Upload an audio file or drag-and-drop
3. (Optional) Select spoken language or use auto-detect
4. Choose target translation language
5. Click "Analyze Audio File"
6. View transcription, emotion analysis, and translation

**Image Analysis:**
1. Select the "Image" tab
2. Upload an image with text
3. Click "Extract Text & Analyze"
4. View extracted text, emotion, and explanation
5. (Optional) Translate extracted text to another language

## 📁 Project Structure

```
├── app.py                      # Main Flask application with routing
├── models/
│   ├── emotion_model.py        # T5-based emotion detection
│   ├── translate.py            # NLLB-200 translation pipeline
│   ├── explain.py              # Gemini API explanation generation
│   └── ocr.py                  # Tesseract OCR processing
├── audio/
│   └── whisper_transcribe.py   # Audio transcription with preprocessing
├── utils/
│   └── lang_detect.py          # Language detection utilities
├── templates/
│   └── index.html              # Single-page web application UI
└── static/                     # (Optional) CSS/JS assets
```

## 🔧 API Endpoints

### `/analyze` (POST)
Main endpoint for processing all input types.

**Text Input Parameters:**
- `type`: `"text"`
- `text`: The input text to analyze
- `target_lang`: Target language code (`en`, `hi`, `kn`, `te`, `bn`)

**Audio Input Parameters:**
- `type`: `"audio"`
- `file`: Audio file (MP3, WAV, M4A, etc.)
- `target_lang`: Target language for translation
- `spoken_lang`: (Optional) Spoken language code or empty for auto-detection

**Image Input Parameters:**
- `type`: `"image"`
- `file`: Image file (JPG, PNG, etc.)
- `target_lang`: Target language for translation

**Response:**
```json
{
  "emotion": "joy",
  "explanation": "Detailed explanation in source language",
  "explanation_translated": "Explanation in target language",
  "translated_text": "Text translated to target language",
  "original_text": "Original extracted/transcribed text",
  "detected_language": "en"
}
```

## 🎯 Use Cases

- **Customer Feedback Analysis**: Analyze sentiment in multilingual customer reviews and support tickets
- **Mental Health Support**: Detect emotions in user communications for wellness applications
- **Content Moderation**: Identify potentially harmful emotional content across languages
- **Accessibility Tools**: Convert speech and images to analyzed text across languages
- **Educational Applications**: Language learning with emotional context and real-time feedback
- **Social Media Monitoring**: Track emotional sentiment in multilingual social posts
- **Voice Assistant Integration**: Add emotion awareness to voice-based applications
- **Document Processing**: Extract and analyze emotional content from scanned documents

## 🔒 Privacy & Security

- All processing is done server-side
- Temporary files are automatically cleaned up
- No persistent storage of user data
- API keys should be stored securely in environment variables

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Faster-Whisper for high-quality speech recognition
- Hugging Face Transformers for NLP models
- Google Gemini for AI-powered explanations
- Facebook's NLLB for multilingual translation

## 📧 Contact

Your Name - Saurabh R

Project Link: [https://github.com/yourusername/multilingual-emotion-analysis](https://github.com/Saurabh-R2003/Multilingual-Emotion-Analysis-System)

---

⭐ Star this repository if you find it helpful!