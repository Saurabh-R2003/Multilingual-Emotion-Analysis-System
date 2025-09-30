import tempfile
import os
import warnings
from faster_whisper import WhisperModel
from pydub import AudioSegment
import numpy as np

# Suppress deprecated resume_download warning
warnings.filterwarnings("ignore", category=FutureWarning)

# Ensure ffmpeg is found by PyDub
if not AudioSegment.converter:
    AudioSegment.converter = "ffmpeg"

# Load model with better quality settings
model = WhisperModel(
    "medium",           
    device="cpu",
    compute_type="int8"
)

# Supported language codes for output display
ALLOWED_LANG_CODES = {
    'eng': 'English',
    'hin': 'Hindi',
    'kan': 'Kannada',
    'tel': 'Telugu',
    'ben': 'Bengali'
}

def preprocess_audio(file_path):
    """Convert audio to mono, 16kHz WAV with quality preservation."""
    try:
        audio = AudioSegment.from_file(file_path)
        
        # Get original sample rate for comparison
        original_sr = audio.frame_rate
        print(f"Original sample rate: {original_sr}Hz")
        
        # Only downsample if necessary and use high-quality resampling
        if original_sr > 16000:
            audio = audio.set_frame_rate(16000)
        
        # Convert to mono if stereo
        if audio.channels > 1:
            audio = audio.set_channels(1)
        
        # Normalize audio levels (helps with quiet recordings)
        audio = audio.normalize()
        
        # Apply noise reduction if audio is very quiet
        if audio.max_dBFS < -20:
            audio = audio + (10 + audio.max_dBFS)  # Boost quiet audio
        
        # Create processed filename
        base_name = os.path.splitext(file_path)[0]
        processed_path = f"{base_name}_processed.wav"
        
        # Export with high quality settings
        audio.export(processed_path, format="wav", bitrate="192k")
        
        return processed_path
        
    except Exception as e:
        print(f"Error preprocessing audio: {e}")
        return file_path  # Return original if preprocessing fails

def transcribe_audio(audio_file, language=None):
    """Transcribe uploaded audio with improved settings."""
    # Create temp file with proper extension detection
    file_extension = os.path.splitext(audio_file.filename)[1] if hasattr(audio_file, 'filename') else '.wav'
    
    with tempfile.NamedTemporaryFile(suffix=file_extension, delete=False) as tmp:
        tmp.write(audio_file.read())
        tmp.flush()
        temp_path = tmp.name

    processed_path = None
    try:
        # Preprocess audio
        processed_path = preprocess_audio(temp_path)
        
        # Transcribe with improved settings (compatible with older faster-whisper versions)
        segments, info = model.transcribe(
            processed_path,
            vad_filter=True,              # Voice activity detection
            beam_size=10,                 # Increased for better accuracy
            best_of=5,                    # Multiple candidates
            temperature=0.0,              # Deterministic output
            compression_ratio_threshold=2.4,  # Skip low-quality segments
            log_prob_threshold=-1.0,      # Skip uncertain segments
            no_speech_threshold=0.6,      # Skip non-speech segments
            condition_on_previous_text=True,  # Use context
            language=language
        )
        
        # Extract text with confidence filtering
        segments_list = list(segments)
        filtered_segments = []
        
        for segment in segments_list:
            # Skip segments with very low confidence
            if hasattr(segment, 'avg_logprob') and segment.avg_logprob < -1.5:
                print(f"Skipping low-confidence segment: {segment.text[:50]}...")
                continue
            filtered_segments.append(segment.text)
        
        text = " ".join(filtered_segments).strip()
        detected_lang = info.language
        
        # Print quality metrics
        print(f"✅ Detected language: {ALLOWED_LANG_CODES.get(detected_lang, detected_lang)}")
        print(f"✅ Language probability: {info.language_probability:.2f}")
        print(f"✅ Segments processed: {len(segments_list)}")
        print(f"✅ Segments after filtering: {len(filtered_segments)}")

        return text, detected_lang

    except Exception as e:
        print(f"❌ Error during transcription: {e}")
        return "", "unknown"

    finally:
        # Cleanup temp files
        for path in [temp_path, processed_path]:
            if path and os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:
                    pass  # File might be in use

# Additional helper function for batch processing or troubleshooting
def diagnose_audio_quality(audio_file):
    """Diagnose potential audio quality issues."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(audio_file.read())
        tmp.flush()
        temp_path = tmp.name
    
    try:
        audio = AudioSegment.from_file(temp_path)
        
        diagnostics = {
            "duration": len(audio) / 1000.0,  # seconds
            "sample_rate": audio.frame_rate,
            "channels": audio.channels,
            "max_dBFS": audio.max_dBFS,
            "rms_dBFS": audio.dBFS,
        }
        
        # Quality warnings
        warnings = []
        if diagnostics["max_dBFS"] < -30:
            warnings.append("Audio is very quiet - may affect transcription")
        if diagnostics["sample_rate"] < 16000:
            warnings.append("Low sample rate - may reduce quality")
        if diagnostics["duration"] < 1:
            warnings.append("Very short audio - may be difficult to transcribe")
        if diagnostics["duration"] > 300:
            warnings.append("Long audio - consider chunking for better performance")
            
        diagnostics["warnings"] = warnings
        return diagnostics
        
    except Exception as e:
        return {"error": str(e)}
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)