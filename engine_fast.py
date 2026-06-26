import os
import json
import torch
import librosa
import numpy as np
import soundfile as sf
from pathlib import Path
from faster_whisper import WhisperModel
from pyannote.audio import Pipeline
from deep_translator import GoogleTranslator
from scipy import signal
from typing import Dict, List, Tuple, Any
import warnings
warnings.filterwarnings('ignore')
from dotenv import load_dotenv

load_dotenv()

# Global models
whisper_model = None
diarization_pipeline = None
models_loaded = False

def initialize_models():
    """Initialize ML models"""
    global whisper_model, diarization_pipeline, models_loaded
    
    if models_loaded:
        return
    
    print("Loading Whisper (medium)...")
    whisper_model = WhisperModel(
        "medium",  # Better quality
        device="cuda" if torch.cuda.is_available() else "cpu",
        compute_type="float32"
    )
    
    print("Loading Pyannote (speaker diarization)...")
    diarization_pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        token=os.getenv("HF_TOKEN")
    )
    
    models_loaded = True
    print("Models loaded successfully!")

def detect_language(audio_path: str, transcript: str = "") -> str:
    """Detect language from audio or transcript"""
    try:
        if transcript:
            from langdetect import detect
            return detect(transcript)
    except:
        pass
    
    try:
        segments, info = whisper_model.transcribe(audio_path, language=None)
        return info.language if hasattr(info, 'language') else "en"
    except:
        return "en"

def calculate_pitch(audio_segment: np.ndarray, sr: int) -> float:
    """Calculate average pitch using pYIN algorithm"""
    try:
        f0, voiced_flag, voiced_probs = librosa.pyin(
            audio_segment,
            fmin=librosa.note_to_hz("C2"),
            fmax=librosa.note_to_hz("C7"),
            sr=sr
        )
        
        pitch_values = f0[~np.isnan(f0)]
        
        if len(pitch_values) > 0:
            avg_pitch = float(np.median(pitch_values))
        else:
            avg_pitch = 0.0
        
        return round(avg_pitch, 2)
    except:
        return 0.0

def calculate_energy(audio_segment: np.ndarray) -> float:
    """Calculate RMS energy"""
    try:
        rms = librosa.feature.rms(y=audio_segment)[0]
        avg_energy = float(np.mean(rms))
        return round(avg_energy, 4)
    except:
        return 0.0

def estimate_gender(pitch: float) -> str:
    """Estimate gender based on pitch"""
    if pitch == 0:
        return "Unknown"
    
    if pitch < 165:
        return "Male"
    elif pitch < 255:
        return "Female"
    else:
        return "Unknown"

def estimate_age(pitch: float, energy: float) -> str:
    """Estimate age group based on pitch and energy"""
    if pitch == 0:
        return "Unknown"
    
    if pitch < 170:
        return "Adult"
    elif pitch < 250:
        return "Young Adult"
    else:
        return "Child"

def translate_to_english(text: str, detected_language: str) -> str:
    """Translate text to English"""
    if not text.strip() or detected_language == "en":
        return text
    
    try:
        translator = GoogleTranslator(source="auto", target="en")
        return translator.translate(text)
    except Exception as e:
        print(f"Translation error: {e}")
        return text

def transcribe_segment(audio_path: str, start_time: float, end_time: float) -> str:
    """Transcribe audio segment"""
    try:
        y, sr = librosa.load(audio_path, sr=16000)
        start_sample = int(start_time * sr)
        end_sample = int(end_time * sr)
        segment = y[start_sample:end_sample]
        
        if len(segment) == 0:
            return ""
        
        segments, info = whisper_model.transcribe(segment, sr=sr)
        transcript = " ".join([seg.text for seg in segments])
        return transcript.strip()
    except Exception as e:
        print(f"Transcription error: {e}")
        return ""

def perform_diarization(audio_path: str) -> List[Dict]:
    """Perform speaker diarization"""
    print("  Detecting speakers...")
    try:
        # Load audio as tensor
        y, sr = librosa.load(audio_path, sr=16000)
        duration = librosa.get_duration(y=y, sr=sr)
        waveform = torch.from_numpy(y).float().unsqueeze(0)
        audio_dict = {"waveform": waveform, "sample_rate": sr}
        
        # Run diarization
        diarization = diarization_pipeline(audio_dict)
        speakers_data = []
        
        # Extract speaker turns using itertracks
        if hasattr(diarization, 'itertracks'):
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                speakers_data.append({
                    "start": float(turn.start),
                    "end": float(turn.end),
                    "speaker": str(speaker)
                })
        
        if speakers_data:
            print(f"  Found {len(speakers_data)} speaker segments")
            return speakers_data
        else:
            print("  No speakers found, using fallback")
            return [{"start": 0.0, "end": duration, "speaker": "Speaker_1"}]
            
    except Exception as e:
        print(f"  Diarization error: {e} - using fallback")
        y, sr = librosa.load(audio_path, sr=16000)
        duration = librosa.get_duration(y=y, sr=sr)
        return [{"start": 0.0, "end": duration, "speaker": "Speaker_1"}]

def process_audio(audio_path: str) -> Dict[str, Any]:
    """Main audio processing pipeline - MEDIUM + MULTI-SPEAKER"""
    initialize_models()
    
    try:
        print("Starting audio processing...")
        
        # Load audio
        y, sr = librosa.load(audio_path, sr=16000)
        duration = librosa.get_duration(y=y, sr=sr)
        
        # Get speaker segments
        speakers_data = perform_diarization(audio_path)
        
        print("Transcribing and analyzing speakers...")
        results = []
        
        for idx, segment in enumerate(speakers_data):
            start_time = segment["start"]
            end_time = segment["end"]
            speaker_id = segment["speaker"]
            
            # Transcribe segment
            original_transcript = transcribe_segment(audio_path, start_time, end_time)
            
            if not original_transcript:
                continue
            
            # Detect language
            detected_language = detect_language(audio_path, original_transcript)
            
            # Translate
            english_translation = translate_to_english(original_transcript, detected_language)
            
            # Extract segment audio for analysis
            start_sample = int(start_time * sr)
            end_sample = int(end_time * sr)
            segment_audio = y[start_sample:end_sample]
            
            # Calculate features
            pitch = calculate_pitch(segment_audio, sr)
            energy = calculate_energy(segment_audio)
            gender = estimate_gender(pitch)
            age_group = estimate_age(pitch, energy)
            confidence = round(min(100.0, 85.0 + (energy * 100)), 2)
            
            results.append({
                "start": round(start_time, 2),
                "end": round(end_time, 2),
                "speaker": speaker_id,
                "language": detected_language,
                "original_transcript": original_transcript,
                "english_translation": english_translation,
                "pitch": pitch,
                "energy": energy,
                "gender": gender,
                "age_group": age_group,
                "confidence": confidence
            })
        
        # Summary
        if results:
            pitches = [r["pitch"] for r in results if r["pitch"] > 0]
            energies = [r["energy"] for r in results if r["energy"] > 0]
            
            summary = {
                "total_speakers": len(set(r["speaker"] for r in results)),
                "duration": round(duration, 2),
                "average_pitch": round(np.mean(pitches), 2) if pitches else 0.0,
                "average_energy": round(np.mean(energies), 4) if energies else 0.0,
                "primary_language": results[0]["language"],
                "languages": list(set(r["language"] for r in results))
            }
        else:
            summary = {
                "total_speakers": 0,
                "duration": round(duration, 2),
                "average_pitch": 0.0,
                "average_energy": 0.0,
                "primary_language": "Unknown",
                "languages": []
            }
        
        print("Done.")
        return {
            "success": True,
            "summary": summary,
            "results": results
        }
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return {
            "success": False,
            "error": str(e)
        }
