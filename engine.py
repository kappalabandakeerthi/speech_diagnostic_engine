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
import tempfile
import threading
from dotenv import load_dotenv

load_dotenv()
warnings.filterwarnings('ignore')

# Global models
whisper_model = None
diarization_pipeline = None
models_loaded = False

def initialize_models():
    """Initialize all ML models"""
    global whisper_model, diarization_pipeline, models_loaded
    
    if models_loaded:
        return
    
    print("Loading Whisper...")
    whisper_model = WhisperModel(
        "medium",
        device="cuda" if torch.cuda.is_available() else "cpu",
        compute_type="float32"
    )
    
    print("Loading Pyannote...")
    diarization_pipeline = Pipeline.from_pretrained(
    "pyannote/speaker-diarization-3.1",
    token=os.getenv("HF_TOKEN")
)
    
    models_loaded = True
    print("All models loaded successfully!")

def detect_language(audio_path: str, transcript: str = "") -> str:
    """Detect language from audio or transcript"""
    try:
        if transcript:
            from langdetect import detect
            return detect(transcript)
    except:
        pass
    
    try:
        result = whisper_model.transcribe(audio_path, language=None)
        return result.get("language", "en")
    except:
        return "en"

def extract_audio_segment(audio_path: str, start_time: float, end_time: float) -> Tuple[np.ndarray, int]:
    """Extract audio segment between timestamps"""
    y, sr = librosa.load(audio_path, sr=16000)
    start_sample = int(start_time * sr)
    end_sample = int(end_time * sr)
    segment = y[start_sample:end_sample]
    return segment, sr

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

def perform_diarization(audio_path: str) -> Dict[str, Any]:
    """Perform speaker diarization with timeout fallback"""
    print("Detecting Speakers...")
    try:
        # Get audio duration for fallback
        y, sr = librosa.load(audio_path, sr=16000)
        duration = librosa.get_duration(y=y, sr=sr)
        
        try:
            print("  Loading audio as tensor...")
            waveform = torch.from_numpy(y).float().unsqueeze(0)
            audio_dict = {"waveform": waveform, "sample_rate": sr}
            print("  Running diarization pipeline...")
            
            diarization = diarization_pipeline(audio_dict)
            print(f"  Diarization complete.")
            
            speakers_data = []
            
            # Proper Pyannote 2.1.1 API - use itertracks
            if hasattr(diarization, 'itertracks'):
                print("  Using itertracks method...")
                for turn, _, speaker in diarization.itertracks(yield_label=True):
                    speakers_data.append({
                        "start": float(turn.start),
                        "end": float(turn.end),
                        "speaker": str(speaker)
                    })
            else:
                # Fallback for different API versions
                print("  itertracks not available, using timeline...")
                for segment, speaker_label in diarization.timeline.items():
                    speakers_data.append({
                        "start": float(segment.start),
                        "end": float(segment.end),
                        "speaker": str(speaker_label)
                    })
            
            print(f"  Found {len(speakers_data)} speakers")
            if speakers_data:
                return speakers_data
            else:
                print("  No speakers detected, using fallback")
                
        except Exception as e:
            print(f"  Pipeline error: {e} - using fallback")
        
        # FALLBACK: treat whole audio as single speaker
        print("  Fallback: treating audio as single speaker")
        return [{"start": 0.0, "end": duration, "speaker": "Speaker_1"}]
        
    except Exception as e:
        print(f"Diarization error: {e}")
        return []

def merge_speaker_segments(speakers_data: List[Dict]) -> List[Dict]:
    """Merge consecutive segments from same speaker"""
    if not speakers_data:
        return []
    
    merged = []
    current = speakers_data[0].copy()
    
    for segment in speakers_data[1:]:
        if segment["speaker"] == current["speaker"]:
            current["end"] = segment["end"]
        else:
            merged.append(current)
            current = segment.copy()
    
    merged.append(current)
    return merged

def transcribe_segment(audio_path: str, start_time: float, end_time: float) -> str:
    """Transcribe audio segment"""
    try:
        y, sr = librosa.load(audio_path, sr=16000)
        start_sample = int(start_time * sr)
        end_sample = int(end_time * sr)
        segment = y[start_sample:end_sample]
        
        # Use Windows-compatible temp directory
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            temp_path = tmp.name
        
        sf.write(temp_path, segment, sr)
        
        segments, info = whisper_model.transcribe(temp_path)
        transcript = " ".join([segment.text for segment in segments])
        
        if os.path.exists(temp_path):
            os.remove(temp_path)
        
        return transcript.strip()
    except Exception as e:
        print(f"Transcription error: {e}")
        return ""

def process_audio(audio_path: str) -> Dict[str, Any]:
    """Main audio processing pipeline"""
    initialize_models()
    
    try:
        print("Starting audio processing...")
        
        # Get audio duration
        y, sr = librosa.load(audio_path, sr=16000)
        duration = librosa.get_duration(y=y, sr=sr)
        
        # Perform diarization
        speakers_data = perform_diarization(audio_path)
        speakers_data = merge_speaker_segments(speakers_data)
        
        if not speakers_data:
            speakers_data = [{"start": 0, "end": duration, "speaker": "Speaker_0"}]
        
        # Process each speaker segment
        print("Transcribing...")
        results = []
        speaker_stats = {}
        
        for idx, segment in enumerate(speakers_data):
            start_time = segment["start"]
            end_time = segment["end"]
            speaker_id = segment["speaker"]
            
            # Transcribe
            original_transcript = transcribe_segment(audio_path, start_time, end_time)
            
            if not original_transcript:
                continue
            
            # Detect language
            print("Detecting language...")
            detected_language = detect_language(audio_path, original_transcript)
            
            # Translate
            print("Translating...")
            english_translation = translate_to_english(original_transcript, detected_language)
            
            # Extract segment for analysis
            audio_segment, segment_sr = extract_audio_segment(audio_path, start_time, end_time)
            
            # Calculate features
            pitch = calculate_pitch(audio_segment, segment_sr)
            energy = calculate_energy(audio_segment)
            
            # Estimate attributes
            gender = estimate_gender(pitch)
            age_group = estimate_age(pitch, energy)
            
            # Calculate confidence
            confidence = round(min(100.0, 85.0 + (energy * 100)), 2)
            
            result_entry = {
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
            }
            
            results.append(result_entry)
            
            # Update speaker statistics
            if speaker_id not in speaker_stats:
                speaker_stats[speaker_id] = {
                    "pitches": [],
                    "energies": [],
                    "languages": set(),
                    "genders": set()
                }
            
            speaker_stats[speaker_id]["pitches"].append(pitch)
            speaker_stats[speaker_id]["energies"].append(energy)
            speaker_stats[speaker_id]["languages"].add(detected_language)
            speaker_stats[speaker_id]["genders"].add(gender)
        
        # Calculate summary statistics
        summary = {
            "total_speakers": len(results),
            "duration": round(duration, 2),
            "average_pitch": 0.0,
            "average_energy": 0.0,
            "primary_language": "Unknown",
            "languages": []
        }
        
        if results:
            pitches = [r["pitch"] for r in results if r["pitch"] > 0]
            energies = [r["energy"] for r in results if r["energy"] > 0]
            
            if pitches:
                summary["average_pitch"] = round(np.mean(pitches), 2)
            if energies:
                summary["average_energy"] = round(np.mean(energies), 4)
            
            languages = set(r["language"] for r in results)
            summary["languages"] = list(languages)
            if languages:
                summary["primary_language"] = list(languages)[0]
        
        print("Done.")
        
        return {
            "success": True,
            "summary": summary,
            "results": results,
            "speaker_count": len(set(r["speaker"] for r in results))
        }
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {
            "success": False,
            "error": str(e)
        }
