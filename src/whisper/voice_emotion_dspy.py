"""
voice_emotion_dspy.py

Usage:
  python voice_emotion_dspy.py         # runs real pipeline (if dependencies installed)
  python voice_emotion_dspy.py --mock  # runs quick mock pipeline without heavy deps

Pipeline:
  mic -> wav -> whisper encoder -> emotion head -> dspy reasoner -> tts
"""

import argparse
import os
import sys
import tempfile
import json
from datetime import datetime

# try import heavy deps; if missing, we'll offer a mock mode
HAS_WHISPER = True
HAS_TORCH = True
HAS_DSPY = True
HAS_SOUNDDEVICE = True
HAS_SCIPY = True
HAS_TTS = True

try:
    import whisper
except Exception:
    HAS_WHISPER = False

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception:
    HAS_TORCH = False

try:
    import dspy
except Exception:
    HAS_DSPY = False

try:
    import sounddevice as sd
except Exception:
    HAS_SOUNDDEVICE = False

try:
    from scipy.io.wavfile import write as wav_write
except Exception:
    HAS_SCIPY = False

try:
    import pyttsx3
except Exception:
    HAS_TTS = False

# -----------------------------
# Utilities: audio capture
# -----------------------------
def record_audio(duration=4, sample_rate=16000):
    """Record from default microphone for `duration` seconds and return path to WAV file."""
    if not HAS_SOUNDDEVICE or not HAS_SCIPY:
        raise RuntimeError("sounddevice and scipy are required for microphone recording.")
    print(f"[record] recording {duration}s from microphone (sr={sample_rate}) ...")
    audio = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1, dtype='float32')
    sd.wait()
    wav_path = os.path.join(tempfile.gettempdir(), f"capture_{int(datetime.utcnow().timestamp())}.wav")
    # convert float32 -1..1 to int16
    audio_int16 = (audio.flatten() * 32767).astype('int16')
    wav_write(wav_path, sample_rate, audio_int16)
    print(f"[record] saved to: {wav_path}")
    return wav_path

# -----------------------------
# Whisper encoder extractor
# -----------------------------
class WhisperEncoderWrapper:
    def __init__(self, model_name="base", device=None):
        if not HAS_WHISPER or not HAS_TORCH:
            raise RuntimeError("Whisper (and torch) are required for real encoder usage.")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[whisper] loading model '{model_name}' on {self.device} ...")
        self.model = whisper.load_model(model_name).to(self.device)
        print("[whisper] model loaded.")

    def extract_embedding(self, wav_path):
        # load audio; whisper expects float32 audio
        audio = whisper.load_audio(wav_path)
        mel = whisper.log_mel_spectrogram(audio).to(self.device)
        # Use encoder to get representations (the internals may vary by whisper version)
        with torch.no_grad():
            enc = self.model.encoder(mel)  # shape [T, dim]
        # mean-pool over time
        embedding = enc.mean(dim=0).cpu()
        return embedding  # torch tensor (dim,)

# -----------------------------
# Emotion head (trainable)
# -----------------------------
class EmotionHead(nn.Module):
    def __init__(self, input_dim=768, hidden=128, num_classes=5):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden)
        self.fc2 = nn.Linear(hidden, num_classes)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        return self.fc2(x)

# Helper to run emotion classifier (real or mock)
def predict_emotion_from_embedding(embedding, emotion_head=None, labels=None):
    """
    embedding: torch tensor (dim,) or list/np array if mock
    emotion_head: a trained EmotionHead (torch.nn.Module)
    labels: list of labels
    returns: (label, scores_dict)
    """
    if labels is None:
        labels = ["neutral", "happy", "sad", "angry", "fearful"]
    # Mock mode if no torch model
    if emotion_head is None:
        # naive heuristic using random or simple energy: we'll pick neutral/happy/angry by a hash
        import numpy as np
        vec = (embedding if not hasattr(embedding, "cpu") else embedding.cpu().numpy())
        score = float(np.mean(vec)) if hasattr(vec, "__len__") else float(vec)
        idx = int(abs(int((score * 1000)) % len(labels)))
        label = labels[idx]
        # create fake scores
        scores = {lab: float((idx == i) * 0.9 + 0.1/len(labels)) for i, lab in enumerate(labels)}
        return label, scores
    else:
        # real classifier
        emotion_head.eval()
        with torch.no_grad():
            if hasattr(embedding, "unsqueeze"):
                emb = embedding.unsqueeze(0).to(next(emotion_head.parameters()).device)  # (1, dim)
            else:
                emb = torch.tensor(embedding).float().unsqueeze(0)
            logits = emotion_head(emb)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
        idx = int(probs.argmax())
        scores = {lab: float(probs[i]) for i, lab in enumerate(labels)}
        return labels[idx], scores

# -----------------------------
# DSPy Reasoner
# -----------------------------
def build_dspy_reasoner(lm_name="openai/gpt-4o-mini", api_key=None):
    if not HAS_DSPY:
        raise RuntimeError("dspy is required for DSPy reasoner.")
    # Minimal signature + module
    class EmotionReasonSignature(dspy.Signature):
        emotion = dspy.InputField(desc="Detected emotion label (e.g., angry)")
        confidence = dspy.InputField(desc="Confidence/probability as float or dict")
        decision = dspy.OutputField(desc="What the system should do/response phrasing")

    class EmotionReasoner(dspy.Module):
        def __init__(self):
            super().__init__()
            self.predict = dspy.Predict(EmotionReasonSignature)

        def forward(self, emotion, confidence):
            # pass emotion & confidence to LLM-based reasoner
            # DSPy will build a prompt from the signature
            return self.predict(emotion=emotion, confidence=confidence)

    # Configure dspy LM backend (if dspy.LM requires API key, provide)
    try:
        lm = dspy.LM(lm_name, api_key=api_key) if api_key else dspy.LM(lm_name)
        dspy.configure(lm=lm)
    except Exception as e:
        # Some DSPy setups may auto-use env-based config; we only warn here
        print("[dspy] Warning: could not configure LM:", e)

    return EmotionReasoner()

# -----------------------------
# TTS wrapper
# -----------------------------
def speak_text(text):
    if not HAS_TTS:
        print("[TTS] pyttsx3 not available. Printing instead:")
        print(text)
        return
    engine = pyttsx3.init()
    engine.say(text)
    engine.runAndWait()

# -----------------------------
# Main pipeline
# -----------------------------
def run_pipeline(args):
    mock = args.mock

    # labels for emotion head
    labels = ["neutral", "happy", "sad", "angry", "fearful"]

    # Setup whisper encoder if not mock
    if not mock:
        if not (HAS_WHISPER and HAS_TORCH):
            raise RuntimeError("Whisper/torch not available. Run with --mock or install dependencies.")
        encoder = WhisperEncoderWrapper(model_name="base")
        # setup a simple emotion head; in practice load pretrained weights or train
        # infer input_dim from encoder output
        test_emb = encoder.extract_embedding(record_audio(duration=0.5))  # quick short sample to know dim
        input_dim = int(test_emb.shape[0])
        emotion_head = EmotionHead(input_dim=input_dim)
        # If you have trained weights, load them here: emotion_head.load_state_dict(torch.load("emotion_head.pth"))
        print(f"[setup] EmotionHead input_dim={input_dim}")
    else:
        print("[mode] Running in MOCK mode (no Whisper / Torch).")
        encoder = None
        emotion_head = None

    # DSPy reasoner setup (if available)
    if HAS_DSPY:
        try:
            reasoner = build_dspy_reasoner()
        except Exception as e:
            print("[dspy] Could not build reasoner:", e)
            reasoner = None
    else:
        reasoner = None

    # Loop: record -> embed -> classify -> dspy -> tts
    print("\n--- Ready. Speak after prompt ---\n(Press Ctrl+C to exit)\n")
    try:
        while True:
            input("Press Enter to record a short sample (or Ctrl+C to quit)...")
            wav = None
            if not mock:
                wav = record_audio(duration=args.rec_seconds, sample_rate=16000)
                emb = encoder.extract_embedding(wav)  # torch tensor
            else:
                # mock: generate deterministic pseudo-embedding from timestamp
                import numpy as np
                emb = np.random.RandomState(int(datetime.utcnow().timestamp()) % 1000).randn(768).astype('float32')

            # Emotion prediction
            label, scores = predict_emotion_from_embedding(emb, emotion_head=emotion_head, labels=labels)
            print(f"[emotion] label={label} scores={json.dumps(scores, indent=2)}")

            # DSPy reasoning / decision
            decision_text = None
            if reasoner is not None:
                try:
                    # The DSPy module returns an object with .decision (based on earlier examples)
                    raw = reasoner(emotion=label, confidence=scores)
                    # DSPy may return a mapping or object; handle both
                    if hasattr(raw, "decision"):
                        decision_text = raw.decision
                    elif isinstance(raw, dict):
                        decision_text = raw.get("decision") or json.dumps(raw)
                    else:
                        # fallback: stringify
                        decision_text = str(raw)
                except Exception as e:
                    print("[dspy] Reasoning failed:", e)
            else:
                # fallback heuristic decisions
                if label == "angry":
                    decision_text = "Acknowledge the frustration, offer help and escalate if needed."
                elif label == "sad":
                    decision_text = "Respond with empathy and offer helpful next steps."
                elif label == "happy":
                    decision_text = "Acknowledge positive sentiment and continue."
                else:
                    decision_text = "Provide neutral assistance."

            print("[decision] ", decision_text)

            # Speak it
            speak_text(decision_text)

            # Optional: cleanup file
            if wav and os.path.exists(wav):
                try:
                    os.remove(wav)
                except Exception:
                    pass

    except KeyboardInterrupt:
        print("\nExiting...")

# -----------------------------
# CLI
# -----------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mock", action="store_true", help="Run in mock mode without heavy models (Whisper/Torch).")
    p.add_argument("--rec-seconds", type=float, default=3.0, help="Seconds to record per sample.")
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    try:
        run_pipeline(args)
    except Exception as e:
        print("Fatal error:", e)
        print("If you cannot install dependencies, run with --mock for a lightweight demo.")
        sys.exit(1)
