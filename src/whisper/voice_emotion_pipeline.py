"""
voice_emotion_pipeline.py

Live pipeline:
- record short audio from microphone
- extract Whisper encoder embedding (mean pooled)
- reduce dimensionality (PCA) or summarize stats
- Option A: local Torch EmotionHead classifier (if you have weights)
- Option B: DSPy LLM-based classifier (zero/few-shot)
- DSPy Reasoner takes emotion label -> decision/response
- TTS speaks the response

Usage:
  python voice_emotion_pipeline.py            # uses DSPy classifier by default
  python voice_emotion_pipeline.py --mode local --model-path head.pt
"""

import argparse
import time
import json
import numpy as np
import sounddevice as sd
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import whisper
import dspy
import pyttsx3
from sklearn.decomposition import PCA

# -------------------------
# Config
# -------------------------
SAMPLE_RATE = 16000
RECORD_SECONDS = 3
WHISPER_MODEL = "base"        # change to 'small'/'medium'/'large' depending on resources
PCA_COMPONENTS = 16           # reduce dimensionality for DSPy / classifier
EMOTION_LABELS = ["neutral", "happy", "sad", "angry", "fearful"]
# -------------------------

# -------------------------
# Utilities: record audio
# -------------------------
def record_clip(filename="tmp_clip.wav", duration=RECORD_SECONDS, fs=SAMPLE_RATE):
    print(f"Recording {duration}s from microphone...")
    audio = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='float32')
    sd.wait()
    audio = audio.flatten()
    sf.write(filename, audio, fs)
    print(f"Saved to {filename}")
    return filename

# -------------------------
# Whisper encoder helper
# -------------------------
print("Loading Whisper model (encoder)...")
whisper_model = whisper.load_model(WHISPER_MODEL)   # loads full model, we will call encoder
device = "cuda" if torch.cuda.is_available() else "cpu"
whisper_model.to(device)

def extract_encoder_embedding(audio_filepath):
    """
    Returns a 1D torch tensor: mean pooled encoder output.
    """
    # whisper.load_audio + preprocessing
    audio = whisper.load_audio(audio_filepath)                    # numpy array (float32)
    mel = whisper.log_mel_spectrogram(audio).to(device)           # torch tensor [n_mels, T]
    with torch.no_grad():
        enc_out = whisper_model.encoder(mel.unsqueeze(0))         # whisper encoder expects batched input
        # enc_out shape: (B, T, C) or similar - convert to vector
        if isinstance(enc_out, tuple):
            # some versions may return (x,) - get first
            enc_out = enc_out[0]
        enc = enc_out.mean(dim=1).squeeze(0)                      # mean pooling across time -> (C,)
    return enc.cpu()                                              # CPU tensor

# -------------------------
# Local Torch EmotionHead
# -------------------------
class EmotionHead(nn.Module):
    def __init__(self, input_dim=768, hidden=128, num_classes=len(EMOTION_LABELS)):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden)
        self.fc2 = nn.Linear(hidden, num_classes)
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# -------------------------
# DSPy Reasoner & DSPy classifier signature
# -------------------------
class EmotionReasoningSignature(dspy.Signature):
    emotion = dspy.InputField(desc="Detected emotion label or scores")
    decision = dspy.OutputField(desc="Decision or response text")

class EmotionReasoner(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(EmotionReasoningSignature)
    def forward(self, emotion):
        # emotion can be label or dict {'label':..., 'scores':...}
        return self.predict(emotion=emotion)

# Optional DSPy-based classifier: map numeric features -> label
class EmbeddingToEmotionSignature(dspy.Signature):
    features = dspy.InputField(desc="Numeric features extracted from whisper embedding (reduced)")
    emotion = dspy.OutputField(desc="Emotion label")

class DSPyEmbeddingClassifier(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(EmbeddingToEmotionSignature)
    def forward(self, features):
        return self.predict(features=features)

# -------------------------
# TTS
# -------------------------
tts_engine = pyttsx3.init()
def speak(text):
    print("[TTS] Speaking:", text)
    tts_engine.say(text)
    tts_engine.runAndWait()

# -------------------------
# Helpers: reduce features for LLM / classifier
# -------------------------
def reduce_embedding(embedding_tensor, pca_obj=None):
    """
    embedding_tensor: torch tensor (C,)
    returns numpy vector of length PCA_COMPONENTS (or fewer)
    """
    arr = embedding_tensor.numpy().reshape(1, -1)  # shape (1, C)
    if pca_obj is None:
        # fallback: mean/std + first N dims
        vec = arr.flatten()
        mean = float(vec.mean())
        std = float(vec.std())
        topk = vec[:(PCA_COMPONENTS-2)].tolist() if vec.size >= (PCA_COMPONENTS-2) else vec.tolist()
        features = [mean, std] + topk
        # pad if needed
        if len(features) < PCA_COMPONENTS:
            features += [0.0]*(PCA_COMPONENTS - len(features))
        return np.array(features, dtype=float)
    else:
        return pca_obj.transform(arr)[0]

# -------------------------
# Main pipeline
# -------------------------
def run_pipeline(mode="dspy", emotion_head_path=None, use_pca=False, pca_model_path=None):
    # 1. Record audio
    clip = record_clip()

    # 2. Extract whisper embedding
    embedding = extract_encoder_embedding(clip)  # torch tensor
    print("Embedding dim:", embedding.shape)

    # 3. Load or fit PCA if requested
    pca = None
    if use_pca:
        if pca_model_path:
            import joblib
            pca = joblib.load(pca_model_path)
            print("Loaded PCA model from", pca_model_path)
        else:
            # quick-fit PCA on this single embedding is useless; warn user
            print("Warning: PCA requested but no model path provided — using simple summarization instead.")
            pca = None

    # 4. Produce compact features for DSPy / local classifier
    features = reduce_embedding(embedding, pca_obj=pca)
    print("Reduced features len:", len(features))

    # 5. Choose classifier
    if mode == "local":
        # local torch classifier
        print("Using local EmotionHead classifier")
        head = EmotionHead(input_dim=embedding.shape[0])
        if emotion_head_path:
            head.load_state_dict(torch.load(emotion_head_path, map_location="cpu"))
            print("Loaded EmotionHead weights:", emotion_head_path)
        head.eval()
        with torch.no_grad():
            logits = head(embedding)
            probs = F.softmax(logits, dim=-1).numpy()
            idx = int(np.argmax(probs))
            emotion_label = EMOTION_LABELS[idx]
            scores = {l: float(probs[i]) for i,l in enumerate(EMOTION_LABELS)}
    else:
        # DSPy LLM-based classifier that reasons over features
        print("Using DSPy LLM-based classifier for embeddings -> emotion")
        # Configure DSPy LM (ensure API key set in env or pass dspy.LM(api_key=...))
        lm = dspy.LM("openai/gpt-4o-mini")    # replace with your preferred model and ensure key
        dspy.configure(lm=lm)

        # Prepare a short textual summary of numeric features for LLM
        feat_list = [float(x) for x in features.tolist()]
        # Keep text compact: summary stats + first few components
        summary_text = {
            "mean": float(np.mean(feat_list)),
            "std": float(np.std(feat_list)),
            "first_components": feat_list[:6]
        }
        # Use DSPyEmbeddingClassifier to map features -> emotion label
        dsp_classifier = DSPyEmbeddingClassifier()
        # For better mapping, you can give few-shot examples via optimizer or prompt templates.
        dsp_response = dsp_classifier(features=summary_text)  # PASS structured dict (signature describes it)
        # dsp_response.emotion should be e.g., "angry"
        try:
            emotion_label = dsp_response.emotion
            scores = None
        except Exception as e:
            print("DSPy response parsing issue:", e)
            emotion_label = "neutral"
            scores = None

    print("Detected emotion:", emotion_label, "scores:", scores)

    # 6. DSPy Reasoner (decide response)
    dspy_reas = EmotionReasoner()
    # pass label or dict
    input_for_reasoner = {"label": emotion_label, "scores": scores} if scores else emotion_label
    reason_response = dspy_reas(emotion=input_for_reasoner)
    try:
        decision = reason_response.decision
    except Exception:
        decision = str(reason_response)

    print("DSPy decision/response:", decision)

    # 7. TTS speak
    speak(decision)

    # 8. Return structured result
    return {
        "emotion": emotion_label,
        "scores": scores,
        "decision": decision
    }

# -------------------------
# CLI
# -------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["dspy", "local"], default="dspy",
                        help="Use DSPy LLM mapping ('dspy') or local Torch head ('local')")
    parser.add_argument("--model-path", default=None, help="Path to EmotionHead weights (.pt) for local mode")
    parser.add_argument("--use-pca", action="store_true", help="Use PCA (load model separately)")
    parser.add_argument("--pca-path", default=None, help="Path to PCA model (.joblib) if use_pca")
    args = parser.parse_args()

    # Ensure DSPy LM is configured with API key before run for DSPy mode.
    if args.mode == "dspy":
        # you can set OPENAI_API_KEY env var, or pass key to dspy.LM above
        print("Running in DSPy LLM classification mode. Make sure DSPy/LM is properly configured (API key).")

    result = run_pipeline(mode=args.mode, emotion_head_path=args.model_path,
                          use_pca=args.use_pca, pca_model_path=args.pca_path)
    print("\nFinal result JSON:")
    print(json.dumps(result, indent=2))
