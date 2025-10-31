# voice_whisper_fusion.py
"""
Voice -> Whisper encoder fusion -> SpeechBrain emotion -> DSPy reasoner -> ArmoRM reward -> TTS

Run:
    python voice_whisper_fusion.py
"""

import os
import json
import time
import argparse
import numpy as np
import sounddevice as sd
import soundfile as sf
import pyttsx3
import torch
import torch.nn.functional as F
import whisper
from speechbrain.pretrained import EncoderClassifier

# dspy (make sure configured via env or below)
import dspy

# Try import ArmoRM wrapper (from previous cell/file)
try:
    from armorm_wrapper import ArmoRM
    ARMORM_AVAILABLE = True
except Exception as e:
    print("ArmoRM wrapper import failed — reward eval will be skipped if ArmoRM not available.", e)
    ARMORM_AVAILABLE = False

# -----------------------
# Configuration
# -----------------------
SAMPLE_RATE = 16000
RECORD_SECONDS = 4
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")   # base/small/medium/large
DSPY_LM_NAME = os.getenv("DSPY_LM", None)            # e.g., "openai/gpt-4o-mini"
# If using OpenAI, set OPENAI_API_KEY env var or pass key to dspy.LM()

# -----------------------
# Utilities: record audio
# -----------------------
def record_clip(filename="input.wav", duration=RECORD_SECONDS, fs=SAMPLE_RATE):
    print(f"Recording {duration}s from microphone...")
    audio = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='float32')
    sd.wait()
    audio = audio.flatten()
    sf.write(filename, audio, fs)
    print(f"Saved to {filename}")
    return filename

# -----------------------
# Whisper: load model & helpers
# -----------------------
print("Loading Whisper model (this may take time)...")
whisper_model = whisper.load_model(WHISPER_MODEL)
device = "cuda" if torch.cuda.is_available() else "cpu"
# whisper.load_model moves model to cpu by default; if GPU available, move it
try:
    whisper_model.to(device)
except Exception:
    pass

def whisper_transcribe_and_embedding(audio_path):
    """
    Returns:
      - transcription (str)
      - encoder_embedding (torch.Tensor, 1D)
      - prosody_stats (dict): rms_mean, rms_std, zcr_mean
    """
    # 1) Transcribe with Whisper (text)
    # Using whisper.transcribe for convenience (returns text and segments)
    result = whisper_model.transcribe(audio_path, verbose=False)
    transcription = result.get("text", "").strip()

    # 2) Load audio and compute mel/encoder embedding
    audio = whisper.load_audio(audio_path)                 # numpy 1D float32
    mel = whisper.log_mel_spectrogram(audio).to(device)    # torch tensor
    with torch.no_grad():
        enc_out = whisper_model.encoder(mel.unsqueeze(0))
        if isinstance(enc_out, tuple):
            enc_out = enc_out[0]
        # enc_out shape: (B, T, C)
        emb = enc_out.mean(dim=1).squeeze(0).cpu()         # (C,)
    # 3) Simple prosody stats from waveform (RMS, zero-crossing)
    # compute RMS per frame-like windows
    waveform = audio
    frame_len = 1024
    hop = 512
    rms = []
    zcr = []
    for i in range(0, len(waveform) - frame_len + 1, hop):
        frame = waveform[i:i+frame_len]
        rms.append(np.sqrt(np.mean(frame**2)))
        zcr.append(((frame[:-1] * frame[1:] ) < 0).sum() / float(len(frame)-1))
    prosody = {
        "rms_mean": float(np.mean(rms)) if rms else 0.0,
        "rms_std": float(np.std(rms)) if rms else 0.0,
        "zcr_mean": float(np.mean(zcr)) if zcr else 0.0
    }
    return transcription, emb, prosody

# -----------------------
# SpeechBrain emotion classifier (optional)
# -----------------------
print("Loading SpeechBrain emotion classifier (this may take time)...")
speechbrain_classifier = EncoderClassifier.from_hparams(
    source="speechbrain/emotion-recognition-wav2vec2-IEMOCAP",
    savedir="pretrained_models/sb_emotion"
)

def speechbrain_emotion_label(audio_path):
    """
    Returns emotion_label (str) and probabilities dict
    """
    out_prob, score, index, text_lab = speechbrain_classifier.classify_file(audio_path)
    # out_prob is probably a list or tensor; text_lab contains label strings
    label = text_lab[0] if isinstance(text_lab, (list, tuple)) else str(text_lab)
    # convert probabilities to a dict if possible
    try:
        probs = out_prob.flatten().cpu().numpy().tolist()
    except Exception:
        try:
            probs = [float(x) for x in out_prob]
        except Exception:
            probs = None
    prob_map = None
    if probs is not None:
        # get classes from classifier.hparams.label_encoder if available
        try:
            labels = speechbrain_classifier.hparams.label_encoder.decode_torch(
                torch.arange(len(probs))
            )
            labels = [str(x) for x in labels]
        except Exception:
            labels = None
        if labels and len(labels) == len(probs):
            prob_map = {labels[i]: float(probs[i]) for i in range(len(probs))}
    return label, prob_map

# -----------------------
# DSPy Signature & Reasoner
# -----------------------
class FusionSignature(dspy.Signature):
    """
    Input fields: transcription, prosody (dict), whisper_embedding (we'll send reduced version), sb_emotion, sb_probs
    Output: decision/response
    """
    transcription = dspy.InputField(desc="Whisper transcription")
    prosody = dspy.InputField(desc="Prosodic summary (rms_mean, rms_std, zcr_mean)")
    whisper_summary = dspy.InputField(desc="Compact whisper embedding summary (mean/std/first components)")
    sb_emotion = dspy.InputField(desc="SpeechBrain emotion label")
    sb_probs = dspy.InputField(desc="SpeechBrain emotion probabilities (dict)")
    decision = dspy.OutputField(desc="Decision or response text")

class FusionReasoner(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(FusionSignature)

    def forward(self, transcription, prosody, whisper_summary, sb_emotion, sb_probs):
        return self.predict(
            transcription=transcription,
            prosody=prosody,
            whisper_summary=whisper_summary,
            sb_emotion=sb_emotion,
            sb_probs=sb_probs
        )

# -----------------------
# ArmoRM wrapper (reward); will be used if available
# -----------------------
if ARMORM_AVAILABLE:
    rm = ArmoRM()
else:
    rm = None

# -----------------------
# TTS
# -----------------------
tts_engine = pyttsx3.init()
def speak_text(text):
    print("[TTS]", text)
    tts_engine.say(text)
    tts_engine.runAndWait()

# -----------------------
# Helpers: compact embedding for LLM (avoid sending full vector)
# -----------------------
def summarize_embedding(emb_tensor, n_components=8):
    """
    Returns a small Python list summarizing the embedding:
      - mean, std, first n_components values
    """
    arr = emb_tensor.numpy().flatten()
    mean = float(arr.mean())
    std = float(arr.std())
    components = arr[:n_components].tolist() if arr.size >= n_components else arr.tolist()
    return {"mean": mean, "std": std, "first_components": components}

# -----------------------
# Main pipeline
# -----------------------
def run_once(use_dspy_lm=True, do_reward=True):
    # 1. record
    wav = record_clip()

    # 2. whisper transcription + embedding + prosody
    transcription, embedding, prosody = whisper_transcribe_and_embedding(wav)
    print("Transcription:", transcription)
    print("Prosody:", prosody)

    # 3. speechbrain emotion
    sb_label, sb_probs = speechbrain_emotion_label(wav)
    print("SpeechBrain Emotion:", sb_label)
    if sb_probs:
        print("SpeechBrain probs:", sb_probs)

    # 4. prepare compact embedding summary
    whisper_summary = summarize_embedding(embedding, n_components=12)

    # 5. configure DSPy LM if requested and not configured
    if use_dspy_lm and DSPY_LM_NAME:
        dspy.configure(lm=dspy.LM(DSPY_LM_NAME))
        print("Configured DSPy LM:", DSPY_LM_NAME)
    elif use_dspy_lm:
        print("Warning: DSPY_LM env var not set. DSPy LLM calls may fail. Set DSPY_LM to an OpenAI-compatible model name or configure programmatically.")

    # 6. DSPy reasoner
    reasoner = FusionReasoner()
    print("Calling DSPy reasoner with fused payload...")
    # Pass structured payload
    try:
        dsp_resp = reasoner(
            transcription=transcription,
            prosody=prosody,
            whisper_summary=whisper_summary,
            sb_emotion=sb_label,
            sb_probs=sb_probs
        )
        # dsp_resp may be a structured object; try to extract the decision text
        decision_text = getattr(dsp_resp, "decision", None) or str(dsp_resp)
    except Exception as e:
        print("DSPy call failed — using fallback deterministic responder. Error:", e)
        # fallback deterministic response
        if sb_label == "angry":
            decision_text = "I hear your frustration. Let's calmly resolve this—please tell me what happened."
        elif sb_label == "sad":
            decision_text = "I'm sorry you're feeling down. How can I help right now?"
        else:
            decision_text = "Thanks for sharing — how can I assist further?"

    print("DSPy decision:", decision_text)

    # 7. Reward evaluation with ArmoRM (if available)
    scalar_reward = None
    if do_reward and rm is not None:
        prompt_text = f"Utterance transcription: {transcription}. Detected emotion: {sb_label}."
        try:
            out = rm.score(prompt_text, decision_text)
            print("ArmoRM output:", out)
            scalar_reward = out.get("preference_score", None)
            if scalar_reward is None and "multi_obj_rewards" in out:
                vec = out["multi_obj_rewards"]
                scalar_reward = float(np.mean(vec))
            print("Scalar reward:", scalar_reward)
        except Exception as e:
            print("ArmoRM evaluation failed:", e)

    # 8. speak
    speak_text(decision_text)

    # 9. return structured dict
    return {
        "transcription": transcription,
        "prosody": prosody,
        "whisper_summary": whisper_summary,
        "sb_emotion": sb_label,
        "sb_probs": sb_probs,
        "decision": decision_text,
        "reward": scalar_reward
    }

# -----------------------
# Optional quick RLHF placeholder
# -----------------------
def rlhf_update_placeholder(policy_head, embedding, action_taken, reward_value):
    """
    Placeholder hook: integrate your RLHF/PPO trainer here.
    policy_head: your torch module to update (e.g., small MLP)
    embedding: torch embedding (from Whisper)
    action_taken: label or token indices
    reward_value: scalar reward
    """
    # Example: REINFORCE-style single-step update (toy)
    if policy_head is None or reward_value is None:
        return None
    policy_head.train()
    logits = policy_head(embedding.unsqueeze(0))   # (1, num_actions)
    probs = F.softmax(logits, dim=-1)
    dist = torch.distributions.Categorical(probs)
    logp = dist.log_prob(torch.tensor(action_taken))
    loss = -logp * reward_value
    loss.backward()
    # optimizer.step() should be called outside after creating optimizer
    return float(loss.detach().cpu())

# -----------------------
# CLI
# -----------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-reward", action="store_true", help="Skip ArmoRM scoring even if available")
    parser.add_argument("--dspy-lm", default=None, help="Model name to configure DSPy LM (overrides env)")
    args = parser.parse_args()

    if args.dspy_lm:
        DSPY_LM_NAME = args.dspy_lm

    print("Starting fused pipeline (Whisper encoder fusion)...")
    res = run_once(use_dspy_lm=bool(DSPY_LM_NAME), do_reward=not args.no_reward)
    print("\n=== Run result ===")
    print(json.dumps(res, indent=2))
