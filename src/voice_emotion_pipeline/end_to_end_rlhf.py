"""
end_to_end_rlhf.py

End-to-end pipeline:
- record audio (or use file)
- Whisper: transcription + encoder embedding
- SpeechBrain: emotion label
- DSPy few-shot reasoner: generate K candidate replies
- ArmoRM: score each candidate (multi-objective -> scalar)
- Policy head: map embedding -> distribution over K candidates
- RLHF: REINFORCE update of policy head using reward
"""

import os
import time
import json
import argparse
from typing import List, Dict, Any
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import sounddevice as sd
import soundfile as sf
import pyttsx3

# Models
import whisper
from speechbrain.pretrained import EncoderClassifier

# DSPy
import dspy

# ArmoRM wrapper (from earlier file: armorm_wrapper.py)
from armorm_wrapper import ArmoRM

# -------------------------
# Config / hyperparams
# -------------------------
SAMPLE_RATE = 16000
RECORD_SECONDS = 3
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")   # base/small/medium/large
DSPY_LM = os.getenv("DSPY_LM", None)                 # e.g., "openai/gpt-4o-mini"
NUM_CANDIDATES = 4
POLICY_HIDDEN = 128
LR = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BASELINE_DECAY = 0.99   # running baseline

# -------------------------
# Utilities: record audio
# -------------------------
def record_audio(filename="input.wav", duration=RECORD_SECONDS, fs=SAMPLE_RATE):
    print(f"Recording {duration}s...")
    data = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype="float32")
    sd.wait()
    data = data.flatten()
    sf.write(filename, data, fs)
    return filename

# -------------------------
# Load models (once)
# -------------------------
print("Loading Whisper model...")
whisper_model = whisper.load_model(WHISPER_MODEL)
whisper_model.to(DEVICE)

print("Loading SpeechBrain emotion classifier...")
speechbrain = EncoderClassifier.from_hparams(
    source="speechbrain/emotion-recognition-wav2vec2-IEMOCAP",
    savedir="pretrained_models/sb_emotion"
)

print("Configuring ArmoRM reward model...")
armorm = ArmoRM()   # ensure you have model access and GPU if needed

# Configure DSPy LM (if provided)
if DSPY_LM:
    print("Configuring DSPy LM:", DSPY_LM)
    dspy.configure(lm=dspy.LM(DSPY_LM))

# -------------------------
# Helpers: whisper transcription + embedding
# -------------------------
def whisper_transcribe_and_embed(audio_path: str):
    # transcription using whisper
    result = whisper_model.transcribe(audio_path, verbose=False)
    transcription = result.get("text", "").strip()

    # compute encoder embedding (mean pooled)
    audio = whisper.load_audio(audio_path)
    mel = whisper.log_mel_spectrogram(audio).to(DEVICE)
    with torch.no_grad():
        enc_out = whisper_model.encoder(mel.unsqueeze(0))
        if isinstance(enc_out, tuple):
            enc_out = enc_out[0]
        emb = enc_out.mean(dim=1).squeeze(0).cpu()  # 1D tensor
    return transcription, emb

# -------------------------
# Helpers: speechbrain emotion
# -------------------------
def detect_speechbrain_emotion(audio_path: str):
    out_prob, score, index, text_lab = speechbrain.classify_file(audio_path)
    label = text_lab[0] if isinstance(text_lab, (list, tuple)) else str(text_lab)
    # convert probs to dict when possible
    try:
        probs = out_prob.flatten().cpu().numpy().tolist()
        # get class labels from model if available
        try:
            labels = list(speechbrain.hparams.label_encoder.map_id_to_label.values())
        except Exception:
            labels = None
        prob_map = {labels[i]: float(probs[i]) for i in range(len(probs))} if labels else None
    except Exception:
        prob_map = None
    return label, prob_map

# -------------------------
# DSPy few-shot reasoner (fusion)
# -------------------------
# A minimal Fusion signature (we will use templated generation)
class FusionSignature(dspy.Signature):
    transcription = dspy.InputField(desc="Whisper transcript")
    prosody = dspy.InputField(desc="simple prosody placeholder")
    whisper_summary = dspy.InputField(desc="compact whisper embedding summary")
    sb_emotion = dspy.InputField(desc="speechbrain emotion label")
    sb_probs = dspy.InputField(desc="speechbrain probs")
    reply = dspy.OutputField(desc="Candidate reply text")

class FusionReasoner(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(FusionSignature)

    def forward(self, transcription, prosody, whisper_summary, sb_emotion, sb_probs, style_hint="neutral"):
        # we pass style_hint as part of whisper_summary or transcription for diversity
        return self.predict(
            transcription=transcription + f"\nStyleHint: {style_hint}",
            prosody=prosody,
            whisper_summary=whisper_summary,
            sb_emotion=sb_emotion,
            sb_probs=sb_probs
        )

# -------------------------
# Candidate generation
# -------------------------
def summarize_embedding(emb_tensor, n_components=8):
    arr = emb_tensor.numpy().flatten()
    mean = float(arr.mean()); std = float(arr.std())
    comps = arr[:n_components].tolist() if arr.size >= n_components else arr.tolist()
    return {"mean": mean, "std": std, "first_components": comps}

def generate_candidates(reasoner: FusionReasoner, transcription, prosody, whisper_summary, sb_emotion, sb_probs, k=NUM_CANDIDATES):
    candidates = []
    # create small set of "style hints" for variety
    style_hints = ["calm", "empathetic", "concise", "solution-focused", "apologetic", "friendly"]
    for i in range(k):
        style = style_hints[i % len(style_hints)]
        try:
            out = reasoner(
                transcription=transcription,
                prosody=prosody,
                whisper_summary=whisper_summary,
                sb_emotion=sb_emotion,
                sb_probs=sb_probs,
                style_hint=style
            )
            # try to extract reply text
            reply = getattr(out, "reply", None) or str(out)
        except Exception as e:
            # fallback template responses
            reply = f"[fallback {style}] I hear you said: '{transcription}'. I detected emotion: {sb_emotion}."
        candidates.append(reply)
    return candidates

# -------------------------
# Policy head (small MLP)
# -------------------------
class PolicyHead(nn.Module):
    def __init__(self, input_dim, n_actions, hidden=POLICY_HIDDEN):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden)
        self.fc2 = nn.Linear(hidden, n_actions)
    def forward(self, x):
        x = F.relu(self.fc1(x))
        logits = self.fc2(x)
        return logits

# -------------------------
# RL utilities: REINFORCE single-step
# -------------------------
def reinforce_update(policy: PolicyHead, optimizer, embedding: torch.Tensor, chosen_idx: int, reward: float, baseline: float = 0.0):
    policy.train()
    logits = policy(embedding.unsqueeze(0).to(DEVICE))     # (1, K)
    probs = F.softmax(logits, dim=-1)
    dist = torch.distributions.Categorical(probs)
    logp = dist.log_prob(torch.tensor(chosen_idx, device=DEVICE))
    advantage = reward - baseline
    loss = -logp * (advantage)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return float(loss.detach().cpu()), float(advantage)

# -------------------------
# Main interactive loop (one iteration or many)
# -------------------------
def main_loop(args):
    # build reasoner & policy
    reasoner = FusionReasoner()
    # warmup: create a dummy run to ensure DSPy model compiles (if LM provided)
    try:
        _ = reasoner(transcription="hi", prosody={}, whisper_summary={}, sb_emotion="neutral", sb_probs={})
    except Exception:
        pass

    # policy: input dim equals whisper embedding size
    # get a sample embedding to infer size
    tmp_audio = record_audio(filename="tmp_sample.wav", duration=1)
    _, tmp_emb = whisper_transcribe_and_embed(tmp_audio)
    emb_dim = int(tmp_emb.shape[0])
    policy = PolicyHead(input_dim=emb_dim, n_actions=NUM_CANDIDATES).to(DEVICE)
    optimizer = torch.optim.Adam(policy.parameters(), lr=LR)
    baseline = 0.0

    tts = pyttsx3.init()

    for step in range(args.steps):
        print(f"\n=== Step {step+1}/{args.steps} ===")
        audio_file = record_audio(duration=args.record_seconds)
        transcription, emb = whisper_transcribe_and_embed(audio_file)
        sb_label, sb_probs = detect_speechbrain_emotion(audio_file)
        whisper_summary = summarize_embedding(emb, n_components=12)
        prosody = {"placeholder": True}

        # generate candidates
        candidates = generate_candidates(reasoner, transcription, prosody, whisper_summary, sb_label, sb_probs, k=NUM_CANDIDATES)
        print("Candidates:")
        for i,c in enumerate(candidates):
            print(f"[{i}]", c)

        # score each candidate using ArmoRM (aggregate into scalar)
        scores = []
        for c in candidates:
            prompt = f"User utterance (transcript): {transcription}. Detected emotion: {sb_label}."
            out = armorm.score(prompt, c)
            # aggregate multi-objective -> scalar preference
            scalar = out.get("preference_score", None)
            if scalar is None and "multi_obj_rewards" in out:
                scalar = float(np.mean(out["multi_obj_rewards"]))
            if scalar is None:
                # fallback to mean logits
                scalar = float(np.mean(out.get("logits", [[0.0]])[0]))
            scores.append(float(scalar))
        print("ArmoRM scores:", scores)

        # policy selects an action (sampled)
        policy.eval()
        with torch.no_grad():
            logits = policy(emb.unsqueeze(0).to(DEVICE))
            probs = F.softmax(logits, dim=-1).cpu().numpy().flatten()
        chosen_idx = int(np.random.choice(NUM_CANDIDATES, p=probs))
        chosen_reply = candidates[chosen_idx]
        chosen_reward = scores[chosen_idx]

        print(f"Chosen idx {chosen_idx} (prob {probs[chosen_idx]:.3f}) -> reward {chosen_reward:.3f}")
        print("Reply:", chosen_reply)
        tts.say(chosen_reply)
        tts.runAndWait()

        # RL update (REINFORCE)
        loss_val, advantage = reinforce_update(policy, optimizer, emb.to(DEVICE), chosen_idx, chosen_reward, baseline=baseline)
        print(f"Policy update: loss={loss_val:.4f}, advantage={advantage:.4f}")

        # update baseline (running average)
        baseline = BASELINE_DECAY * baseline + (1 - BASELINE_DECAY) * chosen_reward
        print(f"Baseline updated to: {baseline:.4f}")

        # log example to file for offline analysis / future fine-tuning
        example = {
            "transcription": transcription,
            "sb_emotion": sb_label,
            "candidates": candidates,
            "scores": scores,
            "chosen_idx": chosen_idx,
            "chosen_reply": chosen_reply,
            "reward": chosen_reward,
            "timestamp": time.time()
        }
        with open(args.log_path, "a") as f:
            f.write(json.dumps(example) + "\n")

    # final save policy
    torch.save(policy.state_dict(), args.policy_path)
    print("Policy saved to", args.policy_path)

# -------------------------
# CLI
# -------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=20, help="Number of RLHF interaction steps")
    parser.add_argument("--record-seconds", type=int, default=3, help="Record length per step")
    parser.add_argument("--policy-path", default="policy_head.pt", help="Where to save policy weights")
    parser.add_argument("--log-path", default="rlhf_log.jsonl", help="Where to append interaction logs")
    args = parser.parse_args()
    # pass args.record_seconds to record_audio via closure or rebind
    args.record_seconds = args.record_seconds
    main_loop(args)
