# Whisper Encoder → Emotion Head → DSPy → Decision / Response

import torch, dspy, whisper
from torch import nn
import torch.nn.functional as F

# Whisper encoder
model = whisper.load_model("base")

def get_embedding(audio_path):
    audio = whisper.load_audio(audio_path)
    mel = whisper.log_mel_spectrogram(audio).to(model.device)
    with torch.no_grad():
        enc = model.encoder(mel)
    return enc.mean(dim=0).cpu()

# Emotion classifier
class EmotionHead(nn.Module):
    def __init__(self, input_dim=768, num_classes=5):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, num_classes)
    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x)))

# Pretend it’s trained
emotion_head = EmotionHead()
emotion_labels = ["neutral", "happy", "sad", "angry", "fearful"]

# DSPy Reasoner
class EmotionReasoningSignature(dspy.Signature):
    emotion = dspy.InputField()
    decision = dspy.OutputField()

class EmotionReasoner(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(EmotionReasoningSignature)
    def forward(self, emotion):
        return self.predict(emotion=emotion)

lm = dspy.LM("openai/gpt-4o-mini")
dspy.configure(lm=lm)
reasoner = EmotionReasoner()

# Example pipeline
embedding = get_embedding("user_voice.wav")
emotion_idx = torch.argmax(emotion_head(embedding)).item()
emotion_label = emotion_labels[emotion_idx]

decision = reasoner(emotion=emotion_label)
print("🎧 Detected Emotion:", emotion_label)
print("🤖 DSPy Decision:", decision.decision)
