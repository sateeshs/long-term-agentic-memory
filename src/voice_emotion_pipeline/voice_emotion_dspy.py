import torch
import sounddevice as sd
import soundfile as sf
from speechbrain.pretrained import EncoderClassifier
import dspy
import numpy as np
import pyttsx3
from armorm_wrapper import ArmoRM

# --------- STEP 1: RECORD SHORT AUDIO --------------
def record_audio(filename="input.wav", duration=4, samplerate=16000):
    print("🎙️ Recording... Speak now!")
    audio = sd.rec(int(duration * samplerate), samplerate=samplerate, channels=1, dtype='float32')
    sd.wait()
    sf.write(filename, audio, samplerate)
    print("✅ Recording saved to:", filename)
    return filename

# --------- STEP 2: EMOTION DETECTION (SpeechBrain) --------------
def detect_emotion(file_path: str):
    classifier = EncoderClassifier.from_hparams(source="speechbrain/emotion-recognition-wav2vec2-IEMOCAP")
    out_prob, score, index, text_lab = classifier.classify_file(file_path)
    emotion = text_lab[0]
    print(f"🧩 Detected Emotion: {emotion}")
    return emotion

# --------- STEP 3: DSPy REASONING AGENT --------------
class EmotionResponder(dspy.Module):
    def __init__(self):
        super().__init__()
        self.reasoner = dspy.Signature("Respond empathetically based on detected emotion")

    def forward(self, emotion: str):
        if emotion == "angry":
            response = "I can sense your frustration. Let’s calmly sort this out together."
        elif emotion == "sad":
            response = "I'm really sorry you're feeling down. I’m here to help make things easier."
        elif emotion == "happy":
            response = "That’s wonderful! I’m glad you’re feeling good today!"
        elif emotion == "neutral":
            response = "Thanks for sharing. How can I assist you further?"
        else:
            response = f"I detected {emotion}. Could you tell me more about how you feel?"
        return dspy.Prediction(text=response)

# --------- STEP 4: REWARD EVALUATION (ArmoRM) --------------
def evaluate_with_armorm(prompt: str, response: str):
    rm = ArmoRM()
    scores = rm.score(prompt, response)
    print("🎯 Reward Model Output:", scores)
    return scores["preference_score"]

# --------- STEP 5: TTS SPEAK BACK --------------
def speak_text(text: str):
    engine = pyttsx3.init()
    engine.say(text)
    engine.runAndWait()

# --------- MAIN PIPELINE --------------
if __name__ == "__main__":
    # 1. Record voice
    audio_file = record_audio()

    # 2. Detect emotion
    emotion = detect_emotion(audio_file)

    # 3. Generate response
    responder = EmotionResponder()
    prediction = responder.forward(emotion)
    response_text = prediction.text
    print("🤖 DSPy Response:", response_text)

    # 4. Evaluate reward (optional RLHF feedback)
    user_prompt = f"The person sounds {emotion}."
    reward_score = evaluate_with_armorm(user_prompt, response_text)
    print(f"📈 Reward Score: {reward_score:.3f}")

    # 5. Speak back
    speak_text(response_text)
