
Microphone input → Whisper encoder → Emotion head (small torch classifier) → DSPy reasoner → TTS reply.

##### voice_emotion_dspy.py

##### Requirements (install before running):

pip install git+https://github.com/openai/whisper.git   # or pip install openai-whisper
pip install torch torchaudio
pip install dspy
pip install sounddevice scipy pyttsx3

#### voice_emotion_pipeline.py
pip install -U openai dspy whisper torch sounddevice soundfile numpy scipy scikit-learn pyttsx3

##### use local classifier
python voice_emotion_pipeline.py --mode local --model-path head.pt

You can train this on datasets like RAVDESS, IEMOCAP, or your custom recordings,
and get outputs like "happy", "angry", "sad", "neutral", "fearful".