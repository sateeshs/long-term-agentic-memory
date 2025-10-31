optimizer = dspy.BootstrapFewShot(reasoner)
train_examples = [
    {"emotion": "angry", "decision": "respond calmly"},
    {"emotion": "sad", "decision": "offer encouragement"},
]
optimized_reasoner = optimizer.run(train_examples)
