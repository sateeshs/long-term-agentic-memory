#🧠 Example — cross-model optimization
import dspy


# Configure two models
small_lm = dspy.LM("openai/gpt-4o-mini")   # SLM
large_lm = dspy.LM("openai/gpt-4o")        # LLM

# Define a signature
class QuestionAnswering(dspy.Signature):
    question = dspy.InputField()
    answer = dspy.OutputField()

# Base module using the small model
qa_module = dspy.Predict(QuestionAnswering)
dspy.configure(lm=small_lm)

# Optimizer uses large model to refine the small one
optimizer = dspy.BootstrapFewShot(qa_module, lm=large_lm)

# Train / optimize across dataset examples
train_data = [
    {"question": "What is the capital of France?", "answer": "Paris"},
    {"question": "Who wrote Hamlet?", "answer": "William Shakespeare"},
]

optimized_module = optimizer.run(train_data)

# Use optimized small model in production
response = optimized_module(question="What is the capital of Japan?")
print(response.answer)
