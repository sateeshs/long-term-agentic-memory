import dspy

class SummarizeSignature(dspy.Signature):
    """Summarize a document briefly."""
    document = dspy.InputField(desc="Document text to summarize")
    summary = dspy.OutputField(desc="Short summary")

class SummarizeAgent(dspy.Module):
    def __init__(self):
        super().__init__()
        self.summarizer = dspy.Predict(SummarizeSignature)

    def forward(self, document):
        result = self.summarizer(document=document)
        print(f"[Summarizer] Summary: {result.summary}")
        return {"summary": result.summary, "text": result.summary}
