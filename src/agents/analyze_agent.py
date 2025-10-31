import dspy
from utils.logger import log_event

class AnalyzeSignature(dspy.Signature):
    """Analyze a text for tone or sentiment."""
    text = dspy.InputField(desc="Text to analyze for sentiment or tone")
    analysis = dspy.OutputField(desc="Sentiment analysis result")

class AnalyzeAgent(dspy.Module):
    def __init__(self):
        super().__init__()
        self.analyzer = dspy.Predict(AnalyzeSignature)

    def forward(self, text):
        result = self.analyzer(text=text)
        print(f"[Analyzer] Analysis: {result.analysis}")
        return {"analysis": result.analysis}
