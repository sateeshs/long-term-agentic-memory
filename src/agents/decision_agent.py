# agents/decision_agent.py
import dspy

class DecisionSignature(dspy.Signature):
    """
    Decide next step based on sentiment analysis.
    Input: sentiment/tone analysis
    Output: action name (either 'escalate' or 'report')
    """
    analysis = dspy.InputField(desc="Sentiment or tone analysis result")
    decision = dspy.OutputField(desc="Next action: escalate or report")

class DecisionAgent(dspy.Module):
    def __init__(self):
        super().__init__()
        self.decider = dspy.Predict(DecisionSignature)

    def forward(self, analysis: str):
        """
        Run decision model — you can replace this logic with LLM reasoning
        or keep it simple (rule-based fallback).
        """
        # Option 1: Use LLM prediction
        result = self.decider(analysis=analysis)

        # Option 2: Simple fallback logic (rule-based)
        if not result.decision:
            result.decision = "escalate" if "negative" in analysis.lower() else "report"
        print(f"[Decision] Action: {result.decision}")
        return {"decision": result.decision}
