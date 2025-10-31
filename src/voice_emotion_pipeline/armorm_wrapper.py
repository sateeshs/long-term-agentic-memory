import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

class ArmoRM:
    """
    Wrapper for ArmoRM-Llama3-8B-v0.1 reward model (multi-objective).
    """
    def __init__(self, model_name="RLHFlow/ArmoRM-Llama3-8B-v0.1", device=None):
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            trust_remote_code=True,
            device_map="auto" if device is None else None,
            torch_dtype=torch.bfloat16
        )
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    def score(self, prompt: str, response: str, max_length=1024) -> dict:
        """
        Returns multi-objective and scalar reward.
        """
        text = f"Prompt: {prompt}\nResponse: {response}"
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True,
                                max_length=max_length, padding=True).to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)

        result = {}
        if hasattr(outputs, "rewards"):
            result["multi_obj_rewards"] = outputs.rewards.cpu().float().tolist()
        if hasattr(outputs, "gating_output"):
            result["gating_output"] = outputs.gating_output.cpu().float().tolist()
        if hasattr(outputs, "score"):
            result["preference_score"] = float(outputs.score.cpu().item())
        else:
            logits = outputs.logits.cpu().float().tolist()
            result["logits"] = logits
            result["preference_score"] = float(sum(logits[0]) / len(logits[0]))
        return result
