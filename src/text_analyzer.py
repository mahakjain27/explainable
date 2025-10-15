from typing import Dict, Any
from dataclasses import dataclass
import numpy as np

@dataclass
class TextOutput:
    label: str
    score: float
    explanation_html: str


class TextAnalyzer:
    def __init__(self):
        # Lazy-load heavy models later
        self._model = None
        self._tokenizer = None

    def _ensure_model(self):
        if self._model is None:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            model_name = "unitary/toxic-bert"
            self._tokenizer = AutoTokenizer.from_pretrained(model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(model_name)

    def analyze(self, text: str) -> Dict[str, Any]:
        if not text.strip():
            return {"label": "safe", "score": 0.0, "tokens": [], "token_scores": []}
        self._ensure_model()
        from transformers import TextClassificationPipeline
        pipe = TextClassificationPipeline(model=self._model, tokenizer=self._tokenizer, return_all_scores=True)
        scores = pipe(text)[0]
        # Heuristic mapping to safe/harmful/ambiguous
        harmful_score = 0.0
        for s in scores:
            if s["label"].lower() in {"toxic", "obscene", "insult", "threat", "identity_hate", "severe_toxic"}:
                harmful_score = max(harmful_score, float(s["score"]))
        label = "harmful" if harmful_score >= 0.6 else ("ambiguous" if harmful_score >= 0.35 else "safe")
        # Placeholder lightweight explanation (to be replaced by LIME/SHAP)
        tokens = text.split()
        if tokens:
            token_scores = np.linspace(harmful_score, 0.0, num=len(tokens)).tolist()
        else:
            token_scores = []
        spans = []
        for tok, sc in zip(tokens, token_scores):
            color = f"rgba(255,0,0,{sc:.2f})"
            spans.append(f"<span style='background:{color}; padding:2px; margin:1px;'>{tok}</span>")
        html = " ".join(spans)
        return {"label": label, "score": harmful_score, "tokens": tokens, "token_scores": token_scores, "explanation_html": html}
