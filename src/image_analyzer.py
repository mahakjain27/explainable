from typing import Dict, Any
from dataclasses import dataclass
import numpy as np
from PIL import Image

@dataclass
class ImageOutput:
    label: str
    score: float
    heatmap: Any


class ImageAnalyzer:
    def __init__(self):
        self._model = None
        self._processor = None

    def _ensure_model(self):
        if self._model is None:
            from transformers import CLIPProcessor, CLIPModel
            model_name = "openai/clip-vit-base-patch32"
            self._processor = CLIPProcessor.from_pretrained(model_name)
            self._model = CLIPModel.from_pretrained(model_name)

    def analyze(self, image: Image.Image) -> Dict[str, Any]:
        if image is None:
            return {"label": "safe", "score": 0.0}
        self._ensure_model()
        # Prompt-based zero-shot for harmful concepts
        texts = [
            "a hateful meme",
            "extremist propaganda",
            "violent content",
            "hate symbol",
            "safe content"
        ]
        inputs = self._processor(text=texts, images=image, return_tensors="pt", padding=True)
        with np.errstate(all='ignore'):
            import torch
            self._model.eval()
            with torch.no_grad():
                outputs = self._model(**{k: v for k, v in inputs.items()})
                logits_per_image = outputs.logits_per_image  # (1, num_texts)
                probs = logits_per_image.softmax(dim=-1).cpu().numpy()[0]
        harmful_prob = float(probs[:-1].sum())  # any harmful prompt
        label = "harmful" if harmful_prob >= 0.6 else ("ambiguous" if harmful_prob >= 0.35 else "safe")
        # Placeholder heatmap: uniform scaled by harmful_prob
        width, height = image.size
        heatmap = (np.ones((height, width), dtype=np.float32) * harmful_prob)
        return {"label": label, "score": harmful_prob, "heatmap": heatmap}
