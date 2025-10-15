from typing import Dict, Any

class FusionEngine:
    def __init__(self):
        # modality weights may be domain-specific later
        self.base_weights = {"text": 0.4, "image": 0.35, "url": 0.25}
        self.domain_thresholds = {
            "general": {"harmful": 0.6, "ambiguous": 0.35},
            "gaming": {"harmful": 0.65, "ambiguous": 0.4},
            "political": {"harmful": 0.55, "ambiguous": 0.3},
            "social": {"harmful": 0.6, "ambiguous": 0.35},
        }

    def fuse(self, results: Dict[str, Any], domain: str = "general") -> Dict[str, Any]:
        weights = self.base_weights
        score = 0.0
        total_w = 0.0
        for mod, out in results.items():
            w = weights.get(mod, 0.0)
            score += float(out.get("score", 0.0)) * w
            total_w += w
        score = score / total_w if total_w > 0 else 0.0
        th = self.domain_thresholds.get(domain, self.domain_thresholds["general"])
        label = "harmful" if score >= th["harmful"] else ("ambiguous" if score >= th["ambiguous"] else "safe")
        return {"label": label, "score": score}

    def explain(self, results: Dict[str, Any], domain: str = "general") -> Dict[str, Any]:
        text_html = results.get("text", {}).get("explanation_html", "")
        image_heatmap = results.get("image", {}).get("heatmap", None)
        url_json = results.get("url", {})
        return {"text_html": text_html, "image_heatmap": image_heatmap, "url_json": url_json}
