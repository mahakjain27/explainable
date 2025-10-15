from typing import Optional, Dict, Any
import gradio as gr

from src.text_analyzer import TextAnalyzer
from src.image_analyzer import ImageAnalyzer
from src.url_analyzer import URLAnalyzer
from src.fusion import FusionEngine
from src.domains import DomainConfig

text_analyzer = TextAnalyzer()
image_analyzer = ImageAnalyzer()
url_analyzer = URLAnalyzer()
fusion = FusionEngine()
domain_config = DomainConfig()

CATEGORIES = ["safe", "harmful", "ambiguous"]


def analyze(text: str = "", image: Optional[Any] = None, url: str = "", domain: str = "general") -> Dict[str, Any]:
    results = {}
    if text:
        results["text"] = text_analyzer.analyze(text)
    if image is not None:
        results["image"] = image_analyzer.analyze(image)
    if url:
        results["url"] = url_analyzer.analyze(url)

    fused = fusion.fuse(results, domain=domain)
    explanation = fusion.explain(results, domain=domain)

    return {
        "prediction": fused["label"],
        "score": fused["score"],
        "per_modality": results,
        "explanation": explanation,
    }


def build_ui():
    with gr.Blocks(title="XAI Multimodal Threat Detection") as demo:
        gr.Markdown("""
        # Multimodal Online Threat Detection (XAI)
        Provide text, optional image and URL. Select domain.
        """)
        with gr.Row():
            text_in = gr.Textbox(label="Text", lines=4, placeholder="Enter post text...")
        with gr.Row():
            image_in = gr.Image(label="Image", type="pil")
            url_in = gr.Textbox(label="URL", placeholder="https://example.com/article")
        domain_in = gr.Dropdown(choices=domain_config.available_domains(), value="general", label="Domain")
        btn = gr.Button("Analyze")

        with gr.Accordion("Prediction", open=True):
            pred = gr.Label(label="Class")
            score = gr.Slider(0, 1, step=0.001, label="Confidence")
        with gr.Accordion("Explanations", open=False):
            text_exp = gr.HTML(label="Text Explanation")
            image_exp = gr.Image(label="Image Heatmap")
            url_exp = gr.JSON(label="URL Explanation")
        per_modality = gr.JSON(label="Raw modality outputs")

        def _run(text, image, url, domain):
            out = analyze(text=text or "", image=image, url=url or "", domain=domain)
            return (
                {out["prediction"]: out["score"]},
                float(out["score"]),
                out["explanation"].get("text_html", ""),
                out["explanation"].get("image_heatmap", None),
                out["explanation"].get("url_json", {}),
                out["per_modality"],
            )

        btn.click(_run, inputs=[text_in, image_in, url_in, domain_in], outputs=[pred, score, text_exp, image_exp, url_exp, per_modality])

    return demo


if __name__ == "__main__":
    ui = build_ui()
    ui.launch(server_name="0.0.0.0", server_port=7860)
