from typing import Dict, Any
import re
import tldextract

HATE_DOMAINS = {
    "stormfront.org", "8kun.top", "8chan.moe", "kiwifarms.net", "dailystormer.su", "dailystormer.in", "gab.com"
}
SUSPICIOUS_TLDS = {"su", "ru", "to", "ga", "cf", "ml"}

KEYWORDS = [
    r"(?:white\s*genocide|14\s*words|1488)",
    r"(?:great\s*replacement)",
    r"(?:kill\s*all)",
    r"(?:fake\s*news|plandemic)",
]


def keyword_score(url: str) -> float:
    lowered = url.lower()
    score = 0.0
    for pattern in KEYWORDS:
        if re.search(pattern, lowered):
            score += 0.25
    return min(score, 1.0)


class URLAnalyzer:
    def __init__(self):
        pass

    def analyze(self, url: str) -> Dict[str, Any]:
        if not url:
            return {"label": "safe", "score": 0.0, "domain": None, "signals": {}}
        ext = tldextract.extract(url)
        domain = ".".join([p for p in [ext.domain, ext.suffix] if p])
        signals = {}
        score = 0.0
        if domain in HATE_DOMAINS:
            signals["known_hate_domain"] = True
            score += 0.7
        if ext.suffix.split(".")[-1] in SUSPICIOUS_TLDS:
            signals["suspicious_tld"] = True
            score += 0.15
        ks = keyword_score(url)
        if ks > 0:
            signals["keyword_match"] = ks
            score += ks
        score = max(0.0, min(score, 1.0))
        label = "harmful" if score >= 0.6 else ("ambiguous" if score >= 0.35 else "safe")
        return {"label": label, "score": score, "domain": domain, "signals": signals}
