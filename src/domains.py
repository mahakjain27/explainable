from typing import List, Dict

class DomainConfig:
    def __init__(self):
        self._domains = ["general", "gaming", "political", "social"]

    def available_domains(self) -> List[str]:
        return list(self._domains)
