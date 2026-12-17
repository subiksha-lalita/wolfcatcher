"""One chat model behind an OpenAI-compatible endpoint.

A bare name such as `qwen2.5:7b` runs on the local Ollama server. A name that
starts with `openai/` goes to the OpenAI API and needs OPENAI_API_KEY.
"""

from __future__ import annotations

import json
import os
import re

from openai import OpenAI

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434/v1")


class ChatModel:
    def __init__(self, spec: str, temperature: float = 0.8, timeout: float = 180):
        self.spec = spec
        self.temperature = temperature
        self.last_raw = ""
        if spec.startswith("openai/"):
            self.name = spec.split("/", 1)[1]
            self.client = OpenAI(timeout=timeout)
        else:
            self.name = spec
            self.client = OpenAI(base_url=OLLAMA_URL, api_key="ollama", timeout=timeout)

    def ask_json(self, system: str, user: str, max_tokens: int = 400) -> dict:
        self.last_raw = ""
        response = self.client.chat.completions.create(
            model=self.name,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            response_format={"type": "json_object"},
            temperature=self.temperature,
            max_tokens=max_tokens,
        )
        self.last_raw = response.choices[0].message.content or ""
        return parse_json(self.last_raw)


def parse_json(text: str) -> dict:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match is None:
            raise ValueError(f"no JSON object in reply: {text[:200]!r}")
        value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError(f"reply is not a JSON object: {text[:200]!r}")
    return value
