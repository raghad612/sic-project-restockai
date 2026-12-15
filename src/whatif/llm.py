"""Free, open-weight LLM backends for the What-If simulator. No paid API, no API key.

Backends (chosen with the environment variable RESTOCK_WHATIF_LLM):
- "none" (default): no LLM; the rule parser and template explanation are used.
- "ollama": a local Ollama server (https://ollama.com). Model from RESTOCK_WHATIF_MODEL,
  default "qwen2.5:3b-instruct"; server from OLLAMA_HOST, default http://localhost:11434.
- "transformers": Hugging Face transformers, for Colab (GPU recommended). Model from
  RESTOCK_WHATIF_MODEL, default "Qwen/Qwen2.5-3B-Instruct" (about 6 GB on a T4).
  RESTOCK_WHATIF_4BIT=1 loads the model in 4-bit (needs bitsandbytes), e.g. for
  "Qwen/Qwen2.5-7B-Instruct" on a T4.

Any backend error is caught by the caller and the rule parser / template is used instead,
so a missing or broken LLM never stops the simulator.
"""
import json
import os
import urllib.error
import urllib.request

BACKEND_ENV = "RESTOCK_WHATIF_LLM"
MODEL_ENV = "RESTOCK_WHATIF_MODEL"
FOUR_BIT_ENV = "RESTOCK_WHATIF_4BIT"
DEFAULT_OLLAMA_MODEL = "qwen2.5:3b-instruct"
DEFAULT_HF_MODEL = "Qwen/Qwen2.5-3B-Instruct"
TIMEOUT_SECONDS = 60
MAX_NEW_TOKENS = 300


class LLMError(Exception):
    """The LLM could not be reached or returned something unusable."""


class OllamaLLM:
    def __init__(self, model=None, host=None, timeout=TIMEOUT_SECONDS):
        self.model = model or os.environ.get(MODEL_ENV) or DEFAULT_OLLAMA_MODEL
        self.host = (host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host
        self.timeout = timeout
        self.name = f"ollama:{self.model}"

    def generate(self, system, user, json_mode=False):
        body = {"model": self.model, "stream": False,
                "options": {"temperature": 0, "num_predict": MAX_NEW_TOKENS},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if json_mode:
            body["format"] = "json"
        request = urllib.request.Request(f"{self.host}/api/chat", data=json.dumps(body).encode("utf-8"),
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            raise LLMError(f"Ollama request failed: {exc}") from exc
        text = (data.get("message") or {}).get("content")
        if not isinstance(text, str):
            raise LLMError("Ollama returned no text")
        return text


class TransformersLLM:
    """Loads the model once. Import of transformers/torch happens only here, so the rest of
    the project never needs these packages."""

    def __init__(self, model=None):
        self.model_name = model or os.environ.get(MODEL_ENV) or DEFAULT_HF_MODEL
        self.name = f"transformers:{self.model_name}"
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise LLMError("transformers/torch are not installed (pip install transformers torch)") from exc
        self.torch = torch
        options = {"torch_dtype": "auto", "device_map": "auto"}
        if os.environ.get(FOUR_BIT_ENV, "").strip() == "1":
            import importlib.util
            if importlib.util.find_spec("bitsandbytes") is None:
                raise LLMError("4-bit loading needs bitsandbytes (pip install bitsandbytes)")
            from transformers import BitsAndBytesConfig
            options["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True,
                                                                bnb_4bit_compute_dtype=torch.float16)
            self.name += " (4-bit)"
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(self.model_name, **options)

    def generate(self, system, user, json_mode=False):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer([prompt], return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            output = self.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)


class CallableLLM:
    """Wraps any function f(system, user) -> str. Used in tests and notebooks."""

    def __init__(self, fn, name="custom"):
        self.fn = fn
        self.name = name

    def generate(self, system, user, json_mode=False):
        return self.fn(system, user)


def from_env():
    """The LLM chosen by RESTOCK_WHATIF_LLM, or None for 'none' / unset.
    Raises LLMError for an unknown backend or a backend that cannot load."""
    backend = os.environ.get(BACKEND_ENV, "none").strip().lower()
    if backend in ("", "none", "off", "rules"):
        return None
    if backend == "ollama":
        return OllamaLLM()
    if backend in ("transformers", "hf", "huggingface"):
        return TransformersLLM()
    raise LLMError(f"unknown {BACKEND_ENV}={backend!r}; use none, ollama or transformers")


def extract_json(text):
    """The first complete JSON object in the text (models sometimes add words or ``` fences)."""
    if not isinstance(text, str):
        raise LLMError("LLM output is not text")
    start = text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escape = False
        for pos in range(start, len(text)):
            ch = text[pos]
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
            elif ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        value = json.loads(text[start:pos + 1])
                    except ValueError:
                        break
                    if isinstance(value, dict):
                        return value
                    break
        start = text.find("{", start + 1)
    raise LLMError("no JSON object found in the LLM output")
