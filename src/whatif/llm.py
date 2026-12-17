"""Free, open-weight LLM backends for the What-If simulator. No paid API, no API key.

Backends (chosen with the environment variable RESTOCK_WHATIF_LLM):
- "none" (default): no LLM; the rule parser and template explanation are used.
- "ollama": a local Ollama server (https://ollama.com). Model from RESTOCK_WHATIF_MODEL,
  default "qwen2.5:3b-instruct"; server from OLLAMA_HOST, default http://localhost:11434.
- "transformers": Hugging Face transformers, for Colab (GPU recommended). Model from
  RESTOCK_WHATIF_MODEL, default "Qwen/Qwen2.5-3B-Instruct" (about 6 GB on a T4).
  RESTOCK_WHATIF_4BIT=1 loads the model in 4-bit (needs bitsandbytes), e.g. for
  "Qwen/Qwen2.5-7B-Instruct" on a T4.

- "groq": Groq's hosted API, free tier (no card; rate-limited). Needs GROQ_API_KEY (Streamlit
  secrets or environment, never in the repository). Model from RESTOCK_WHATIF_MODEL, default
  "openai/gpt-oss-20b"; check the free models in the Groq console before recording.
- "openai_compatible": any OpenAI-style chat API, e.g. OpenRouter: RESTOCK_WHATIF_BASE_URL,
  RESTOCK_WHATIF_API_KEY and RESTOCK_WHATIF_MODEL.

Any backend error (no key, 401, 429 rate limit, timeout, no network) is caught by the caller and
the rule parser / template is used instead, so a missing or broken LLM never stops the simulator.

Every backend records what it sends in `.sent` (system and user text), so the app can show
exactly what left the machine. Hosted backends also cache answers to identical requests, so a
repeated question (e.g. re-recording the demo) does not spend free-tier requests.
"""
import json
import os
import time
import urllib.error
import urllib.request

BACKEND_ENV = "RESTOCK_WHATIF_LLM"
SECRET_KEYS = ("RESTOCK_WHATIF_LLM", "RESTOCK_WHATIF_MODEL", "RESTOCK_WHATIF_MODE", "GROQ_API_KEY",
               "RESTOCK_WHATIF_BASE_URL", "RESTOCK_WHATIF_API_KEY")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
API_MAX_TOKENS = 1000           # hosted reasoning models need room before the final answer
# Groq is behind Cloudflare, which refuses Python's default "Python-urllib" User-Agent with
# HTTP 403 "error code: 1010" (Colab check, Dec 15). Any named client is accepted.
USER_AGENT = "restockai-whatif/1.0"
# Free tiers limit requests/tokens per minute (Colab check, Dec 15: Groq answered the first few
# questions of a fast 22-question run, then HTTP 429). On 429: wait as the provider asks
# (Retry-After, at most RETRY_WAIT_MAX s) and retry, at most RETRY_ATTEMPTS times.
RETRY_ATTEMPTS = 2
RETRY_WAIT_MAX = 30
RETRY_WAIT_DEFAULT = 5
SENT_LOG_LIMIT = 50
MODEL_ENV = "RESTOCK_WHATIF_MODEL"
FOUR_BIT_ENV = "RESTOCK_WHATIF_4BIT"
DEFAULT_OLLAMA_MODEL = "qwen2.5:3b-instruct"
DEFAULT_HF_MODEL = "Qwen/Qwen2.5-3B-Instruct"
TIMEOUT_SECONDS = 60
MAX_NEW_TOKENS = 300


class LLMError(Exception):
    """The LLM could not be reached or returned something unusable."""


def retry_wait(header):
    """Seconds to wait after HTTP 429: the provider's Retry-After, else a default, at most RETRY_WAIT_MAX."""
    try:
        seconds = float(header)
    except (TypeError, ValueError):
        seconds = RETRY_WAIT_DEFAULT
    return max(0.0, min(seconds, RETRY_WAIT_MAX))


def record(backend, system, user):
    """Keep what is sent to the model (most recent SENT_LOG_LIMIT requests)."""
    sent = backend.__dict__.setdefault("sent", [])
    sent.append({"system": system, "user": user})
    del sent[:-SENT_LOG_LIMIT]


class OpenAICompatibleLLM:
    """OpenAI-style /chat/completions over HTTPS, with urllib only (no extra package)."""

    def __init__(self, base_url, api_key, model, name=None, timeout=TIMEOUT_SECONDS):
        if not api_key:
            raise LLMError("no API key set (use Streamlit secrets or an environment variable)")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.name = name or f"api:{model}"
        self.cache = {}
        self.sent = []
        self.requests_made = 0

    def generate(self, system, user, json_mode=False):
        key = (system, user, json_mode)
        if key in self.cache:
            return self.cache[key]
        record(self, system, user)
        body = {"model": self.model, "temperature": 0, "max_tokens": API_MAX_TOKENS,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        payload = json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}",
                   "User-Agent": USER_AGENT}
        for attempt in range(RETRY_ATTEMPTS + 1):
            request = urllib.request.Request(f"{self.base_url}/chat/completions", data=payload, headers=headers)
            self.requests_made += 1
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    data = json.loads(response.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                if exc.code == 429 and attempt < RETRY_ATTEMPTS:
                    time.sleep(retry_wait(exc.headers.get("Retry-After")))
                    continue
                reason = {401: "invalid API key", 403: "access refused", 404: "model or address not found",
                          429: "free-tier rate limit reached"}.get(exc.code, "request refused")
                try:                      # the provider's short error text, never the key
                    detail = exc.read(200).decode("utf-8", "replace").strip().replace(self.api_key, "***")
                except Exception:
                    detail = ""
                raise LLMError(f"{self.name}: {reason} (HTTP {exc.code})" + (f": {detail}" if detail else "")) from exc
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                raise LLMError(f"{self.name}: request failed ({exc})") from exc
        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"{self.name}: unexpected response") from exc
        if not isinstance(text, str) or not text.strip():
            raise LLMError(f"{self.name}: empty answer")
        self.cache[key] = text
        return text


class OllamaLLM:
    def __init__(self, model=None, host=None, timeout=TIMEOUT_SECONDS):
        self.model = model or os.environ.get(MODEL_ENV) or DEFAULT_OLLAMA_MODEL
        self.host = (host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host
        self.timeout = timeout
        self.name = f"ollama:{self.model}"

    def generate(self, system, user, json_mode=False):
        record(self, system, user)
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
        record(self, system, user)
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
        record(self, system, user)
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
    if backend == "groq":
        return OpenAICompatibleLLM(GROQ_BASE_URL, os.environ.get("GROQ_API_KEY", "").strip(),
                                   os.environ.get(MODEL_ENV) or DEFAULT_GROQ_MODEL,
                                   name=f"groq:{os.environ.get(MODEL_ENV) or DEFAULT_GROQ_MODEL}")
    if backend in ("openai_compatible", "openai-compatible", "api"):
        base = os.environ.get("RESTOCK_WHATIF_BASE_URL", "").strip()
        model = os.environ.get(MODEL_ENV, "").strip()
        if not base or not model:
            raise LLMError("openai_compatible needs RESTOCK_WHATIF_BASE_URL and RESTOCK_WHATIF_MODEL")
        return OpenAICompatibleLLM(base, os.environ.get("RESTOCK_WHATIF_API_KEY", "").strip(), model)
    raise LLMError(f"unknown {BACKEND_ENV}={backend!r}; use none, groq, openai_compatible, ollama or transformers")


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
