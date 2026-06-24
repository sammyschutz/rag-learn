"""Stage 4: generation — abstracted so Claude and a local model are interchangeable.

Like `VectorStore`, the pipeline only depends on the `Generator` interface, so you
switch between Claude and a local Ollama model with one env var (RAG_BACKEND) —
nothing in pipeline.py changes. Embeddings are already local, so with the Ollama
backend the whole RAG runs offline with no API key.

Two modes:
  - complete()  : one-shot generation (used by always-on RAG, ask.py)
  - agentic()   : a tool-calling loop where the MODEL decides whether to retrieve
                  (used by ask_agentic.py). `tools` is a normalized spec; each
                  backend translates it to its own tool-calling format.
"""
import json
import logging
from typing import Callable, Protocol

log = logging.getLogger("rag.generate")

# A normalized tool spec: {"name", "description", "parameters": <json schema>}.
# execute(name, args) -> result string. Each backend adapts these to its own API.
ToolExecutor = Callable[[str, dict], str]


class Generator(Protocol):
    name: str
    def complete(self, prompt: str, max_tokens: int = 1024) -> tuple[str, dict]: ...
    def agentic(self, question: str, tools: list[dict], execute: ToolExecutor,
                system: str, max_steps: int = 4) -> dict: ...


class ClaudeGenerator:
    """Generation via the Anthropic API. Needs ANTHROPIC_API_KEY."""

    def __init__(self, model: str):
        import anthropic  # imported lazily so the Ollama path needs no anthropic key

        self.client = anthropic.Anthropic()
        self.model = model
        self.name = model

    def complete(self, prompt: str, max_tokens: int = 1024) -> tuple[str, dict]:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        text = next(b.text for b in resp.content if b.type == "text")
        usage = {
            "in": resp.usage.input_tokens,
            "out": resp.usage.output_tokens,
            "stop": resp.stop_reason,
        }
        return text, usage

    def agentic(self, question, tools, execute, system, max_steps=4) -> dict:
        claude_tools = [
            {"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
            for t in tools
        ]
        messages = [{"role": "user", "content": question}]
        steps, in_tok, out_tok = [], 0, 0

        for step in range(1, max_steps + 1):
            log.info("[AGENT] step %d: asking the model (it decides: answer or call a tool)", step)
            resp = self.client.messages.create(
                model=self.model, max_tokens=1024, system=system,
                tools=claude_tools, messages=messages,
            )
            in_tok += resp.usage.input_tokens
            out_tok += resp.usage.output_tokens

            if resp.stop_reason != "tool_use":
                log.info("[AGENT] step %d: model answered directly — no tool call", step)
                text = "".join(b.text for b in resp.content if b.type == "text")
                return {"answer": text, "steps": steps, "usage": {"in": in_tok, "out": out_tok}}

            messages.append({"role": "assistant", "content": resp.content})
            results = []
            for b in resp.content:
                if b.type == "tool_use":
                    log.info("[AGENT] step %d: model chose to call %s(%s)", step, b.name, b.input)
                    out = execute(b.name, b.input)
                    steps.append({"tool": b.name, "args": b.input})
                    results.append({"type": "tool_result", "tool_use_id": b.id, "content": out})
            messages.append({"role": "user", "content": results})

        return {"answer": "(stopped: hit max tool steps)", "steps": steps,
                "usage": {"in": in_tok, "out": out_tok}}


class OllamaGenerator:
    """Generation via a local Ollama model (https://ollama.com). No key, runs offline."""

    def __init__(self, model: str, host: str = "http://localhost:11434"):
        import httpx  # already installed as an anthropic dependency

        self._httpx = httpx
        self.model = model
        self.host = host.rstrip("/")
        self.name = f"ollama:{model}"

    def _post(self, path: str, body: dict) -> dict:
        try:
            resp = self._httpx.post(f"{self.host}{path}", json=body, timeout=300)
            resp.raise_for_status()
        except self._httpx.HTTPError as e:
            raise RuntimeError(
                f"Could not reach Ollama at {self.host}. Is it running?\n"
                f"  1. Install:  https://ollama.com  (or `brew install ollama`)\n"
                f"  2. Start:    brew services start ollama\n"
                f"  3. Pull the model:  ollama pull {self.model}"
            ) from e
        return resp.json()

    def complete(self, prompt: str, max_tokens: int = 1024) -> tuple[str, dict]:
        data = self._post("/api/generate", {
            "model": self.model, "prompt": prompt, "stream": False,
            "options": {"num_predict": max_tokens},
        })
        usage = {
            "in": data.get("prompt_eval_count"),
            "out": data.get("eval_count"),
            "stop": data.get("done_reason"),
        }
        return data.get("response", ""), usage

    def agentic(self, question, tools, execute, system, max_steps=4) -> dict:
        ollama_tools = [
            {"type": "function", "function": {
                "name": t["name"], "description": t["description"], "parameters": t["parameters"],
            }}
            for t in tools
        ]
        messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
        steps, in_tok, out_tok = [], 0, 0

        for step in range(1, max_steps + 1):
            log.info("[AGENT] step %d: asking the model (it decides: answer or call a tool)", step)
            data = self._post("/api/chat", {
                "model": self.model, "messages": messages, "tools": ollama_tools, "stream": False,
            })
            in_tok += data.get("prompt_eval_count") or 0
            out_tok += data.get("eval_count") or 0
            msg = data["message"]
            tool_calls = msg.get("tool_calls") or []

            if not tool_calls:
                log.info("[AGENT] step %d: model answered directly — no tool call", step)
                return {"answer": msg.get("content", ""), "steps": steps,
                        "usage": {"in": in_tok, "out": out_tok}}

            messages.append(msg)  # assistant turn carrying the tool_calls
            for tc in tool_calls:
                fn = tc["function"]
                name = fn["name"]
                args = fn.get("arguments") or {}
                if isinstance(args, str):  # some versions return a JSON string
                    args = json.loads(args)
                log.info("[AGENT] step %d: model chose to call %s(%s)", step, name, args)
                out = execute(name, args)
                steps.append({"tool": name, "args": args})
                messages.append({"role": "tool", "tool_name": name, "content": out})

        return {"answer": "(stopped: hit max tool steps)", "steps": steps,
                "usage": {"in": in_tok, "out": out_tok}}


def make_generator() -> Generator:
    """Build the generator the config selects (RAG_BACKEND = claude | ollama)."""
    from .config import BACKEND, GEN_MODEL, OLLAMA_HOST, OLLAMA_MODEL

    if BACKEND == "ollama":
        log.debug("[GENERATE] backend=ollama model=%s", OLLAMA_MODEL)
        return OllamaGenerator(OLLAMA_MODEL, OLLAMA_HOST)
    log.debug("[GENERATE] backend=claude model=%s", GEN_MODEL)
    return ClaudeGenerator(GEN_MODEL)
