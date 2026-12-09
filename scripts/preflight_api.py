"""Preflight check for LLM API connectivity, multi-image input, and reasoning_effort/temperature compatibility."""

from __future__ import annotations

import base64
import io
import json
import os
import time
from pathlib import Path

import yaml
from openai import OpenAI
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent


def load_dotenv(path: Path) -> None:
    """Load KEY=VALUE pairs from a .env file into os.environ without overwriting existing vars."""
    if not path.exists():
        raise FileNotFoundError(f"Missing env file: {path}")
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        if not sep:
            continue
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def make_test_image_data_url(label: str, color: tuple[int, int, int]) -> str:
    """Generate a small PNG with a solid background and text label as a base64 data URL."""
    img = Image.new("RGB", (280, 120), color=color)
    draw = ImageDraw.Draw(img)
    draw.text((20, 45), label, fill=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def probe_call(client: OpenAI, model: str, messages: list[dict], **kwargs) -> dict:
    """Execute one chat completion call and return status, latency, usage, reasoning presence, and preview."""
    t0 = time.perf_counter()
    try:
        resp = client.chat.completions.create(model=model, messages=messages, **kwargs)
        elapsed = round(time.perf_counter() - t0, 2)
        msg = resp.choices[0].message
        content = msg.content or ""
        reasoning = getattr(msg, "reasoning_content", None) or (msg.model_extra or {}).get("reasoning_content")
        usage = resp.usage.model_dump() if resp.usage else None
        return {
            "ok": True,
            "latency_s": elapsed,
            "has_reasoning_content": bool(reasoning),
            "usage": usage,
            "content": content.strip()[:240],
        }
    except Exception as exc:
        elapsed = round(time.perf_counter() - t0, 2)
        return {
            "ok": False,
            "latency_s": elapsed,
            "error": f"{type(exc).__name__}: {exc}",
        }


def main() -> None:
    """Run preflight probes for the agent model and all configured observer models."""
    load_dotenv(ROOT / ".env")
    cfg = yaml.safe_load((ROOT / "configs" / "observer.yaml").read_text(encoding="utf-8"))

    api_key_env = cfg["api"]["api_key_env"]
    base_url = os.environ.get(cfg["api"]["base_url_env"], cfg["api"]["default_base_url"])
    api_key = os.environ.get(api_key_env, "")
    if not api_key:
        raise RuntimeError(f"Please fill {api_key_env} in {ROOT / '.env'} before running preflight.")

    client = OpenAI(base_url=base_url, api_key=api_key)
    img1 = make_test_image_data_url("IMG1: ALPHA 42", (30, 80, 160))
    img2 = make_test_image_data_url("IMG2: BETA 99", (160, 50, 40))

    results: dict[str, dict] = {}

    agent_model = cfg["agent"]["model"]
    results[agent_model] = {
        "role": "agent",
        "text_temp0": probe_call(
            client,
            agent_model,
            [{"role": "user", "content": 'Reply with strict JSON: {"status": "ok"}'}],
            temperature=0,
            max_tokens=512,
        ),
    }

    for obs in cfg["observers"]:
        model = obs["model"]
        obs_name = obs["name"]
        multi_img_messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Read the two images and return strict JSON only: "
                            '{"img1": "<text>", "img2": "<text>"}'
                        ),
                    },
                    {"type": "image_url", "image_url": {"url": img1}},
                    {"type": "image_url", "image_url": {"url": img2}},
                ],
            }
        ]
        results[model] = {
            "role": f"observer:{obs_name}",
            "text_temp0": probe_call(
                client,
                model,
                [{"role": "user", "content": 'Reply with strict JSON: {"status": "ok"}'}],
                temperature=0,
                max_tokens=512,
            ),
            "multi_image_temp0": probe_call(
                client,
                model,
                multi_img_messages,
                temperature=0,
                max_tokens=512,
            ),
            "reasoning_low_temp0": probe_call(
                client,
                model,
                [{"role": "user", "content": 'Reply with strict JSON: {"status": "ok"}'}],
                temperature=0,
                reasoning_effort="low",
                max_tokens=512,
            ),
        }

    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
