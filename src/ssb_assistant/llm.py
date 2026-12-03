import json
from .config import settings

def client():
    from anthropic import Anthropic
    if not settings.anthropic_api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is missing. Add it to your local .env file.")
    return Anthropic(api_key=settings.anthropic_api_key)

def ask_json(system: str, user: str, model: str | None = None) -> tuple[dict, dict]:
    """Call Claude and parse a JSON object. Returns (payload, usage metadata)."""
    response = client().messages.create(
        model=model or settings.model,
        # A newspaper page can contain several long articles. 3k tokens is
        # often too small and causes a syntactically incomplete JSON response.
        max_tokens=8000,
        system=system + "\nReturn valid JSON only. Do not wrap it in markdown fences.",
        messages=[{"role": "user", "content": user}],
    )
    text = "".join(block.text for block in response.content if getattr(block, "type", "") == "text")
    # Parse one complete JSON object, allowing harmless prose or markdown
    # fences around it. Slicing first-to-last braces breaks when the response
    # is truncated or contains braces in explanatory text.
    decoder = json.JSONDecoder()
    payload = None
    parse_error = None
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            candidate, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError as exc:
            parse_error = exc
            continue
        if isinstance(candidate, dict):
            payload = candidate
            break
    if payload is None:
        stop_reason = getattr(response, "stop_reason", None)
        detail = "response may have been truncated" if stop_reason == "max_tokens" else "response was not a complete JSON object"
        excerpt = text[-300:].replace("\n", " ")
        location = f" near character {parse_error.pos}" if parse_error else ""
        raise ValueError(f"Model {detail}{location} (stop_reason={stop_reason!r}). Ending: {excerpt!r}") from parse_error
    usage = {
        "input_tokens": getattr(response.usage, "input_tokens", 0),
        "output_tokens": getattr(response.usage, "output_tokens", 0),
        "model": response.model,
    }
    return payload, usage
