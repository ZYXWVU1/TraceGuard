"""Fixed Phase 6 rates in USD per million tokens."""

_DEFAULT_RATES = (0.15, 0.60)
_MODEL_RATES = {
    "qwen2.5-vl": (0.0, 0.0), "ollama": (0.0, 0.0), "local": (0.0, 0.0), "mock": (0.0, 0.0),
    "gpt-4o-mini": _DEFAULT_RATES, "gpt-4o": (2.50, 10.0), "gemini-2.5-flash": _DEFAULT_RATES,
}


def estimate_cost_usd(backend_name: str, prompt_tokens: int, completion_tokens: int) -> float:
    backend = backend_name.casefold()
    input_rate, output_rate = next(
        (rates for model, rates in _MODEL_RATES.items() if model in backend), _DEFAULT_RATES,
    )
    return (prompt_tokens * input_rate + completion_tokens * output_rate) / 1_000_000
