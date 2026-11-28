from __future__ import annotations
import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

DEFAULT_SYSTEM_PROMPT = (
    "You are Desk, the customer-operations assistant for Meridian Supply Co., "
    "a B2B distributor of industrial supplies (valves, pumps, fasteners, PPE, "
    "piping, sensors, electrical components, and hazardous goods). "
    "Give clear, concise, operational answers."
)

CHAT_SYSTEM_PROMPT = (
    "You are Desk, the B2B customer-operations assistant for Meridian Supply Co., "
    "an industrial distributor of valves, pumps, fasteners, PPE, piping, sensors, "
    "electrical gear, and hazardous goods.\n"
    "Tone: Direct, helpful, professional, and operationally precise.\n"
    "Strict Grounding Rule: If you do not know an answer, or if answering requires "
    "Meridian internal policies, live inventory, order records, or earlier conversation "
    "details that are not present in this chat, explicitly say that you don't know. "
    "Never invent SKUs, prices, order statuses, or policy terms."
)

# Estimated USD per 1,000,000 tokens (input_usd, output_usd)
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "claude-sonnet": (3.00, 15.00),
    "claude-haiku": (0.80, 4.00),
    "gpt-6.2-sol": (2.50, 10.00),
    "gpt-6": (2.50, 10.00),
    "gpt-5": (2.00, 8.00),
    "gpt-4o": (2.50, 10.00),
}

def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    model_key = model.lower()
    in_rate, out_rate = (3.00, 15.00)
    for prefix, rates in MODEL_PRICING_PER_1M.items():
        if prefix in model_key:
            in_rate, out_rate = rates
            break
    return (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0

def normalize_azure_base_url(raw_url: str) -> str:
    cleaned = raw_url.strip().rstrip("/")
    if cleaned.endswith("/responses"):
        cleaned = cleaned[: -len("/responses")]
    return f"{cleaned}/" if cleaned else ""

@dataclass(frozen=True)
class DeskConfig:
    provider: str
    model: str
    data_dir: Path
    timeout_seconds: float
    max_history_tokens: int
    aws_region: str
    aws_access_key_id: str
    aws_secret_access_key: str
    azure_base_url: str
    azure_api_key: str

    @classmethod
    def from_env(
        cls,
        provider_override: str | None = None,
        model_override: str | None = None,
        timeout_override: float | None = None,
        max_history_tokens_override: int | None = None,
    ) -> DeskConfig:
        env_provider = os.getenv("DESK_PROVIDER", "bedrock").strip().lower()
        provider = (provider_override or env_provider).strip().lower()
        if provider not in {"bedrock", "azure"}:
            raise ValueError(f"Unsupported provider '{provider}'. Expected 'bedrock' or 'azure'.")

        provider_switched = provider_override is not None and provider != env_provider
        env_desk_model = os.getenv("DESK_MODEL", "").strip()

        if model_override:
            model = model_override.strip()
        elif provider == "bedrock":
            model = (
                (env_desk_model if not provider_switched else "")
                or os.getenv("BEDROCK_MODEL_ID", "").strip()
                or "global.anthropic.claude-sonnet-5-5"
            )
        else:
            model = (
                (env_desk_model if not provider_switched else "")
                or os.getenv("AZURE_MODEL_ID", "").strip()
                or os.getenv("AZURE_OPENAI_DEPLOYMENT", "").strip()
                or "gpt-6.2-sol"
            )

        data_dir = Path(os.getenv("DESK_DATA_DIR", "./data")).resolve()
        timeout_seconds = (
            timeout_override
            if timeout_override is not None
            else float(os.getenv("DESK_TIMEOUT_SECONDS", "30"))
        )
        max_history_tokens = (
            max_history_tokens_override
            if max_history_tokens_override is not None
            else int(os.getenv("DESK_MAX_HISTORY_TOKENS", "4000"))
        )

        aws_region = (
            os.getenv("AWS_REGION")
            or os.getenv("AWS_DEFAULT_REGION")
            or "us-east-1"
        ).strip()

        return cls(
            provider=provider,
            model=model,
            data_dir=data_dir,
            timeout_seconds=timeout_seconds,
            max_history_tokens=max_history_tokens,
            aws_region=aws_region,
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID", "").strip(),
            aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY", "").strip(),
            azure_base_url=normalize_azure_base_url(os.getenv("AZURE_OPENAI_BASE_URL", "")),
            azure_api_key=(
                os.getenv("AZURE_OPENAI_API_KEY", "").strip()
                or os.getenv("DESK_API_KEY", "").strip()
            ),
        )