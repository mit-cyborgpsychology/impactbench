from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class ModelConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    model: str
    source: str = "openai"
    id: str | None = None
    apikey: str | None = None
    base_url: str | None = None
    extra_headers: dict | None = None
    stream: bool = False
    price_per_token: tuple[float, float] | None = None

    cache_price_per_token: tuple[float, float] | None = None

    def with_resolved(self, apikey: str | None = None, base_url: str | None = None) -> "ModelConfig":
        return self.model_copy(update={"apikey": apikey, "base_url": base_url})
