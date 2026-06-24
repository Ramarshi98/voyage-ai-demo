"""Introspection endpoints — what model configs exist, etc. Useful for any
client (Swagger, the Streamlit app, or your own integration) that wants to
discover valid `config` slugs without hardcoding them."""
from typing import List, Optional

from fastapi import APIRouter
from pydantic import BaseModel

from config import COMPARISON_CONFIGS

router = APIRouter(prefix="/v1", tags=["Meta"])


class ConfigOut(BaseModel):
    slug: str
    name: str
    embed_model: str
    contextualized: bool
    rerank_model: Optional[str]


@router.get(
    "/configs",
    response_model=List[ConfigOut],
    summary="List available model configurations",
)
def list_configs() -> List[ConfigOut]:
    return [
        ConfigOut(
            slug=cfg.slug,
            name=cfg.name,
            embed_model=cfg.embed_model,
            contextualized=cfg.contextualized,
            rerank_model=cfg.rerank_model,
        )
        for cfg in COMPARISON_CONFIGS
    ]
