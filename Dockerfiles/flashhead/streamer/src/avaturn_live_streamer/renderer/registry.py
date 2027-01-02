# SPDX-FileCopyrightText: 2026 Goodsize Inc.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import attrs
from pydantic import field_validator
from pydantic_settings import BaseSettings

from avaturn_live_streamer.renderer.interface import AbstractRendererClient
from avaturn_live_streamer.renderer.models import ModelName

from .config import RendererClientConfig, configure_renderer_client


class RenderersConfig(BaseSettings):
    """From RENDERERS__RENDERERS__FLASHHEAD__MODE and ..._LB_OR_INSTANCE_URL (settings.py)."""

    renderers: dict[str, RendererClientConfig] = {}

    @field_validator("renderers", mode="before")
    @classmethod
    def _normalize_keys(cls, value: object) -> object:
        return {str(k).lower(): v for k, v in value.items()} if isinstance(value, dict) else value


@attrs.define
class RendererClientRegistry:
    _renderers: dict[str, AbstractRendererClient]

    def get_renderer(self, model: ModelName) -> AbstractRendererClient:
        try:
            return self._renderers[model]
        except KeyError:
            raise ValueError(f"Unknown renderer: {model}")


def create_renderer_client_registry(config: RenderersConfig) -> RendererClientRegistry:
    return RendererClientRegistry(
        {n: configure_renderer_client(r, n) for n, r in config.renderers.items()}  # pyright: ignore[reportArgumentType]
    )
