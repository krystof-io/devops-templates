# SPDX-FileCopyrightText: 2026 Goodsize Inc.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

from typing import Literal

from pydantic_settings import BaseSettings

from avaturn_live_streamer.renderer.models import ModelName

from .interface import AbstractRendererClient

RendererLoadBalancerMode = Literal["single"]


class RendererClientConfig(BaseSettings):
    mode: RendererLoadBalancerMode
    lb_or_instance_url: str | None = None


def configure_renderer_client(
    config: RendererClientConfig, model: ModelName
) -> AbstractRendererClient:
    import flash_pieces

    return flash_pieces.FaceClient(config.lb_or_instance_url)
