# SPDX-FileCopyrightText: 2026 Goodsize Inc.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

from fractions import Fraction
from typing import Literal

import attrs

from avaturn_live_streamer.constant import FRAME_DURATION

ModelName = Literal["flashhead"]


@attrs.define
class RenderingModelDurations:
    present: Fraction
    future: Fraction


_DURATION_BY_MODEL: dict[ModelName, RenderingModelDurations] = {
    "flashhead": RenderingModelDurations(
        present=FRAME_DURATION * 24,
        future=Fraction(0),
    ),
}


def get_model_durations(model: ModelName) -> RenderingModelDurations:
    return _DURATION_BY_MODEL[model]
