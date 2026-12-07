# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""One frozen head assignment and its local attention schedule."""

from dataclasses import dataclass


@dataclass(frozen=True)
class HeadPartition:
    widths: tuple[int, ...]
    concurrent: bool = False

    def __post_init__(self):
        if not self.widths or any(type(width) is not int or width <= 0 for width in self.widths):
            raise ValueError("Head widths must be positive integers")
        if self.concurrent and len(self.widths) not in (2, 3):
            raise ValueError("Concurrent attention requires two or three head groups")
