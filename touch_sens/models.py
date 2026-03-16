from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass
class FileMeta:
    serial: str
    material: str
    size: str
    pad: str

    def group_key(self, fields: Iterable[str]) -> str:
        parts = []
        for f in fields:
            if f == "serial":
                parts.append(self.serial)
            elif f == "material":
                parts.append(self.material)
            elif f == "size":
                parts.append(self.size)
            elif f == "pad":
                parts.append(self.pad)
        return "|".join(parts)
