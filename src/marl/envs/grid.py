"""Izgara ortamlarının ortak yardımcıları (eylem semantiği tek yerde)."""
from __future__ import annotations

import numpy as np

# eylem -> (satır, sütun) yer değişimi: 0=yukarı 1=aşağı 2=sol 3=sağ 4=bekle
DELTAS: dict[int, tuple[int, int]] = {
    0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1), 4: (0, 0),
}
N_MOVE_ACTIONS = 5


def move(pos: tuple[int, int], action: int, grid_size: int) -> tuple[int, int]:
    """Eylemi uygula; ızgara kenarında dur (taşma yok)."""
    dr, dc = DELTAS[int(action)]
    r, c = pos
    return (min(max(r + dr, 0), grid_size - 1), min(max(c + dc, 0), grid_size - 1))


def manhattan(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def patch_from_cells(
    center: tuple[int, int], radius: int, cells: set[tuple[int, int]]
) -> np.ndarray:
    """Egosentrik (2R+1)^2 pencere: hücre `cells` içindeyse 1 (ızgara dışı 0)."""
    r0, c0 = center
    size = 2 * radius + 1
    patch = np.zeros((size, size), dtype=np.float32)
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            if (r0 + dr, c0 + dc) in cells:
                patch[dr + radius, dc + radius] = 1.0
    return patch
