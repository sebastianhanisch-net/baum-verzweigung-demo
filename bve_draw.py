"""Zufallszahlen in Blöcken (SplitMix64) und Teilströme aus einem Zufalls-Seed.

`Draws` erbt von der unveränderten Kopie der Vorlage (`bve_rng.SplitMix64`) und ergänzt nur `uniform(n)`: n Werte auf einmal, vektorisiert (DEMO-PLAYBOOK 1c).
Die Werte sind dieselben wie bei n Aufrufen von `random()` (Test in tests/test_draw.py); gezogen wird `n` Mal, der Zustand rückt um n Schritte vor.
`sub_stream(seed, k)` gibt jedem Baum, jedem Pfad-Satz und jeder Instanz einen eigenen Strom, damit sich Reihenfolge und Zahl der Aufrufe nirgends
auf andere Ströme auswirken."""

import numpy as np

import bve_rng

MASK = bve_rng.MASK
GAMMA = 0x9E3779B97F4A7C15


def mix64(z: int) -> int:
    """Der Mischschritt von SplitMix64 (Ausgabefunktion), für einen Zustand z."""
    z &= MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


def _mix64_np(z):
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


class Draws(bve_rng.SplitMix64):
    """SplitMix64 mit Blockziehung `uniform(n)`: gleiche Folge wie n Aufrufe von `random()`."""

    def uniform(self, n: int) -> np.ndarray:
        if n <= 0:
            return np.zeros(0)
        idx = np.arange(1, n + 1, dtype=np.uint64)
        with np.errstate(over="ignore"):
            z = np.uint64(self.state) + idx * np.uint64(GAMMA)
            out = _mix64_np(z)
        self.state = (self.state + n * GAMMA) & MASK
        return (out >> np.uint64(11)).astype(np.float64) * (1.0 / (1 << 53))


def sub_stream(seed: int, k: int) -> Draws:
    """Eigener Strom Nr. k zu einem Zufalls-Seed (der Zustand wird durch den Mischschritt weit von allen anderen Strömen weggesetzt)."""
    return Draws(mix64((seed + (k + 1) * GAMMA) & MASK))
