"""Kopien gemeinsamer Module: jede Demo hat ihre eigene Kopie (keine Importe aus anderen Demos); ein Test hält die Kopie fest.

* `bve_rng.py` ist die unveränderte Kopie der Vorlage `tools/templates/rng_splitmix64_exact.py` des Website-Repos (SplitMix64, `decimal`-feste Normalzahlen). Der Test vergleicht die
  Prüfsumme (SHA-256 nach Zeilenende-Normalisierung) mit dem Wert der Vorlage; liegt das Website-Repo daneben, zusätzlich Byte für Byte mit der Vorlage.
* `modul_frisch.py` (Hilfsmodul-Neuladen, nur Standardbibliothek) ist als Datei festgehalten; seine Funktion prüft `tests/test_modul_frisch.py`.
* Kein Modul der Demo importiert aus einer anderen Demo."""

import ast
import hashlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
VORLAGE = ROOT.parent / "sebastianhanisch-website" / "tools" / "templates" / "rng_splitmix64_exact.py"
SHA_RNG = "d69b2b2fd67c1234cc0d79249676a662a2189d02803eea7d2edfb04b7a505a3f"
SHA_MODUL_FRISCH = "68af7784ee3c1774c48837c5764a4981691c04bd89dad833c2528fae61f68b2f"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def test_rng_is_the_unchanged_template_copy():
    assert _sha(ROOT / "bve_rng.py") == SHA_RNG


@pytest.mark.skipif(not VORLAGE.exists(), reason="Website-Repo liegt nicht neben der Demo (CI)")
def test_rng_equals_the_template_byte_for_byte():
    assert (ROOT / "bve_rng.py").read_bytes().replace(b"\r\n", b"\n") == VORLAGE.read_bytes().replace(b"\r\n", b"\n")


def test_modul_frisch_is_the_recorded_copy():
    assert _sha(ROOT / "modul_frisch.py") == SHA_MODUL_FRISCH


def test_no_module_imports_from_another_demo():
    """Erlaubt sind Standardbibliothek, die eigenen Module und die Pakete aus requirements.txt; alles andere (etwa ein Modul mit fremdem Präfix) ist ein Fehler."""
    own = {p.stem for p in ROOT.glob("*.py")}
    erlaubt = {"streamlit", "numpy", "pandas", "plotly", "highspy"}
    fremd = []
    for path in sorted(ROOT.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names = [node.module.split(".")[0]]
            else:
                continue
            fremd += [f"{path.name}: {n}" for n in names if n not in own and n not in erlaubt and n not in sys.stdlib_module_names]
    assert not fremd, fremd
