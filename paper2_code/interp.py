"""Attach the hand-written interpretation (and decision records) to a generated output md."""
import config as CFG

PLACEHOLDERS = ("## Interpretation\n\n_(written after reviewing the numbers; see below)_\n",
                "## Interpretation\n\n_(added after review)_\n")


def attach(name):
    p = CFG.OUT / f"{name}.md"
    s = p.read_text()
    extra = (CFG.ROOT / "paper2_code" / "interpretations" / f"{name}.md").read_text()
    for ph in PLACEHOLDERS:
        if ph in s:
            s = s.replace(ph, extra)
            break
    else:
        s = s + "\n" + extra
    p.write_text(s)
