"""One-off tidy of existing YouTube summary notes (Paul 2026-11-09).

For every note with `source_type: youtube_summary` in the public AI-Vault and the private Vault_OneDrive:
  - remove the model's chatter from the generated sections ("Certainly! Here's a summary of the video:",
    "Let me know if ..."), via youtube_summarise.clean_report_text;
  - add the credibility heading (frontmatter credibility_tier/credibility_label and a **Credibility:** line under
    the URL), rated on the channel by credtier rules.video_rec.
Nothing else in a note changes. Each changed note's original is copied first to
P:/Knowledge_Superseded/youtube-notes-2026-11-09/<vault>/<same path>.

  python scripts/youtube_notes_tidy.py            # dry run: counts and three sample diffs
  python scripts/youtube_notes_tidy.py --apply
"""
from __future__ import annotations

import argparse
import difflib
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from worker.handlers import youtube_summarise as y  # noqa: E402

VAULTS = {"AI-Vault": Path("/mnt/c/Users/paul/Documents/AI-Vault"),
          "Vault_OneDrive": Path("/mnt/c/Users/paul/OneDrive - VentraIP Australia/Vault_OneDrive")}
BACKUP = Path("/mnt/p/Knowledge_Superseded/youtube-notes-2026-11-09")


def notes(root: Path) -> list[Path]:
    out = subprocess.run(["grep", "-rl", "--include=*.md", "-m1", "source_type: youtube_summary", "."],
                         cwd=root, capture_output=True, text=True).stdout.splitlines()
    return [root / (p[2:] if p.startswith("./") else p) for p in out]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    if y._credtier_rules() is None:
        print("credibility rules unavailable; nothing changed")
        return 2
    samples, stats = [], {}
    for label, root in VAULTS.items():
        n = chatter = rated = 0
        for path in notes(root):
            n += 1
            old = path.read_text(encoding="utf-8")
            cleaned = y.clean_report_text(old)
            new = y.ensure_credibility(cleaned)
            chatter += cleaned != old
            rated += new != cleaned
            if new == old:
                continue
            if len(samples) < 3 and cleaned != old:
                samples.append("".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                                            str(path.name), "tidied", n=1)))
            if a.apply:
                rel = path.relative_to(root)
                bak = BACKUP / label / rel
                bak.parent.mkdir(parents=True, exist_ok=True)
                if not bak.exists():
                    shutil.copy2(path, bak)
                tmp = path.with_name(f".{path.name}.tidy.tmp")
                tmp.write_text(new, encoding="utf-8")
                os.replace(tmp, path)
        stats[label] = (n, chatter, rated)
    for label, (n, chatter, rated) in stats.items():
        print(f"{label}: {n} YouTube notes, {chatter} with chatter removed, {rated} given a credibility heading")
    if not a.apply:
        print("\n".join(samples))
        print("dry run: nothing written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
