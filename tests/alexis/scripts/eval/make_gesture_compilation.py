"""Short video compilation of the gesture library: a few expert episodes per task, captioned in French (any Python with
numpy + ffmpeg on PATH, e.g. .venv-learn).

    .\\.venv-learn\\Scripts\\python.exe scripts\\eval\\make_gesture_compilation.py ^
        --task "Insertion d'une goupille|Goupille 12 x 60 mm dans un trou de 14 mm (jeu 1 mm)|outputs/taskspec_demos/insertion_goupille_so101/debug_episodes" ^
        --per_task 3 --out outputs/demo/Bibliotheque_gestes_insertion.mp4

Each --task is "title|subtitle|episodes folder". Successful episodes only (meta.json), the first --per_task of each.
Clip = external camera | wrist camera (1280 x 480); top caption: task, demo k/n; bottom caption: the expert's current
phase (from data.npz). A card before each task, an optional title and closing card.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_montage import FONT, FPS, H, W, _esc, card  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from cta_learn.datagen.stack_expert import PHASES  # noqa: E402

FR = {"ready": "mise en position", "approach": "approche", "descend": "descente", "close": "fermeture de la pince",
      "lift": "levée", "transport": "transport", "lower": "dépose", "release": "ouverture de la pince",
      "clear": "écartement du doigt fixe", "slide": "dégagement latéral", "retreat": "retrait", "done": "terminé",
      "align": "alignement sur l'axe du trou (boucle fermée)", "insert": "insertion lente",
      "press_up": "remontée au-dessus de la goupille", "press_close": "fermeture de la pince au-dessus",
      "press": "poussée avec le bout des doigts", "push_down": "descente derrière la pièce",
      "push": "poussée vers la butée (jusqu'au contact, à plat)", "push_back": "recul",
      "flip_carry": "transport de la barre couchée", "pitch": "rotation de la pince vers l'avant (la barre se redresse)",
      "flip_lower": "descente, inclinaison asservie sur la barre", "flip_back": "recul de la pince horizontale",
      "tip": "poussée du haut de la barre : elle bascule"}


def segments(phase: np.ndarray) -> list[tuple[float, float, str]]:
    out, start = [], 0
    for k in range(1, len(phase) + 1):
        if k == len(phase) or phase[k] != phase[start]:
            out.append((start / FPS, k / FPS, FR.get(PHASES[int(phase[start])], PHASES[int(phase[start])])))
            start = k
    return out


def clip(ep: Path, top: str, dst: Path) -> None:
    d = np.load(ep / "data.npz")
    draws = [f"drawtext=fontfile='{FONT}':expansion=none:text='{_esc(top)}':x=12:y=10:fontsize=22:fontcolor=white"
             ":box=1:boxcolor=black@0.55:boxborderw=6"]
    for a, b, text in segments(d["phase"]):
        draws.append(f"drawtext=fontfile='{FONT}':expansion=none:text='{_esc(text)}':x=12:y=h-40:fontsize=22:fontcolor=yellow"
                     f":box=1:boxcolor=black@0.55:boxborderw=6:enable='between(t,{a:.3f},{b:.3f})'")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(ep / "front.mp4"), "-i", str(ep / "wrist.mp4"),
                    "-filter_complex", f"[0][1]hstack=inputs=2,scale={W}:{H},{','.join(draws)}",
                    "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-r", str(FPS), "-an", str(dst)], check=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", action="append", required=True, help='"title|subtitle|episodes folder"')
    p.add_argument("--per_task", type=int, default=3)
    p.add_argument("--title", default=None, help="opening card ('|' = new line)")
    p.add_argument("--end", default=None, help="closing card ('|' = new line)")
    p.add_argument("--card_s", type=float, default=4.0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        parts = []
        if a.title:
            parts.append(tmp / "title.mp4")
            card(a.title.split("|"), a.card_s, parts[-1])
        for ti, spec in enumerate(a.task):
            title, subtitle, folder = spec.split("|")
            eps = [e for e in sorted(Path(folder).iterdir()) if (e / "meta.json").exists()
                   and json.loads((e / "meta.json").read_text(encoding="utf-8"))["success"]][: a.per_task]
            if not eps:
                raise SystemExit(f"no successful episode in {folder}")
            parts.append(tmp / f"card_{ti}.mp4")
            card([title, subtitle], a.card_s, parts[-1])
            for k, ep in enumerate(eps):
                parts.append(tmp / f"clip_{ti}_{k}.mp4")
                clip(ep, f"{title} - démonstration {k + 1}/{len(eps)} (expert scripté, simulation)", parts[-1])
            print(f"{title}: {len(eps)} episode(s) from {folder}")
        if a.end:
            parts.append(tmp / "end.mp4")
            card(a.end.split("|"), a.card_s, parts[-1])
        lst = tmp / "list.txt"
        lst.write_text("".join(f"file '{q.as_posix()}'\n" for q in parts), encoding="utf-8")
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                        str(out)], check=True)
    print("->", out)


if __name__ == "__main__":
    main()
