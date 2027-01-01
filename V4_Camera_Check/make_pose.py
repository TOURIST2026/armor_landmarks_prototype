"""Generate nominal V4.1 planar points from measured border centreline spans."""
import argparse
import json
import math
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("width_mm", type=float)
    ap.add_argument("height_mm", type=float)
    ap.add_argument("--output", type=Path, default=Path("models/classes.json"))
    args = ap.parse_args()
    if not all(math.isfinite(v) and v > 0 for v in (args.width_mm, args.height_mm)):
        ap.error("Expected positive border centreline spans in mm")
    shapes = json.loads(Path("models/pose_ratios.json").read_text())
    classes = []
    for color in ("B", "R"):
        for name, shape in shapes.items():
            points = [[x * args.width_mm, y * args.height_mm, 0.] for x, y in shape]
            classes.append(dict(id=len(classes), name=color+name, points=points))
    with args.output.open("x") as f:
        json.dump(dict(units="mm", classes=classes), f, indent=2)

if __name__ == "__main__":
    main()
