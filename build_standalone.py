"""Generate portrait-data.js so that index.html runs without a server.

    python build_standalone.py                      # the reference photograph
    python build_standalone.py photo.jpg --quality ultra
"""
from __future__ import annotations

import argparse
import sys

import config
from core.animation_engine import PortraitAnimator
from core.image_loader import ImageLoadError, load_image
from core.segmentation import segment
from core.web_package import write_data_js


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photo", nargs="?", default=str(config.REFERENCE_PHOTO))
    parser.add_argument("--quality", choices=list(config.QUALITY_PRESETS), default="high")
    parser.add_argument("--duration", type=float, default=6.0)
    args = parser.parse_args()

    try:
        image = load_image(args.photo)
    except (ImageLoadError, FileNotFoundError) as exc:
        print(f"Cannot open {args.photo}: {exc}", file=sys.stderr)
        return 1
    print("Segmenting ...")
    seg = segment(image)
    print(" ", seg.method, *seg.warnings)
    settings = config.Settings.from_dict({"quality": args.quality, "duration": args.duration})
    print("Animating ...")
    anim = PortraitAnimator(image, seg, settings).build()
    path = write_data_js(anim, config.BASE_DIR / "portrait-data.js")
    print(f"Wrote {path.name} ({path.stat().st_size / 1e6:.1f} MB). Open index.html.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
