# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The PULSAR Authors
"""The AWS console screenshots of the investor deck (stage 17): crop, hide, outline.

Input: the raw screenshots Gleb took in the AWS console (not in the repository: the CloudTrail
one shows the IAM user name). Output: docs/img/aws/*.png, the only versions published. Every
change is listed here so that anyone can see what was done to a picture:

  afi.png          CloudShell, `aws ec2 describe-fpga-images`: cropped above the shell prompt;
                   frame around the three AFIs of sessions s1, s2, s3 (the fourth is an older
                   build that never ran on a card)
  cloudtrail_s3.png CloudTrail event history for the s3 instance: the "User name" column is
                   covered (IAM user name); frame around the two records
  billing_dec.png  Billing, December 2026, EC2: cropped to the on-demand block of US East;
                   the mouse pointer painted over with the same row's background; frame around
                   the f2.6xlarge row
  f2_quota.png     Service Quotas, "Running On-Demand F instances": frame around the applied
                   value 24 next to the AWS default 0

  python scripts/aws_shots.py RAW_DIR [--out docs/img/aws]
  RAW_DIR holds 1.png (AFI), 2.png (CloudTrail), 3.png (billing), 4.png (quota)
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

ACCENT = (191, 85, 48)          # the Lab's --accent (light theme)


def frame(img: Image.Image, box: tuple[int, int, int, int], width: int = 4) -> None:
    ImageDraw.Draw(img).rounded_rectangle(box, radius=8, outline=ACCENT, width=width)


def afi(src: Image.Image) -> Image.Image:
    img = src.crop((0, 0, src.width, 226)).convert("RGB")
    frame(img, (22, 163, 902, 203), 2)
    return img


def cloudtrail(src: Image.Image) -> Image.Image:
    img = src.convert("RGB")
    d = ImageDraw.Draw(img)
    for y0, y1 in ((188, 222), (226, 260)):           # the two user-name cells
        d.rounded_rectangle((532, y0 + 6, 668, y1 - 6), radius=6, fill=(214, 211, 205))
    frame(img, (12, 184, img.width - 12, 262))
    return img


def billing(src: Image.Image) -> Image.Image:
    img = src.crop((0, 236, src.width, 516)).convert("RGB")      # the on-demand block of US East
    img.paste(img.crop((34, 47, 66, 77)), (34, 215))     # the pointer: same white row, tree line included
    frame(img, (8, 200, img.width - 8, 239))
    return img


def quota(src: Image.Image) -> Image.Image:
    img = src.convert("RGB")
    frame(img, (388, 270, 1000, 326))
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("raw", type=Path)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "docs" / "img" / "aws")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for n, (name, fn) in enumerate((("afi", afi), ("cloudtrail_s3", cloudtrail),
                                    ("billing_dec", billing), ("f2_quota", quota)), 1):
        img = fn(Image.open(a.raw / f"{n}.png"))
        img.save(a.out / f"{name}.png", optimize=True)
        print(a.out / f"{name}.png", img.size)


if __name__ == "__main__":
    main()
