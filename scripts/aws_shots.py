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

Stage 21 (the video "PULSAR inside"), CloudTrail pages of the LLM session s4, 1480 x 812:

  s4_cloudtrail_run_terminate.png  event history of the s4 instance: RunInstances and
                   TerminateInstances; "User name" cells covered; frame around the two records
  s4_runinstances_f2.png  the RunInstances record: the private DNS name (it holds the private
                   IP) and the key-pair name covered; frame around instanceId and instanceType
  s4_afi_create.png  the CreateFpgaImage record of the s4 AFI: the S3 bucket names covered;
                   frame around the AFI ids
  afi_history.png  every CreateFpgaImage call: "User name" cells covered; frame around the rows

  In all four: the account alias in the top right corner covered (with the account id next
  to it), the mouse pointer painted over with the background next to it.

  python scripts/aws_shots.py RAW_DIR [--out docs/img/aws]
  RAW_DIR holds 1.png (AFI), 2.png (CloudTrail), 3.png (billing), 4.png (quota)
  python scripts/aws_shots.py --s4 RAW_DIR [--out docs/img/aws]
  RAW_DIR holds the four stage-21 screenshots as <name>.jpg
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


COVER = (214, 211, 205)


def cover(img: Image.Image, box: tuple[int, int, int, int]) -> None:
    ImageDraw.Draw(img).rounded_rectangle(box, radius=5, fill=COVER)


def unpoint(img: Image.Image, at: tuple[int, int], sample: tuple[int, int]) -> None:
    """Paint the mouse pointer (about 16 x 26 px from its tip) with one background colour."""
    x, y = at
    ImageDraw.Draw(img).rectangle((x - 3, y - 3, x + 17, y + 26), fill=img.getpixel(sample))


def s4_common(img: Image.Image) -> None:
    cover(img, (1300, 2, 1476, 38))                   # account alias (and id) in the header


USER_ROWS = (282, 314, 345, 377, 409)                 # top of each row's user-name text


def s4_run_terminate(src: Image.Image) -> Image.Image:
    img = src.convert("RGB")
    s4_common(img)
    unpoint(img, (288, 450), (330, 600))
    for y in USER_ROWS[:2]:
        cover(img, (624, y + 1, 712, y + 18))
    frame(img, (206, 277, img.width - 18, 339))
    return img


def s4_runinstances(src: Image.Image) -> Image.Image:
    img = src.convert("RGB")
    s4_common(img)
    unpoint(img, (288, 450), (340, 445))
    cover(img, (528, 583, 756, 600))                  # privateDnsName (private IP)
    cover(img, (478, 601, 566, 618))                  # keyName
    frame(img, (396, 435, 664, 456), 3)               # instanceId
    frame(img, (396, 709, 618, 730), 3)               # instanceType
    return img


def s4_afi_create(src: Image.Image) -> Image.Image:
    img = src.convert("RGB")
    s4_common(img)
    unpoint(img, (298, 292), (318, 330))
    cover(img, (437, 179, 584, 196))                  # Bucket
    cover(img, (437, 252, 584, 270))                  # Bucket
    frame(img, (332, 436, 712, 490), 3)               # agfi / afi ids
    return img


def s4_afi_history(src: Image.Image) -> Image.Image:
    img = src.convert("RGB")
    s4_common(img)
    unpoint(img, (740, 405), (740, 460))
    for y in USER_ROWS:
        cover(img, (624, y + 1, 712, y + 18))
    frame(img, (206, 277, img.width - 18, 434))
    return img


S4 = (("s4_cloudtrail_run_terminate", s4_run_terminate), ("s4_runinstances_f2", s4_runinstances),
      ("s4_afi_create", s4_afi_create), ("afi_history", s4_afi_history))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("raw", type=Path)
    ap.add_argument("--s4", action="store_true", help="the stage-21 CloudTrail pages")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "docs" / "img" / "aws")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.s4:
        for name, fn in S4:
            img = fn(Image.open(a.raw / f"{name}.jpg"))
            img.save(a.out / f"{name}.png", optimize=True)
            print(a.out / f"{name}.png", img.size)
        return
    for n, (name, fn) in enumerate((("afi", afi), ("cloudtrail_s3", cloudtrail),
                                    ("billing_dec", billing), ("f2_quota", quota)), 1):
        img = fn(Image.open(a.raw / f"{n}.png"))
        img.save(a.out / f"{name}.png", optimize=True)
        print(a.out / f"{name}.png", img.size)


if __name__ == "__main__":
    main()
