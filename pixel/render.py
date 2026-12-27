"""Render a fixed font and a prompt as consecutive 8 by 16 grayscale cells."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def render(font, byte):
    cell = Image.new("L", (8, 16))
    if byte == 10 or 32 <= byte <= 126:
        ImageDraw.Draw(cell).text((0, 0), "↵" if byte == 10 else chr(byte), font=font, fill=255)
    return cell.tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="?", default="ROMEO:\n")
    args = parser.parse_args()
    if not args.prompt or any(c != "\n" and not " " <= c <= "~" for c in args.prompt):
        parser.error("expected printable ASCII or newline, at least one character")
    font = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 13)
    glyphs = [render(font, i) for i in range(128)]
    if len(set(glyphs)) != 96:
        raise ValueError("two printable glyphs have identical pixels")
    folder = Path("data/pixel")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "font.gray").write_bytes(b"".join(glyphs))
    (folder / "prompt.gray").write_bytes(b"".join(glyphs[ord(c)] for c in args.prompt))


if __name__ == "__main__":
    main()
