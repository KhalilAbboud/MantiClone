"""Writes synthetic demo 'photos' of a panel into data/demo/ (stand-ins: you have no physical SAN-LAB 2000)."""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

out = Path("data/demo")
out.mkdir(parents=True, exist_ok=True)
font = lambda size: ImageFont.load_default(size=size)  # noqa: E731


def panel(code: str | None, blurry: bool = False) -> Image.Image:
    im = Image.new("RGB", (1200, 800), (45, 48, 52))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((60, 60, 1140, 740), 30, fill=(70, 74, 80), outline=(20, 20, 20), width=6)
    d.text((100, 100), "SAN-LAB 2000", fill=(235, 235, 235), font=font(70))
    d.text((100, 200), "CONTROLLER A", fill=(190, 190, 190), font=font(40))
    d.ellipse((100, 330, 280, 510), fill=(255, 140, 0), outline=(255, 200, 120), width=8)  # the orange LED
    d.text((330, 350), "STATUS", fill=(220, 220, 220), font=font(50))
    if code:
        d.text((330, 430), code, fill=(255, 190, 90), font=font(110))
    if blurry:
        im = im.filter(ImageFilter.GaussianBlur(40)).point(lambda v: int(v * 0.35))
    return im


panel("AL-01").save(out / "panel_AL-01.png")
panel(None).save(out / "panel_no_code.png")
panel("AL-01", blurry=True).save(out / "panel_blurry.png")
print("wrote:", ", ".join(sorted(p.name for p in out.iterdir())))
