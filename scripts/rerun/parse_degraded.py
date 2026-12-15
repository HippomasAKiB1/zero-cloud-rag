"""Scan-like degradation of the 15 Khatian pages (amendment row 2026-12-15), parsed as Ld, A11d, L11d (CPU) and Bd (Florence-2).
The 60 BaFCo pages are copied from the undamaged condition, so retrieval still runs over 75 pages. Severity fixed before any OCR of these images."""
import io, random, shutil, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
import numpy as np  # noqa: E402
from PIL import Image, ImageFilter  # noqa: E402


def degrade(img: Image.Image, seed: int) -> Image.Image:
    """Rotation within +/-1 degree, blur (sigma 1), a left-right brightness ramp of 25 %, Gaussian noise (sd 12), JPEG quality 40."""
    rnd, rng = random.Random(seed), np.random.default_rng(seed)
    img = img.convert("RGB").rotate(rnd.uniform(-1, 1), resample=Image.BICUBIC, fillcolor=(255, 255, 255)).filter(ImageFilter.GaussianBlur(1.0))
    x = np.asarray(img, dtype=np.float32) * np.linspace(1.0, 0.75, img.width, dtype=np.float32)[None, :, None]
    x = np.clip(x + rng.normal(0, 12, x.shape), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(x).save(buf, "JPEG", quality=40)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def selftest():
    a = Image.new("RGB", (200, 100), (200, 200, 200))
    x, y = np.asarray(degrade(a, 1)), np.asarray(degrade(a, 1))
    assert (x == y).all() and x.shape == (100, 200, 3) and x[:, :40].mean() > x[:, -40:].mean() + 20


if __name__ == "__main__":
    selftest()
    import pytesseract
    from common import NvmlPeak, PARSE_DIR, pages, thermal_guard
    from e1_parse import load_florence, parse_b, parse_l
    from zerocloud.parsing.layout_md import Box, boxes_to_markdown
    KW = dict(lang="ben+eng", config="--psm 11")

    def l11(img):
        d = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT, **KW)
        return boxes_to_markdown([Box(d["left"][i], d["top"][i], d["left"][i] + d["width"][i], d["top"][i] + d["height"][i], d["text"][i])
                                  for i in range(len(d["text"])) if str(d["text"][i]).strip() and float(d["conf"][i]) >= 0])
    kh = [p for p in pages() if p["label"] == "khatian_synthetic"]
    img_dir = PARSE_DIR.parent / "degraded_pages"
    img_dir.mkdir(exist_ok=True)
    for c in ("L", "A11", "L11", "B"):
        (PARSE_DIR / f"{c}d").mkdir(exist_ok=True)
        for p in pages():
            if p["label"] != "khatian_synthetic":
                shutil.copyfile(PARSE_DIR / c / f"{p['page_id']}.md", PARSE_DIR / f"{c}d" / f"{p['page_id']}.md")
    ims = {}
    for k, p in enumerate(kh):
        ims[p["page_id"]] = im = degrade(Image.open(p["path"]), 2026 + k)
        im.save(img_dir / f"{p['page_id']}.png")
        for c, t in (("L", parse_l(im)), ("A11", pytesseract.image_to_string(im, **KW)), ("L11", l11(im))):
            (PARSE_DIR / f"{c}d" / f"{p['page_id']}.md").write_text(t, encoding="utf-8")
    with NvmlPeak() as nv:
        model, proc = load_florence()
        for pid, im in ims.items():
            thermal_guard(nv, f"degraded_{pid}")
            out = parse_b(model, proc, im)
            (PARSE_DIR / "Bd" / f"{pid}.md").write_text(out[0] if isinstance(out, tuple) else out, encoding="utf-8")
            print(pid, flush=True)
