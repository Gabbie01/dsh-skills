#!/usr/bin/env python3
"""Crop and zoom key regions of an image for AI-forensics inspection (cross-platform).

Usage:
  python3 crop_zoom.py <image-path> <output-dir>
  python3 crop_zoom.py <image-path> <output-dir> --face x,y,w,h
  python3 crop_zoom.py <image-path> <output-dir> --coords eyes=108,230,504,384

Engines (first available wins):
  1. Pillow (pip install pillow)            — all OS, honours EXIF orientation
  2. macOS `sips`
  3. Windows PowerShell System.Drawing
  4. ImageMagick `magick`/`convert`, or `ffmpeg`
If none is available the script exits with a clear message.

Regions:
  default mode       — proportional regions for a portrait/selfie framing
  --face x,y,w,h     — face box in pixels (forehead top-left .. chin bottom);
                       crops are derived from the face box (works for full-body shots)
  --coords name=...  — explicit crop in pixels, repeatable, overrides defaults
Outputs cropped PNG files and prints a JSON manifest.
"""
import argparse
import json
import os
import re
import shutil
import struct
import subprocess
import sys

# Default proportional regions for close-up portrait framing (x0, y0, x1, y1) as
# fractions of the full image.
REGIONS = {
    "hair_top":    (0.20, 0.00, 0.80, 0.30),
    "eyes":        (0.15, 0.18, 0.85, 0.48),
    "mouth_chin":  (0.25, 0.38, 0.75, 0.72),
    "hair_left":   (0.00, 0.05, 0.42, 0.78),
    "hair_right":  (0.58, 0.05, 1.00, 0.78),
    "lower_frame": (0.20, 0.65, 0.80, 1.00),
}


def pure_dims(path):
    """Read pixel dimensions from container headers (no third-party deps)."""
    with open(path, "rb") as f:
        head = f.read(64)
        if head[:8] == b"\x89PNG\r\n\x1a\n" and len(head) >= 24:
            w, h = struct.unpack(">II", head[16:24])
            return int(w), int(h)
        if head[:6] in (b"GIF87a", b"GIF89a") and len(head) >= 10:
            w, h = struct.unpack("<HH", head[6:10])
            return int(w), int(h)
        if head[:2] == b"BM" and len(head) >= 26:
            w, h = struct.unpack("<ii", head[18:26])
            return abs(int(w)), abs(int(h))
        if head[:3] == b"\xff\xd8\xff":
            f.seek(0)
            data = f.read()
            i = 2
            n = len(data)
            while i + 9 < n:
                if data[i] != 0xFF:
                    i += 1
                    continue
                while i < n and data[i] == 0xFF:
                    i += 1
                if i >= n:
                    break
                m = data[i]
                i += 1
                if m in (0xD8, 0x01) or 0xD0 <= m <= 0xD7:
                    continue
                if m == 0xD9:
                    break
                if i + 2 > n:
                    break
                ln = struct.unpack(">H", data[i:i + 2])[0]
                if m in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                    if i + 7 <= n:
                        h, w = struct.unpack(">HH", data[i + 3:i + 7])
                        return int(w), int(h)
                    break
                i += ln
        if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
            f.seek(0)
            data = f.read()
            i = 12
            while i + 8 <= len(data):
                cid = data[i:i + 4]
                size = struct.unpack("<I", data[i + 4:i + 8])[0]
                body = data[i + 8:i + 8 + size]
                if cid == b"VP8X" and len(body) >= 10:
                    w = 1 + int.from_bytes(body[4:7], "little")
                    h = 1 + int.from_bytes(body[7:10], "little")
                    return int(w), int(h)
                if cid == b"VP8 " and len(body) >= 10:
                    w = int.from_bytes(body[6:8], "little") & 0x3FFF
                    h = int.from_bytes(body[8:10], "little") & 0x3FFF
                    return int(w), int(h)
                if cid == b"VP8L" and len(body) >= 5:
                    b = body[1:5]
                    w = 1 + (((b[0] & 0x3F) << 8) | b[1])
                    h = 1 + (((b[2] & 0x0F) << 10) | (b[3] << 2) | ((b[0] & 0xC0) >> 6))
                    return int(w), int(h)
                i += 8 + size + (size % 2)
    raise RuntimeError("cannot read dimensions from container header")


def pillow_image(path):
    try:
        from PIL import Image, ImageOps
    except Exception:
        return None
    try:
        im = Image.open(path)
        im = ImageOps.exif_transpose(im)
        return im
    except Exception:
        return None


def platform_dims(path):
    """Fallback dimension reader using OS tools."""
    if sys.platform == "darwin":
        out = subprocess.run(["sips", "-g", "pixelWidth", "-g", "pixelHeight", path],
                             capture_output=True, text=True).stdout
        w = re.search(r"pixelWidth:\s*(\d+)", out)
        h = re.search(r"pixelHeight:\s*(\d+)", out)
        if w and h:
            return int(w.group(1)), int(h.group(1))
    if os.name == "nt":
        ps = r'''
Add-Type -AssemblyName System.Drawing
$img = [System.Drawing.Image]::FromFile($args[0])
Write-Output ("{0} {1}" -f $img.Width, $img.Height)
$img.Dispose()
'''
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps, path],
                           capture_output=True, text=True)
        parts = r.stdout.strip().split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            return int(parts[0]), int(parts[1])
    for cmd in (["magick", "identify", "-format", "%w %h", path],
                ["identify", "-format", "%w %h", path],
                ["ffprobe", "-v", "error", "-select_streams", "v:0",
                 "-show_entries", "stream=width,height", "-of", "csv=p=0", path]):
        if not shutil.which(cmd[0]):
            continue
        r = subprocess.run(cmd, capture_output=True, text=True)
        parts = re.split(r"[ ,x]", r.stdout.strip())
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            return int(parts[0]), int(parts[1])
    raise RuntimeError("cannot read image dimensions on this system")


def available_engines(src):
    """Engines that can actually be used on this machine, best first."""
    out = []
    if pillow_image(src) is not None:
        out.append("pillow")
    if sys.platform == "darwin" and shutil.which("sips"):
        out.append("sips")
    if os.name == "nt" and shutil.which("powershell"):
        out.append("powershell")
    for b in ("magick", "convert"):
        if shutil.which(b):
            out.append(b)
    if shutil.which("ffmpeg"):
        out.append("ffmpeg")
    return out


def detect_engine(src, forced=None):
    if forced and forced != "auto":
        if forced in available_engines(src):
            return forced
        return None
    engs = available_engines(src)
    return engs[0] if engs else None


def crop_pillow(src, cx, cy, cw, ch, out, scale):
    from PIL import Image
    im = pillow_image(src)
    if im is None:
        raise RuntimeError("Pillow cannot open image")
    try:
        reg = im.crop((cx, cy, cx + cw, cy + ch))
        if scale != 1:
            try:
                resample = Image.Resampling.LANCZOS
            except AttributeError:
                resample = Image.LANCZOS
            reg = reg.resize((cw * scale, ch * scale), resample)
        reg.save(out, "PNG")
    finally:
        try:
            im.close()
        except Exception:
            pass


def crop_sips(src, cx, cy, cw, ch, out, scale):
    def run(args):
        r = subprocess.run(args, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError((r.stderr or r.stdout).strip()[:300])
    run(["sips", "-c", str(ch), str(cw), "--cropOffset", str(cy), str(cx),
         "-s", "format", "png", src, "--out", out])
    if scale > 1:
        run(["sips", "-z", str(ch * scale), str(cw * scale), out, "--out", out])


def crop_powershell(src, cx, cy, cw, ch, out, scale):
    ps = r'''
Add-Type -AssemblyName System.Drawing
$src = $args[0]; $out = $args[1]
$cx = [int]$args[2]; $cy = [int]$args[3]; $cw = [int]$args[4]; $ch = [int]$args[5]
$dw = [int]($cw * [double]$args[6]); $dh = [int]($ch * [double]$args[6])
$img = [System.Drawing.Image]::FromFile($src)
$bmp = New-Object System.Drawing.Bitmap $dw, $dh
$g = [System.Drawing.Graphics]::FromImage($bmp)
$g.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
$g.DrawImage($img, (New-Object System.Drawing.Rectangle 0, 0, $dw, $dh), (New-Object System.Drawing.Rectangle $cx, $cy, $cw, $ch), [System.Drawing.GraphicsUnit]::Pixel)
$bmp.Save($out, [System.Drawing.Imaging.ImageFormat]::Png)
$g.Dispose(); $bmp.Dispose(); $img.Dispose()
'''
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps,
                        src, out, str(cx), str(cy), str(cw), str(ch), str(scale)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout).strip()[:300])


def crop_magick(src, cx, cy, cw, ch, out, scale, binary):
    args = [binary, src, "-crop", f"{cw}x{ch}+{cx}+{cy}", "+repage"]
    if scale != 1:
        args += ["-resize", f"{int(cw * scale)}x{int(ch * scale)}!"]
    args.append(out)
    r = subprocess.run(args, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout).strip()[:300])


def crop_ffmpeg(src, cx, cy, cw, ch, out, scale):
    vf = f"crop={cw}:{ch}:{cx}:{cy}"
    if scale != 1:
        vf += f",scale={int(cw * scale)}:{int(ch * scale)}"
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src,
                        "-vf", vf, "-frames:v", "1", out],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout).strip()[:300])


def do_crop(engine, src, cx, cy, cw, ch, out, scale):
    if engine == "pillow":
        crop_pillow(src, cx, cy, cw, ch, out, scale)
    elif engine == "sips":
        crop_sips(src, cx, cy, cw, ch, out, scale)
    elif engine == "powershell":
        crop_powershell(src, cx, cy, cw, ch, out, scale)
    elif engine in ("magick", "convert"):
        crop_magick(src, cx, cy, cw, ch, out, scale, engine)
    elif engine == "ffmpeg":
        crop_ffmpeg(src, cx, cy, cw, ch, out, scale)
    else:
        raise RuntimeError("no image cropping engine available")


def parse_face(spec):
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 4:
        raise ValueError("--face expects x,y,w,h")
    x, y, w, h = (float(p) for p in parts)
    if w <= 0 or h <= 0:
        raise ValueError("--face width/height must be positive")
    return x, y, w, h


def regions_from_face(x, y, w, h, W, H):
    """Derive forensic crops from a face box (forehead top-left .. chin)."""
    def clamp(v0, v1, lo, hi):
        return max(lo, min(v0, v1)), min(hi, max(v0, v1))
    regs = {}
    # hair / hairline: above and around the face
    rx0, rx1 = clamp(x - 0.35 * w, x + 1.35 * w, 0, W)
    ry0, ry1 = clamp(y - 0.35 * h, y + 0.35 * h, 0, H)
    regs["hair_top"] = (rx0 / W, ry0 / H, rx1 / W, ry1 / H)
    rx0, rx1 = clamp(x, x + w, 0, W)
    ry0, ry1 = clamp(y + 0.25 * h, y + 0.60 * h, 0, H)
    regs["eyes"] = (rx0 / W, ry0 / H, rx1 / W, ry1 / H)
    rx0, rx1 = clamp(x + 0.15 * w, x + 0.85 * w, 0, W)
    ry0, ry1 = clamp(y + 0.55 * h, y + 1.15 * h, 0, H)
    regs["mouth_chin"] = (rx0 / W, ry0 / H, rx1 / W, ry1 / H)
    rx0, rx1 = clamp(0, x + 0.35 * w, 0, W)
    ry0, ry1 = clamp(y - 0.35 * h, y + 1.35 * h, 0, H)
    regs["hair_left"] = (rx0 / W, ry0 / H, rx1 / W, ry1 / H)
    rx0, rx1 = clamp(x + 0.65 * w, W, 0, W)
    ry0, ry1 = clamp(y - 0.35 * h, y + 1.35 * h, 0, H)
    regs["hair_right"] = (rx0 / W, ry0 / H, rx1 / W, ry1 / H)
    regs["lower_frame"] = (0.20, 0.65, 0.80, 1.00)
    return regs


def main():
    ap = argparse.ArgumentParser(description="Crop and zoom key regions for AI-image forensics (cross-platform).")
    ap.add_argument("image")
    ap.add_argument("output_dir")
    ap.add_argument("--face", help="face box x,y,w,h in pixels (gives face-relative crops for full-body shots)")
    ap.add_argument("--coords", action="append", default=[],
                    help="explicit crop name=x0,y0,x1,y1 in pixels, repeatable; overrides defaults")
    ap.add_argument("--engine", default="auto",
                    choices=["auto", "pillow", "sips", "powershell", "magick", "convert", "ffmpeg"],
                    help="force a crop engine (default: first available)")
    ap.add_argument("--no-zoom", action="store_true", help="do not upscale crops")
    args = ap.parse_args()

    src = os.path.abspath(args.image)
    outdir = os.path.abspath(args.output_dir)
    os.makedirs(outdir, exist_ok=True)

    engine = detect_engine(src, args.engine)
    if engine is None:
        print(json.dumps({"error": "no cropping engine available (forced engine missing or nothing installed): "
                                   "install Pillow (pip install pillow) or ImageMagick/ffmpeg; "
                                   "macOS sips / Windows PowerShell are used automatically when present"},
                         ensure_ascii=False))
        return 1
    if engine == "pillow":
        im = pillow_image(src)
        if im is None:
            print(json.dumps({"error": "Pillow cannot open image"}, ensure_ascii=False))
            return 1
        W, H = im.size
        im.close()
    else:
        try:
            W, H = pure_dims(src)
        except Exception:
            W, H = platform_dims(src)

    mode = "proportional"
    regions = dict(REGIONS)
    if args.face:
        fx, fy, fw, fh = parse_face(args.face)
        regions = regions_from_face(fx, fy, fw, fh, W, H)
        mode = "face"
    for spec in args.coords:
        try:
            name, val = spec.split("=", 1)
            parts = [p.strip() for p in val.split(",")]
            x0, y0, x1, y1 = (float(p) for p in parts)
        except Exception:
            print(json.dumps({"error": f"bad --coords '{spec}' (want name=x0,y0,x1,y1)"}, ensure_ascii=False))
            return 1
        regions[name.strip()] = (x0 / W, y0 / H, x1 / W, y1 / H)
        if mode == "proportional":
            mode = "mixed"

    manifest = {"source": src, "dimensions": [W, H], "engine": engine, "mode": mode, "regions": []}
    for name, (x0, y0, x1, y1) in regions.items():
        cx = max(0, int(round(x0 * W)))
        cy = max(0, int(round(y0 * H)))
        ex = min(W, int(round(x1 * W)))
        ey = min(H, int(round(y1 * H)))
        cw = max(8, ex - cx)
        ch = max(8, ey - cy)
        out = os.path.join(outdir, f"{name}.png")
        try:
            scale = 1 if args.no_zoom else (2 if max(cw, ch) * 2 <= 2048 else max(1, 2048 // max(cw, ch)))
            do_crop(engine, src, cx, cy, cw, ch, out, scale)
            manifest["regions"].append({"name": name, "crop": [cx, cy, cw, ch], "scale": scale, "file": out})
        except Exception as e:
            manifest["regions"].append({"name": name, "error": str(e)[:300]})
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
