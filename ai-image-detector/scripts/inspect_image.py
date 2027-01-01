#!/usr/bin/env python3
"""Inspect an image's container structure and metadata (no third-party deps).

Usage: python3 inspect_image.py <image-path>
Output: JSON on stdout.

Fields (backward compatible):
  path, size_bytes, format, dimensions, exif, xmp_present, xmp_creator_tool,
  xmp_snippet, c2pa_present, text_chunks, keyword_hits, aigc
Added:
  container_structure  container-level layout (segments / chunks / boxes with offsets)
  exif_full            full EXIF IFD dump (IFD0/ExifIFD/GPSIFD/InteropIFD/IFD1)
  c2pa_boxes           top-level JUMBF box list when C2PA container is found
"""
import json
import re
import struct
import subprocess
import sys
import zlib

# 中国《人工智能生成合成内容标识办法》TC260 AIGC 隐式标识常见形式
AIGC_LABEL_PATTERNS = [
    (r"TC260\s*[:=]\s*AIGC", "TC260:AIGC"),
    (r"tc260\.org\.cn/ns/AIGC", "xmp-namespace:tc260.org.cn/ns/AIGC"),
    (r"TC260[^<>\n]{0,120}Label[^0-9\n]{0,12}[1]", "TC260 Label:1"),
    (r"<[^>]*AIGC[^>]*>\s*1\s*<", "AIGC label value 1"),
    (r"AIGC\s*[:=]\s*1", "AIGC:1"),
    (r"ContentLabel\s*[:=]\s*[\"']?1[\"']?", "ContentLabel=1"),
]
AIGC_GENERIC = re.compile(r"(?:TC260|tc260\.org\.cn|AIGC)", re.I)

KEYWORDS = [
    "seedream", "doubao", "jimeng", "即梦", "字节", "bytedance",
    "stable-diffusion", "stable diffusion", "sdxl", "flux", "midjourney",
    "dall-e", "dalle", "openai", "gpt-image", "imagen", "gemini",
    "nano banana", "nanobanana", "kling", "可灵", "veo", "sora", "runway",
    "ideogram", "comfyui", "automatic1111", "diffusers",
    "aigc", "ai-generated", "ai generated", "synthetic", "generated",
    "c2pa", "jumbf", "contentauth", "content credentials",
    "trainedalgorithmicmedia", "digitalSourceType",
]

EXIF_TAGS = {
    # TIFF / baseline
    0x0100: "ImageWidth", 0x0101: "ImageLength", 0x0102: "BitsPerSample",
    0x0103: "Compression", 0x0106: "PhotometricInterpretation",
    0x010E: "ImageDescription", 0x010F: "Make", 0x0110: "Model",
    0x0111: "StripOffsets", 0x0112: "Orientation", 0x0115: "SamplesPerPixel",
    0x0116: "RowsPerStrip", 0x0117: "StripByteCounts",
    0x011A: "XResolution", 0x011B: "YResolution", 0x011C: "PlanarConfiguration",
    0x0128: "ResolutionUnit", 0x012D: "TransferFunction",
    0x0131: "Software", 0x0132: "DateTime", 0x013B: "Artist",
    0x013E: "WhitePoint", 0x013F: "PrimaryChromaticities",
    0x0201: "JPEGInterchangeFormat", 0x0202: "JPEGInterchangeFormatLength",
    0x0211: "YCbCrCoefficients", 0x0212: "YCbCrSubSampling",
    0x0213: "YCbCrPositioning", 0x0214: "ReferenceBlackWhite",
    0x02BC: "ApplicationNotes", 0x8298: "Copyright",
    0x8769: "ExifIFD", 0x8825: "GPSIFD", 0xA005: "InteropIFD",
    # Exif
    0x829A: "ExposureTime", 0x829D: "FNumber", 0x8822: "ExposureProgram",
    0x8824: "SpectralSensitivity", 0x8827: "ISOSpeedRatings",
    0x8830: "SensitivityType", 0x8832: "RecommendedExposureIndex",
    0x9000: "ExifVersion", 0x9003: "DateTimeOriginal",
    0x9004: "CreateDate", 0x9010: "OffsetTime",
    0x9011: "OffsetTimeOriginal", 0x9012: "OffsetTimeDigitized",
    0x9101: "ComponentsConfiguration", 0x9102: "CompressedBitsPerPixel",
    0x9201: "ShutterSpeedValue", 0x9202: "ApertureValue",
    0x9203: "BrightnessValue", 0x9204: "ExposureBiasValue",
    0x9205: "MaxApertureValue", 0x9206: "SubjectDistance",
    0x9207: "MeteringMode", 0x9208: "LightSource", 0x9209: "Flash",
    0x920A: "FocalLength", 0x9214: "SubjectArea", 0x927C: "MakerNote",
    0x9286: "UserComment", 0x9290: "SubSecTime",
    0x9291: "SubSecTimeOriginal", 0x9292: "SubSecTimeDigitized",
    0xA000: "FlashpixVersion", 0xA001: "ColorSpace",
    0xA002: "PixelXDimension", 0xA003: "PixelYDimension",
    0xA004: "RelatedSoundFile", 0xA20B: "FlashEnergy",
    0xA20E: "FocalPlaneXResolution", 0xA20F: "FocalPlaneYResolution",
    0xA210: "FocalPlaneResolutionUnit", 0xA214: "SubjectLocation",
    0xA215: "ExposureIndex", 0xA217: "SensingMethod",
    0xA300: "FileSource", 0xA301: "SceneType", 0xA302: "CFAPattern",
    0xA401: "CustomRendered", 0xA402: "ExposureMode",
    0xA403: "WhiteBalance", 0xA404: "DigitalZoomRatio",
    0xA405: "FocalLengthIn35mmFilm", 0xA406: "SceneCaptureType",
    0xA407: "GainControl", 0xA408: "Contrast", 0xA409: "Saturation",
    0xA40A: "Sharpness", 0xA40C: "SubjectDistanceRange",
    0xA420: "ImageUniqueID", 0xA430: "CameraOwnerName",
    0xA431: "BodySerialNumber", 0xA432: "LensSpecification",
    0xA433: "LensMake", 0xA434: "LensModel", 0xA435: "LensSerialNumber",
    0xA460: "CompositeImage", 0xA461: "CompositeImageCount",
    0xA462: "CompositeImageExposureTimes",
}
INTEROP_TAGS = {
    0x0001: "InteroperabilityIndex", 0x0002: "InteroperabilityVersion",
    0x1000: "RelatedImageFileFormat", 0x1001: "RelatedImageWidth",
    0x1002: "RelatedImageLength",
}
GPS_TAGS = {
    0x0000: "GPSVersionID", 0x0001: "GPSLatitudeRef", 0x0002: "GPSLatitude",
    0x0003: "GPSLongitudeRef", 0x0004: "GPSLongitude", 0x0005: "GPSAltitudeRef",
    0x0006: "GPSAltitude", 0x0007: "GPSTimeStamp", 0x0008: "GPSSatellites",
    0x0009: "GPSStatus", 0x000A: "GPSMeasureMode", 0x000B: "GPSDOP",
    0x000C: "GPSSpeedRef", 0x000D: "GPSSpeed", 0x000E: "GPSTrackRef",
    0x000F: "GPSTrack", 0x0010: "GPSImgDirectionRef", 0x0011: "GPSImgDirection",
    0x0012: "GPSMapDatum", 0x001D: "GPSDateStamp",
}
TYPE_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8}
TYPE_NAMES = {1: "BYTE", 2: "ASCII", 3: "SHORT", 4: "LONG", 5: "RATIONAL",
              6: "SBYTE", 7: "UNDEFINED", 8: "SSHORT", 9: "SLONG",
              10: "SRATIONAL", 11: "FLOAT", 12: "DOUBLE"}

# 旧版 exif 摘要里优先展开的字段（保持和此前报告字段一致）
SUMMARY_FIELDS = {
    "ImageDescription", "Make", "Model", "Software", "DateTime", "Artist",
    "Copyright", "DateTimeOriginal", "CreateDate", "UserComment", "LensModel",
    "ExposureTime", "FNumber", "ISOSpeedRatings", "FocalLength", "Orientation",
    "XResolution", "YResolution", "ResolutionUnit", "PixelXDimension",
    "PixelYDimension", "ColorSpace", "ExifVersion", "ImageUniqueID",
    "BodySerialNumber", "LensMake", "OffsetTime", "OffsetTimeOriginal",
    "OffsetTimeDigitized", "ExposureProgram", "ExposureMode", "WhiteBalance",
    "FocalLengthIn35mmFilm", "Flash", "MeteringMode", "LightSource",
    "ExposureBiasValue", "ShutterSpeedValue", "ApertureValue",
    "MaxApertureValue", "SceneCaptureType", "SensingMethod",
}


def _decode_exif_value(fmt, typ, count, raw):
    """Decode one EXIF value into a JSON-friendly representation."""
    try:
        if typ == 2:
            return raw.split(b"\x00")[0].decode("utf-8", "replace")[:300]
        if typ in (1, 6, 7):
            if typ == 7 and count in (4, 8):
                s = raw.decode("ascii", "ignore")
                if s and all(32 <= ord(ch) < 127 for ch in s):
                    return s
            if typ == 7 and count > 32:
                return {"bytes": int(count), "hex_prefix": raw[:32].hex(),
                        "note": "binary data (not expanded)"}
            vals = list(raw[: min(len(raw), 64)])
            return vals[0] if (typ == 1 and isinstance(vals, list) and count == 1 and len(vals) == 1) else vals
        if typ == 3:
            vals = list(struct.unpack(fmt + str(count) + "H", raw[:2 * count]))
            return vals[0] if count == 1 else vals[:32]
        if typ in (4, 9):
            vals = list(struct.unpack(fmt + str(count) + "I", raw[:4 * count]))
            return vals[0] if count == 1 else vals[:32]
        if typ == 5:
            vals = struct.unpack(fmt + str(count) + "II", raw[:8 * count])
            pairs = [[vals[2 * i], vals[2 * i + 1]] for i in range(min(count, 8))]
            return " ".join(f"{a}/{b}" for a, b in pairs)
        if typ == 10:
            vals = struct.unpack(fmt + str(count) + "ii", raw[:8 * count])
            pairs = [[vals[2 * i], vals[2 * i + 1]] for i in range(min(count, 8))]
            return " ".join(f"{a}/{b}" for a, b in pairs)
        if typ == 8:
            vals = list(struct.unpack(fmt + str(count) + "h", raw[:2 * count]))
            return vals[0] if count == 1 else vals[:32]
        if typ == 11:
            vals = list(struct.unpack(fmt + str(count) + "f", raw[:4 * count]))
            return vals[0] if count == 1 else vals[:16]
        if typ == 12:
            vals = list(struct.unpack(fmt + str(count) + "d", raw[:8 * count]))
            return vals[0] if count == 1 else vals[:16]
        return raw[:64].hex()
    except Exception:
        return raw[:64].hex()


def _parse_tiff(tiff):
    """Parse the TIFF structure inside an Exif payload into {ifd: [entries]}."""
    if len(tiff) < 8:
        return None
    if tiff[:2] == b"II":
        endian = "<"
        bo = "little-endian (II)"
    elif tiff[:2] == b"MM":
        endian = ">"
        bo = "big-endian (MM)"
    else:
        return None
    try:
        ifd_off = struct.unpack(endian + "I", tiff[4:8])[0]
    except Exception:
        return None
    ifds = {}

    def walk(off, label, depth=0):
        if depth > 4 or off <= 0 or off + 2 > len(tiff) or label in ifds:
            return None
        try:
            count = struct.unpack(endian + "H", tiff[off:off + 2])[0]
        except Exception:
            return None
        entries = []
        pointers = {}
        p = off + 2
        for _ in range(min(count, 512)):
            if p + 12 > len(tiff):
                break
            tag, typ, cnt = struct.unpack(endian + "HHI", tiff[p:p + 8])
            field = tiff[p + 8:p + 12]
            size = TYPE_SIZE.get(typ, 1) * cnt
            if size <= 4:
                raw = field[:size]
            else:
                voff = struct.unpack(endian + "I", field)[0]
                raw = tiff[voff:voff + size] if voff + size <= len(tiff) else b""
            if label == "GPSIFD":
                table = GPS_TAGS
            elif label.startswith("Interop"):
                table = INTEROP_TAGS
            else:
                table = EXIF_TAGS
            name = table.get(tag, f"0x{tag:04X}")
            if tag in (0x8769, 0x8825, 0xA005) and typ == 4:
                pointers[tag] = struct.unpack(endian + "I", field)[0]
            entries.append({
                "id": f"0x{tag:04X}",
                "name": name,
                "type": TYPE_NAMES.get(typ, str(typ)),
                "count": int(cnt),
                "value": _decode_exif_value(endian, typ, cnt, raw),
            })
            p += 12
        nxt = struct.unpack(endian + "I", tiff[p:p + 4])[0] if p + 4 <= len(tiff) else 0
        ifds[label] = entries
        if 0x8769 in pointers:
            walk(pointers[0x8769], "ExifIFD", depth + 1)
        if 0x8825 in pointers:
            walk(pointers[0x8825], "GPSIFD", depth + 1)
        if 0xA005 in pointers:
            walk(pointers[0xA005], "InteropIFD", depth + 1)
        return nxt

    nxt = walk(ifd_off, "IFD0")
    if nxt:
        walk(nxt, "IFD1")
    return {"byte_order": bo, "ifds": ifds}


def _tiff_to_summary(full):
    """Flatten an _parse_tiff result into the legacy 'exif' summary dict."""
    out = {}
    if not full:
        return out
    for ifd, entries in full.get("ifds", {}).items():
        for e in entries:
            name = e["name"]
            if name.startswith("0x") or name in ("ExifIFD", "GPSIFD", "InteropIFD"):
                continue
            if name in SUMMARY_FIELDS:
                out[name] = e["value"]
    return out


def parse_exif(tiff_bytes):
    """Backward-compatible summary dict."""
    return _tiff_to_summary(_parse_tiff(tiff_bytes))


def _jumbf_top_boxes(blob):
    """List top-level JUMBF boxes: {type, size, offset}. Best-effort, never raises."""
    boxes = []
    i = 0
    n = len(blob)
    for _ in range(64):
        if i + 8 > n:
            break
        size = struct.unpack(">I", blob[i:i + 4])[0]
        typ = blob[i + 4:i + 8].decode("latin-1", "replace")
        if size == 1 and i + 16 <= n:
            size = struct.unpack(">Q", blob[i + 8:i + 16])[0]
            hdr = 16
        elif size == 0:
            size = n - i
            hdr = 8
        else:
            hdr = 8
        if size < hdr or i + size > n:
            boxes.append({"type": typ, "size": size, "offset": i, "error": "invalid/truncated"})
            break
        boxes.append({"type": typ, "size": int(size), "offset": i})
        i += size
    return boxes


def scan_keywords(text, where, hits):
    low = text.lower()
    for kw in KEYWORDS:
        if kw.lower() in low:
            hits.setdefault(kw, []).append(where)


def scan_aigc(text, where, aigc, window=160):
    """扫描 TC260 AIGC 标识；aigc = {"present": bool, "matches": [], "snippets": []}"""
    if not text:
        return
    for pat, label in AIGC_LABEL_PATTERNS:
        for m in re.finditer(pat, text, re.I):
            aigc["present"] = True
            entry = {"pattern": label, "where": where}
            if entry not in aigc["matches"]:
                aigc["matches"].append(entry)
            s, e = max(0, m.start() - 40), min(len(text), m.end() + 80)
            snip = re.sub(r"\s+", " ", text[s:e]).strip()
            if snip and all(snip != x["snippet"] for x in aigc["snippets"]):
                aigc["snippets"].append({"where": where, "snippet": snip[:window]})
    # 只命中 AIGC/TC260 泛词也记录下来（弱证据），交给报告判断，不直接标 present
    for m in AIGC_GENERIC.finditer(text):
        s, e = max(0, m.start() - 40), min(len(text), m.end() + 80)
        snip = re.sub(r"\s+", " ", text[s:e]).strip()
        key = {"where": where, "snippet": snip[:window]}
        if snip and key not in aigc["weak_mentions"]:
            aigc["weak_mentions"].append(key)


def _handle_xmp(info, xmp, where, hits, aigc):
    info["xmp_present"] = True
    if "xmp_snippet" not in info:
        info["xmp_snippet"] = xmp[:2000]
    scan_keywords(xmp, where, hits)
    scan_aigc(xmp, where, aigc)
    m = re.search(r"CreatorTool[^>]*>([^<]+)<", xmp)
    if m:
        info["xmp_creator_tool"] = m.group(1).strip()
    # 记录 XMP 里出现的自定义命名空间，便于看 TC260 等
    nss = re.findall(r'xmlns:([A-Za-z0-9_]+)="([^"]+)"', xmp)
    if nss:
        info.setdefault("xmp_namespaces", {})
        for prefix, uri in nss:
            if prefix not in ("x", "rdf", "xmp", "xmpMM", "dc", "photoshop", "stEvt", "stRef"):
                info["xmp_namespaces"][prefix] = uri[:120]


def _xml_snippet(text, limit=600):
    m = re.search(r"<x:xmpmeta[\s\S]*?</x:xmpmeta>", text)
    if m:
        return re.sub(r"\s+", " ", m.group(0))[:limit]
    return re.sub(r"\s+", " ", text)[:limit]


def jpeg_info(data, hits, aigc):
    info = {"format": "jpeg", "dimensions": None, "segments": [], "segments_detail": []}
    i = 2
    n = len(data)
    while i + 4 <= n:
        if data[i] != 0xFF:
            i += 1
            continue
        seg_off = i
        while i < n and data[i] == 0xFF:
            i += 1
        if i >= n:
            break
        marker = data[i]
        i += 1
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            continue
        if marker == 0xDA:  # SOS: entropy data follows
            info["segments"].append("SOS")
            info["segments_detail"].append({
                "marker": "SOS", "code": "0xFFDA", "offset": seg_off,
                "length": None, "kind": "scan-data",
            })
            break
        if i + 2 > n:
            break
        seglen = struct.unpack(">H", data[i:i + 2])[0]
        payload = data[i + 2:i + seglen]
        name = f"APP{marker - 0xE0}" if 0xE0 <= marker <= 0xEF else (
            "COM" if marker == 0xFE else f"0x{marker:02X}")
        detail = {"marker": name, "code": f"0xFF{marker:02X}", "offset": seg_off,
                  "length": int(seglen), "kind": "other"}
        if marker in (0xC0, 0xC1, 0xC2, 0xC3):
            if len(payload) >= 5:
                h, w = struct.unpack(">HH", payload[1:5])
                info["dimensions"] = [w, h]
            detail["kind"] = "SOF"
            info["segments"].append(name)
            info["segments_detail"].append(detail)
        elif 0xE0 <= marker <= 0xEF or marker == 0xFE:
            info["segments"].append(f"{name}:{len(payload)}")
            if payload.startswith(b"JFIF\x00"):
                detail["kind"] = "JFIF"
            elif payload.startswith(b"Exif\x00\x00"):
                detail["kind"] = "Exif"
                full = _parse_tiff(payload[6:])
                info["exif_full"] = full
                info["exif"] = _tiff_to_summary(full)
                scan_keywords(str(info["exif"]), "EXIF", hits)
                scan_aigc(str(info["exif"]), "EXIF", aigc)
            elif payload.startswith(b"http://ns.adobe.com/xap/1.0/\x00"):
                detail["kind"] = "XMP"
                xmp = payload.split(b"\x00", 1)[-1].decode("utf-8", "replace")
                _handle_xmp(info, xmp, "XMP", hits, aigc)
            elif payload.startswith(b"http://ns.adobe.com/xmp/extension/\x00"):
                detail["kind"] = "XMP-extension"
                xmp = payload.split(b"\x00", 1)[-1].decode("utf-8", "replace")
                _handle_xmp(info, xmp, "XMP-extension", hits, aigc)
            elif payload.startswith(b"ICC_PROFILE\x00"):
                detail["kind"] = "ICC"
            elif marker == 0xEB and (payload[:2] == b"JP" or payload[4:8] in (b"jumb", b"jumd")
                                     or b"jumb" in payload[:64]):
                detail["kind"] = "JUMBF/C2PA"
                info["c2pa_present"] = True
                blob = payload[2:] if payload[:2] == b"JP" else payload
                info["c2pa_boxes"] = _jumbf_top_boxes(blob)
                scan_keywords(payload.decode("latin-1", "replace")[:4000], "APP11/JUMBF", hits)
            elif marker == 0xED:
                detail["kind"] = "Photoshop/APP13"
                scan_keywords(payload.decode("utf-8", "replace")[:2000], "APP13", hits)
                scan_aigc(payload.decode("utf-8", "replace")[:4000], "APP13", aigc)
            elif marker == 0xFE:
                detail["kind"] = "COM"
                scan_keywords(payload.decode("utf-8", "replace")[:2000], "COM", hits)
                scan_aigc(payload.decode("utf-8", "replace")[:4000], "COM", aigc)
            else:
                detail["kind"] = "APP"
                scan_keywords(payload.decode("latin-1", "replace")[:2000], name, hits)
                scan_aigc(payload.decode("latin-1", "replace")[:4000], name + "/other", aigc)
            info["segments_detail"].append(detail)
        elif marker == 0xFE:
            detail["kind"] = "COM"
            scan_keywords(payload.decode("utf-8", "replace")[:2000], "COM", hits)
            scan_aigc(payload.decode("utf-8", "replace")[:4000], "COM", aigc)
            info["segments"].append("COM")
            info["segments_detail"].append(detail)
        else:
            # DQT / DHT / DRI 等普通段，记录结构但不扫内容
            if marker == 0xDB:
                detail["kind"] = "DQT"
            elif marker == 0xC4:
                detail["kind"] = "DHT"
            elif marker == 0xDD:
                detail["kind"] = "DRI"
            info["segments_detail"].append(detail)
        i += seglen
        if seglen <= 0:
            break
    return info


def _parse_itxt(body):
    kw, rest = body.split(b"\x00", 1) if b"\x00" in body else (body, b"")
    flag = rest[0] if len(rest) > 0 else 0
    method = rest[1] if len(rest) > 1 else 0
    rest = rest[2:]
    parts = rest.split(b"\x00", 2)
    if len(parts) >= 3:
        text = parts[2]
    elif len(parts) == 2:
        text = parts[1]
    else:
        text = rest
    if flag and method == 0:
        try:
            text = zlib.decompress(text)
        except Exception:
            pass
    return kw.decode("latin-1", "replace"), text.decode("utf-8", "replace")


def png_info(data, hits, aigc):
    info = {"format": "png", "dimensions": None, "chunks": [], "chunks_detail": []}
    i = 8
    n = len(data)
    while i + 8 <= n:
        length = struct.unpack(">I", data[i:i + 4])[0]
        ctype = data[i + 4:i + 8].decode("latin-1", "replace")
        body = data[i + 8:i + 8 + length]
        crc = struct.unpack(">I", data[i + 8 + length:i + 12 + length])[0] if i + 12 + length <= n else None
        info["chunks"].append(f"{ctype}:{length}")
        detail = {"type": ctype, "offset": i, "length": int(length),
                  "crc": f"0x{crc:08x}" if crc is not None else None}
        if ctype == "IHDR" and len(body) >= 8:
            w, h = struct.unpack(">II", body[:8])
            info["dimensions"] = [w, h]
            detail["keyword"] = None
        elif ctype in ("tEXt", "iTXt", "zTXt"):
            try:
                if ctype == "zTXt":
                    kw, rest = body.split(b"\x00", 1)
                    keyword = kw.decode("latin-1", "replace")
                    text = zlib.decompress(rest[1:]).decode("utf-8", "replace")
                elif ctype == "iTXt":
                    keyword, text = _parse_itxt(body)
                else:
                    kw, text = body.split(b"\x00", 1) if b"\x00" in body else (body, b"")
                    keyword = kw.decode("latin-1", "replace")
                    text = text.decode("utf-8", "replace")
                detail["keyword"] = keyword
                info.setdefault("text_chunks", []).append(
                    {"type": ctype, "keyword": keyword, "text": text[:800]})
                where = f"PNG-{ctype}"
                scan_keywords(text, where, hits)
                scan_aigc(text, where, aigc)
                if keyword == "XML:com.adobe.xmp" or "<x:xmpmeta" in text[:400]:
                    _handle_xmp(info, text, where, hits, aigc)
            except Exception:
                pass
        elif ctype == "eXIf":
            full = _parse_tiff(body)
            info["exif_full"] = full
            info["exif"] = _tiff_to_summary(full)
            scan_keywords(str(info["exif"]), "PNG-eXIf", hits)
            scan_aigc(str(info["exif"]), "PNG-eXIf", aigc)
        elif ctype == "caBX":
            detail["kind"] = "JUMBF/C2PA"
            info["c2pa_present"] = True
            info["c2pa_boxes"] = _jumbf_top_boxes(body)
            scan_keywords(body.decode("latin-1", "replace")[:4000], "PNG-caBX", hits)
            scan_aigc(body.decode("latin-1", "replace")[:4000], "PNG-caBX", aigc)
        info["chunks_detail"].append(detail)
        i += 12 + length
        if length > n:
            break
    return info


def webp_info(data, hits, aigc):
    info = {"format": "webp", "dimensions": None, "chunks": [], "chunks_detail": []}
    i = 12
    n = len(data)
    while i + 8 <= n:
        cid = data[i:i + 4].decode("latin-1", "replace")
        size = struct.unpack("<I", data[i + 4:i + 8])[0]
        body = data[i + 8:i + 8 + size]
        info["chunks"].append(f"{cid}:{size}")
        detail = {"type": cid, "offset": i, "size": int(size)}
        if cid == "EXIF":
            detail["kind"] = "Exif"
            raw = body[6:] if body.startswith(b"Exif\x00\x00") else body
            full = _parse_tiff(raw)
            info["exif_full"] = full
            info["exif"] = _tiff_to_summary(full)
            scan_keywords(str(info["exif"]), "WebP-EXIF", hits)
            scan_aigc(str(info["exif"]), "WebP-EXIF", aigc)
        elif cid == "XMP ":
            detail["kind"] = "XMP"
            xmp = body.decode("utf-8", "replace")
            _handle_xmp(info, xmp, "WebP-XMP", hits, aigc)
        elif cid == "C2PA":
            detail["kind"] = "JUMBF/C2PA"
            info["c2pa_present"] = True
            info["c2pa_boxes"] = _jumbf_top_boxes(body)
            scan_keywords(body.decode("latin-1", "replace")[:4000], "WebP-C2PA", hits)
        elif cid in ("VP8X", "VP8 ", "VP8L"):
            detail["kind"] = "image"
            if cid == "VP8X" and len(body) >= 10:
                w = 1 + int.from_bytes(body[4:7], "little")
                h = 1 + int.from_bytes(body[7:10], "little")
                info["dimensions"] = [w, h]
        info["chunks_detail"].append(detail)
        i += 8 + size + (size % 2)
    return info


def mp4_boxes_info(data, hits, aigc):
    """Minimal ISO BMFF (MP4/HEIF) top-level box listing."""
    info = {"format": "mp4/heif", "dimensions": None, "boxes": []}
    i = 0
    n = len(data)
    for _ in range(128):
        if i + 8 > n:
            break
        size = struct.unpack(">I", data[i:i + 4])[0]
        typ = data[i + 4:i + 8].decode("latin-1", "replace")
        hdr = 8
        if size == 1 and i + 16 <= n:
            size = struct.unpack(">Q", data[i + 8:i + 16])[0]
            hdr = 16
        elif size == 0:
            size = n - i
        if size < hdr or i + size > n:
            info["boxes"].append({"type": typ, "offset": i, "size": size, "error": "invalid"})
            break
        box = {"type": typ, "offset": i, "size": int(size)}
        if typ == "uuid":
            payload = data[i + hdr:i + min(size, hdr + 256)]
            box["uuid_c2pa"] = b"c2pa" in payload.lower()
            if box["uuid_c2pa"]:
                info["c2pa_present"] = True
        if typ == "meta":
            box["note"] = "metadata container (Exif/XMP may be here; nested items not parsed)"
        info["boxes"].append(box)
        i += size
    return info


def dimensions_via_platform(path):
    """Fallback dimension reader for formats the pure-Python parsers cannot handle.
    Order: Pillow -> macOS sips -> Windows PowerShell System.Drawing -> ImageMagick -> ffprobe."""
    try:
        from PIL import Image, ImageOps
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            return [int(im.size[0]), int(im.size[1])]
    except Exception:
        pass
    try:
        if sys.platform == "darwin":
            out = subprocess.run(
                ["sips", "-g", "pixelWidth", "-g", "pixelHeight", path],
                capture_output=True, text=True, timeout=10).stdout
            w = re.search(r"pixelWidth:\s*(\d+)", out)
            h = re.search(r"pixelHeight:\s*(\d+)", out)
            if w and h:
                return [int(w.group(1)), int(h.group(1))]
    except Exception:
        pass
    try:
        if sys.platform.startswith("win"):
            ps = ("Add-Type -AssemblyName System.Drawing; "
                  "$img=[System.Drawing.Image]::FromFile($args[0]); "
                  "Write-Output (\"{0} {1}\" -f $img.Width,$img.Height); $img.Dispose()")
            out = subprocess.run(["powershell", "-NoProfile", "-Command", ps, path],
                                 capture_output=True, text=True, timeout=15).stdout
            parts = out.strip().split()
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                return [int(parts[0]), int(parts[1])]
    except Exception:
        pass
    for cmd in (["magick", "identify", "-format", "%w %h", path],
                ["identify", "-format", "%w %h", path],
                ["ffprobe", "-v", "error", "-select_streams", "v:0",
                 "-show_entries", "stream=width,height", "-of", "csv=p=0", path]):
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=15).stdout
            parts = re.split(r"[ ,x]", out.strip())
            if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                return [int(parts[0]), int(parts[1])]
        except Exception:
            continue
    return None


def main():
    if len(sys.argv) < 2:
        print(json.dumps({"error": "usage: inspect_image.py <path>"}))
        return 1
    path = sys.argv[1]
    with open(path, "rb") as f:
        data = f.read()
    hits = {}
    aigc = {"present": False, "matches": [], "snippets": [], "weak_mentions": []}
    if data[:3] == b"\xff\xd8\xff":
        info = jpeg_info(data, hits, aigc)
        structure = info.pop("segments_detail", [])
    elif data[:8] == b"\x89PNG\r\n\x1a\n":
        info = png_info(data, hits, aigc)
        structure = info.pop("chunks_detail", [])
    elif data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        info = webp_info(data, hits, aigc)
        structure = info.pop("chunks_detail", [])
    elif len(data) >= 12 and data[4:8] == b"ftyp":
        info = mp4_boxes_info(data, hits, aigc)
        structure = info.pop("boxes", [])
    else:
        info = {"format": "unknown"}
        structure = []
    # dimension fallback (Pillow / sips / PowerShell / ImageMagick / ffprobe)
    if not info.get("dimensions"):
        dims = dimensions_via_platform(path)
        if dims:
            info["dimensions"] = dims
    # raw-file keyword scan (ASCII/UTF-8)
    try:
        raw_text = data.decode("latin-1", "replace")
        for kw in KEYWORDS:
            if kw in ("gemini", "generated", "synthetic", "byte"):
                continue
            if kw.lower() in raw_text.lower():
                hits.setdefault(kw, []).append("raw-bytes")
    except Exception:
        pass
    # TC260 / AIGC 标识全文扫描（JPEG/PNG 容器段的解析之外，补一次原始字节兜底）
    scan_aigc(data.decode("latin-1", "replace"), "raw-bytes", aigc)
    result = {
        "path": path,
        "size_bytes": len(data),
        "format": info.get("format"),
        "dimensions": info.get("dimensions"),
        "container_structure": structure,
        "exif": info.get("exif", {}),
        "exif_full": info.get("exif_full"),
        "xmp_present": info.get("xmp_present", False),
        "xmp_creator_tool": info.get("xmp_creator_tool"),
        "xmp_snippet": info.get("xmp_snippet"),
        "xmp_namespaces": info.get("xmp_namespaces"),
        "c2pa_present": info.get("c2pa_present", False),
        "c2pa_boxes": info.get("c2pa_boxes"),
        "text_chunks": info.get("text_chunks", []),
        "keyword_hits": {k: sorted(set(v)) for k, v in hits.items()},
        "aigc": aigc,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
