"""Minimal standard-library PNG plotter for the toy demo (synthetic data).

Only used when matplotlib is not installed. It draws grayscale line and marker
plots with axes, ticks, labels and a legend using a 5x7 bitmap font, and
writes an 8-bit grayscale PNG with zlib. Text is drawn in capitals.
"""
import math
import struct
import zlib

# 5x7 glyphs, 7 rows of 5 bits each (leftmost pixel is the high bit), as hex.
_HEX = {
    "0": "0E11131519110E", "1": "040C040404040E", "2": "0E11010204081F",
    "3": "1F02040201110E", "4": "02060A121F0202", "5": "1F101E0101110E",
    "6": "0608101E11110E", "7": "1F010204080808", "8": "0E11110E11110E",
    "9": "0E11110F01020C", "A": "0E11111F111111", "B": "1E11111E11111E",
    "C": "0E11101010110E", "D": "1C12111111121C", "E": "1F10101E10101F",
    "F": "1F10101E101010", "G": "0E11101711110F", "H": "1111111F111111",
    "I": "0E04040404040E", "J": "0702020202120C", "K": "11121418141211",
    "L": "1010101010101F", "M": "111B1515111111", "N": "11111915131111",
    "O": "0E11111111110E", "P": "1E11111E101010", "Q": "0E11111115120D",
    "R": "1E11111E141211", "S": "0F10100E01011E", "T": "1F040404040404",
    "U": "1111111111110E", "V": "11111111110A04", "W": "1111111515150A",
    "X": "11110A040A1111", "Y": "11110A04040404", "Z": "1F01020408101F",
    " ": "00000000000000", ".": "00000000000C0C", ",": "000000000C0408",
    "-": "0000001F000000", "(": "02040808080402", ")": "08040202020408",
    "/": "01010204081010", "=": "00001F001F0000", "+": "0004041F040400",
    "*": "0004150E150400", ":": "000C0C000C0C00", "<": "02040810080402",
    ">": "08040201020408",
}
_FONT = {k: [int(v[i:i + 2], 16) for i in range(0, 14, 2)] for k, v in _HEX.items()}


class Canvas:
    """Grayscale pixel buffer (0 black, 255 white)."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.px = bytearray(b"\xff" * (w * h))

    def dot(self, x, y, v=0):
        x, y = int(round(x)), int(round(y))
        if 0 <= x < self.w and 0 <= y < self.h:
            self.px[y * self.w + x] = v

    def fill(self, x0, y0, x1, y1, v=255):
        for y in range(int(y0), int(y1) + 1):
            for x in range(int(x0), int(x1) + 1):
                self.dot(x, y, v)

    def line(self, x0, y0, x1, y1, v=0, dash=0, phase=0):
        """Bresenham line. Returns the dash phase so polylines stay dashed."""
        lim = lambda t, m: max(-10, min(m + 10, int(round(t))))
        x0, x1 = lim(x0, self.w), lim(x1, self.w)
        y0, y1 = lim(y0, self.h), lim(y1, self.h)
        dx, dy = abs(x1 - x0), -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err, n = dx + dy, phase
        while True:
            if not dash or (n // dash) % 2 == 0:
                self.dot(x0, y0, v)
            n += 1
            if x0 == x1 and y0 == y1:
                return n
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x0 += sx
            if e2 <= dx:
                err += dx
                y0 += sy

    def text(self, x, y, s, scale=1, v=0, align="left", vertical=False):
        """Draw text. Vertical text reads bottom to top, centred on y."""
        s = str(s).upper()
        width = 6 * scale * len(s)
        off = {"center": -width // 2, "right": -width}.get(align, 0)
        for i, ch in enumerate(s):
            rows = _FONT.get(ch)
            if rows is None:
                continue
            for r, bits in enumerate(rows):
                for c in range(5):
                    if not bits & (1 << (4 - c)):
                        continue
                    for dy in range(scale):
                        for dx in range(scale):
                            u = off + i * 6 * scale + c * scale + dx
                            q = r * scale + dy
                            if vertical:
                                self.dot(x + q, y - u, v)
                            else:
                                self.dot(x + u, y + q, v)

    def save(self, path, dpi=120):
        raw = bytearray()
        for y in range(self.h):
            raw.append(0)
            raw += self.px[y * self.w:(y + 1) * self.w]

        def chunk(tag, data):
            crc = zlib.crc32(tag + data) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

        ppm = int(round(dpi / 0.0254))
        png = (b"\x89PNG\r\n\x1a\n"
               + chunk(b"IHDR", struct.pack(">IIBBBBB", self.w, self.h, 8, 0, 0, 0, 0))
               + chunk(b"pHYs", struct.pack(">IIB", ppm, ppm, 1))
               + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
               + chunk(b"IEND", b""))
        with open(path, "wb") as fh:
            fh.write(png)


def _ok(v, log):
    return isinstance(v, (int, float)) and math.isfinite(v) and (v > 0 or not log)


def _span(vals):
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-12:
        lo, hi = lo - 0.5, hi + 0.5
    pad = 0.04 * (hi - lo)
    return lo - pad, hi + pad


def _fmt(v):
    if abs(v) < 1e-12:
        return "0"
    if abs(v) >= 1e4 or abs(v) < 1e-2:
        return "%.0E" % v
    return ("%.2f" % v).rstrip("0").rstrip(".")


def _ticks(lo, hi, log):
    """Tick positions (in plotted units) and labels."""
    if log:
        k0, k1 = int(math.ceil(lo)), int(math.floor(hi))
        stride = max(1, int(math.ceil((k1 - k0 + 1) / 6.0)))
        return [(float(k), "1E%d" % k) for k in range(k0, k1 + 1, stride)]
    raw = (hi - lo) / 5.0
    mag = 10.0 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 5, 10) if m * mag >= raw)
    out, v = [], math.ceil(lo / step) * step
    while v <= hi + 1e-9:
        out.append((v, _fmt(v)))
        v += step
    return out


def _marker(cv, x, y, kind, v):
    r = 3
    if kind == "s":
        pts = [(x - r, y - r), (x + r, y - r), (x + r, y + r), (x - r, y + r)]
    elif kind == "^":
        pts = [(x, y - r - 1), (x + r + 1, y + r), (x - r - 1, y + r)]
    elif kind == "D":
        pts = [(x, y - r - 1), (x + r + 1, y), (x, y + r + 1), (x - r - 1, y)]
    else:
        pts = [(x + r * math.cos(t * math.pi / 6), y + r * math.sin(t * math.pi / 6))
               for t in range(12)]
    for a, b in zip(pts, pts[1:] + pts[:1]):
        cv.line(a[0], a[1], b[0], b[1], v)


def _panel(cv, box, p):
    """Draw one panel (same spec format as the matplotlib path)."""
    L, T, R, B = box
    xlog, ylog = bool(p.get("xlog")), bool(p.get("ylog"))
    fx = math.log10 if xlog else float
    fy = math.log10 if ylog else float
    pts = [(fx(a), fy(b)) for s in p["series"] for a, b in zip(s["x"], s["y"])
           if _ok(a, xlog) and _ok(b, ylog)]
    if not pts:
        return
    xlo, xhi = _span([q[0] for q in pts])
    if "ylim" in p:
        ylo, yhi = fy(p["ylim"][0]), fy(p["ylim"][1])
    else:
        ylo, yhi = _span([q[1] for q in pts] + [fy(h) for h in p.get("hlines", []) if _ok(h, ylog)])
    X = lambda t: L + (t - xlo) / (xhi - xlo) * (R - L)
    Y = lambda t: B - (t - ylo) / (yhi - ylo) * (B - T)
    for a, b, c, d in ((L, T, R, T), (R, T, R, B), (R, B, L, B), (L, B, L, T)):
        cv.line(a, b, c, d)
    for t, lab in _ticks(xlo, xhi, xlog):
        cv.line(X(t), B, X(t), B + 4)
        cv.text(X(t), B + 8, lab, align="center")
    for t, lab in _ticks(ylo, yhi, ylog):
        cv.line(L - 4, Y(t), L, Y(t))
        cv.text(L - 7, Y(t) - 3, lab, align="right")
    for h in p.get("hlines", []):
        if _ok(h, ylog):
            cv.line(L, Y(fy(h)), R, Y(fy(h)), 150, 2)
    for s in p["series"]:
        v = int(255 * s.get("gray", 0.0))
        q = [(X(fx(a)), Y(fy(b))) for a, b in zip(s["x"], s["y"]) if _ok(a, xlog) and _ok(b, ylog)]
        kind = s.get("kind", "line")
        if kind in ("line", "both"):
            dash, ph = (4 if s.get("dash") else 0), 0
            for (x0, y0), (x1, y1) in zip(q, q[1:]):
                ph = cv.line(x0, y0, x1, y1, v, dash, ph)
                if s.get("lw", 1.0) > 1.5:
                    cv.line(x0, y0 + 1, x1, y1 + 1, v, dash, ph)
        if kind in ("markers", "both"):
            for x0, y0 in q:
                _marker(cv, x0, y0, s.get("marker", "o"), v)
    items = [s for s in p["series"] if s.get("label")]
    if items:
        lw = 36 + 6 * max(len(s["label"]) for s in items)
        lh = 12 * len(items) + 6
        loc = p.get("legend_loc", "upper left")
        lx = L + 6 if "left" in loc else R - 6 - lw
        ly = T + 6 if "upper" in loc else B - 6 - lh
        cv.fill(lx, ly, lx + lw, ly + lh, 255)
        for a, b, c, d in ((lx, ly, lx + lw, ly), (lx + lw, ly, lx + lw, ly + lh),
                           (lx + lw, ly + lh, lx, ly + lh), (lx, ly + lh, lx, ly)):
            cv.line(a, b, c, d, 120)
        for j, s in enumerate(items):
            yy, v = ly + 9 + 12 * j, int(255 * s.get("gray", 0.0))
            if s.get("kind", "line") in ("line", "both"):
                cv.line(lx + 5, yy, lx + 25, yy, v, 4 if s.get("dash") else 0)
            if s.get("kind") in ("markers", "both"):
                _marker(cv, lx + 15, yy, s.get("marker", "o"), v)
            cv.text(lx + 31, yy - 3, s["label"])
    cv.text((L + R) // 2, T - 14, p.get("title", ""), align="center")
    cv.text((L + R) // 2, B + 22, p.get("xlabel", ""), align="center")
    cv.text(L - 52, (T + B) // 2, p.get("ylabel", ""), align="center", vertical=True)


def draw_figure(spec, path, w=900, h=540):
    """Render all panels side by side and save a grayscale PNG."""
    cv = Canvas(w, h)
    title = spec.get("title", "")
    scale = 2 if 12 * len(title) <= w - 20 else 1
    cv.text(w // 2, 12, title, scale=scale, align="center")
    n = len(spec["panels"])
    pw = w // n
    for i, p in enumerate(spec["panels"]):
        _panel(cv, (i * pw + 75, 62, (i + 1) * pw - 20, h - 70), p)
    cv.save(path)
