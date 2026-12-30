"""Minimal PDF canvas: the subset of the reportlab API that render.py actually uses, stdlib only."""
import base64, os, zlib, math, struct, time, hashlib
from functools import lru_cache
from io import BytesIO
import numpy as np
from .ttf import TTF, subset

_KAPPA = 0.5522847498307936


def _utf16(code):
    if code < 0x10000:
        return (code,)
    code -= 0x10000
    return (0xD800 + (code >> 10), 0xDC00 + (code & 0x3FF))


def fmt(v):
    """A number as PDF, PostScript, and SVG write it: an integer bare, else to four decimals without trailing zeros."""
    if v == int(v):
        return str(int(v))
    return ('%.4f' % v).rstrip('0').rstrip('.')


def _mul(n, m):
    """n applied first, then m."""
    return (n[0]*m[0] + n[1]*m[2], n[0]*m[1] + n[1]*m[3], n[2]*m[0] + n[3]*m[2],
            n[2]*m[1] + n[3]*m[3], n[4]*m[0] + n[5]*m[2] + m[4], n[4]*m[1] + n[5]*m[3] + m[5])


def _inv(m):
    a, b, c, d, e, f = m
    det = a * d - b * c or 1e-12
    return (d/det, -b/det, -c/det, a/det, (c*f - d*e)/det, (b*e - a*f)/det)


def norm_stops(stops):
    """Sort gradient stops and clamp-pad them to span [0, 1], which is what SVG renders."""
    stops = sorted(((float(o), tuple(c) if len(c) == 4 else tuple(c) + (1.0,)) for o, c in stops), key = lambda s: s[0])
    if not stops: return [(0.0, (0.0, 0.0, 0.0, 0.0)), (1.0, (0.0, 0.0, 0.0, 0.0))]
    if stops[0][0] > 0: stops = [(0.0, stops[0][1])] + stops
    if stops[-1][0] < 1: stops = stops + [(1.0, stops[-1][1])]
    return stops


def _stop_function(out, stops, channels):
    """PDF function interpolating the given color channels of `stops` across [0, 1]."""
    vals = ['%s' % ' '.join(fmt(c[i]) for i in channels) for _, c in stops]
    if len(stops) < 2:
        return out.add(('<< /FunctionType 2 /Domain [0 1] /C0 [%s] /C1 [%s] /N 1 >>' % (vals[0], vals[0])).encode())
    fns = [out.add(('<< /FunctionType 2 /Domain [0 1] /C0 [%s] /C1 [%s] /N 1 >>' % (vals[i], vals[i + 1])).encode())
           for i in range(len(stops) - 1)]
    bounds, prev = [], 0.0
    for o, _ in stops[1:-1]:
        prev = max(o, prev + 1e-6)  # /Bounds must be strictly increasing
        bounds.append(prev)
    return out.add(('<< /FunctionType 3 /Domain [0 1] /Functions [%s] /Bounds [%s] /Encode [%s] >>'
                    % (' '.join('%d 0 R' % f for f in fns), ' '.join(fmt(b) for b in bounds),
                       ' '.join(['0 1'] * len(fns)))).encode())


def _kerned_run(ttf, text):
    """Glyph string as a TJ array; a positive TJ number shifts left, so kerns are negated."""
    gids = [ttf.gid(ch) for ch in text]
    parts, chunk = [], []
    for i, g in enumerate(gids):
        chunk.append('%04X' % g)
        k = ttf.kern(g, gids[i + 1]) if i + 1 < len(gids) else 0
        if k:
            parts.append('<%s>' % ''.join(chunk))
            parts.append(fmt(-k * 1000.0 / ttf.units_per_em))
            chunk = []
    if chunk:
        parts.append('<%s>' % ''.join(chunk))
    return '[%s]' % ' '.join(parts)


def _symbol_unit(ops):
    """The median size of the filled and stroked shapes, the symbols of a drawing, which the effects scale with."""
    sizes = []
    for op in ops:
        if op['kind'] != 'path' or not (op['fill'] and op['stroke']):
            continue
        xs = [seg[i] for seg in op['path'] for i in range(1, len(seg), 2)]
        ys = [seg[i] for seg in op['path'] for i in range(2, len(seg), 2)]
        if xs:
            sizes.append(max(max(xs) - min(xs), max(ys) - min(ys)))
    return sorted(sizes)[len(sizes) // 2] if sizes else 50.0


def shadow_params(ops, shadow):
    """Turn `shadow=True` into a spec, scaling offset and blur to the typical symbol size.

    Offsets and blur are in points, so the result is resolution independent. Positive dy is
    downwards: the key light sits above and slightly left, as illustration convention expects.
    """
    if not shadow:
        return None
    spec = dict(shadow) if isinstance(shadow, dict) else {}
    unit = _symbol_unit(ops)
    spec.setdefault('dx', 0.03 * unit)
    spec.setdefault('dy', 0.05 * unit)
    spec.setdefault('blur', 0.07 * unit)
    spec.setdefault('alpha', 0.38)
    spec.setdefault('color', (0.0, 0.0, 0.0))
    return spec


def sticker_params(ops, sticker):
    """Turn `sticker=True` into a die-cut spec: how far the cut line sits outside the ink, in points.

    `edge` adds a second, wider band underneath in `edge_color`, i.e. the thin keyline printed
    around a real die-cut sticker; `shadow` lets the cut silhouette cast the drop shadow itself.
    """
    if not sticker:
        return None
    spec = dict(sticker) if isinstance(sticker, dict) else {}
    unit = _symbol_unit(ops)
    spec.setdefault('width', 0.18 * unit)
    spec.setdefault('color', (1.0, 1.0, 1.0))
    spec.setdefault('edge', 0.0)
    spec.setdefault('edge_color', (0.110, 0.098, 0.090))
    spec.setdefault('shadow', True)
    return spec


def _grad_index(shadings, grad, bbox, alpha):
    key = (grad, bbox, round(alpha, 4))
    if key not in shadings:
        shadings[key] = len(shadings)
    return shadings[key]


def _alpha_name(alphas, value, stroking):
    key = (round(value, 4), stroking)
    if key not in alphas:
        alphas[key] = 'GS%d' % len(alphas)
    return alphas[key]


def _esc(b):
    return b.replace(b'\\', b'\\\\').replace(b'(', b'\\(').replace(b')', b'\\)')


class _Registry:
    def __init__(self):
        """Registers fonts."""
        self.fonts = {}
    def registerFont(self, font):
        self.fonts[font.name] = font
    def registerFontFamily(self, family, normal=None, bold=None, italic=None, boldItalic=None):
        pass
    def stringWidth(self, text, fontname, size):
        font = self.fonts.get(fontname)
        return font.ttf.string_width(text, size) if font else 0.0


_FONT_DIRS = [os.path.join(os.environ.get('SystemRoot', 'C:\\Windows'), 'Fonts'),
              os.path.join(os.environ.get('LOCALAPPDATA', os.path.expanduser('~/AppData/Local')), 'Microsoft',
                           'Windows', 'Fonts'),
              '/Library/Fonts', '/System/Library/Fonts', os.path.expanduser('~/Library/Fonts'),
              '/usr/share/fonts', '/usr/local/share/fonts', os.path.expanduser('~/.fonts'),
              os.path.expanduser('~/.local/share/fonts')]


@lru_cache(maxsize = None)
def _installed_fonts():
    """Every font file of the platform's font directories by lowercase name, walked once for all the names tried."""
    found = {}
    for root in _FONT_DIRS:
        for base, _, files in os.walk(root):
            for name in files:
                found.setdefault(name.lower(), os.path.join(base, name))
    return found


class TTFont:
    def __init__(self, name, filename):
        """Font class."""
        self.name = name
        if not os.path.isfile(filename):  # bare filename: search the platform font directories, as reportlab does
            filename = _installed_fonts().get(filename.lower()) or filename
            if not os.path.isfile(filename):
                raise FileNotFoundError(filename)
        self.ttf = TTF(filename)


pdfmetrics = _Registry()
# Century Gothic's file names across platforms (the font search ignores case): regular, bold, italic, and bold italic
CENTURY_GOTHIC = [('GOTHIC.TTF', 'GOTHICB.TTF', 'GOTHICI.TTF', 'GOTHICBI.TTF'),
                  ('Century Gothic.ttf', 'Century Gothic Bold.ttf', 'Century Gothic Italic.ttf',
                   'Century Gothic Bold Italic.ttf'),
                  ('CenturyGothic.ttf', 'CenturyGothic-Bold.ttf', 'CenturyGothic-Italic.ttf',
                   'CenturyGothic-BoldItalic.ttf'),
                  ('CenturyGothic-Regular.ttf', 'CenturyGothic-Bold.ttf', 'CenturyGothic-Italic.ttf',
                   'CenturyGothic-BoldItalic.ttf'),
                  ('century_gothic.ttf', 'century_gothic_bold.ttf', 'century_gothic_italic.ttf',
                   'century_gothic_bold_italic.ttf'),
                  ('CenturyGothic.ttf', 'CenturyGothicBold.ttf', 'CenturyGothicItalic.ttf',
                   'CenturyGothicBoldItalic.ttf')]


def register_bundled_fonts():
    """The house family's name, registered once with its bold and its italics: Century Gothic wherever it is installed,
    else the bundled Pyranova, which has Century Gothic's metrics. GlycoDraw and viscose both call it, so that every
    text of a session is set in one family, whichever comes first, and italic comes only from that family (italic_of);
    a Century Gothic installed without its italics leans its upright faces instead."""
    for name in ('CenturyGothic', 'Pyranova'):
        if name + '-Bold' in pdfmetrics.fonts:
            return name
    for regular, bold, italic, bold_italic in CENTURY_GOTHIC:
        try:
            faces = TTFont('CenturyGothic', regular), TTFont('CenturyGothic-Bold', bold)
        except (OSError, LookupError, ValueError, struct.error):
            # This Century Gothic filename is absent or unreadable; try the next
            continue
        try:
            faces += TTFont('CenturyGothic-Italic', italic), TTFont('CenturyGothic-BoldItalic', bold_italic)
        except (OSError, LookupError, ValueError, struct.error):
            pass
        for face in faces:
            pdfmetrics.registerFont(face)
        return 'CenturyGothic'
    root = os.path.join(os.path.dirname(__file__), 'fonts')
    for name, file in (('Pyranova', 'Regular'), ('Pyranova-Bold', 'Bold'), ('Pyranova-Italic', 'Italic'),
                       ('Pyranova-BoldItalic', 'BoldItalic')):
        pdfmetrics.registerFont(TTFont(name, os.path.join(root, 'Pyranova-%s.ttf' % file)))
    return 'Pyranova'


def italic_of(name):
    """The italic face registered beside a regular or bold face ('X-Italic' for 'X', 'X-BoldItalic' for 'X-Bold'), or
    None, so that italic always comes from the family of the text around it."""
    face = name[:-5] + '-BoldItalic' if name.endswith('-Bold') else name + '-Italic'
    return face if face in pdfmetrics.fonts else None


class Path:
    def __init__(self):
        """A drawn path."""
        self.ops = []
    def moveTo(self, x, y):
        self.ops.append(('m', x, y))
    def lineTo(self, x, y):
        self.ops.append(('l', x, y))
    def curveTo(self, x1, y1, x2, y2, x3, y3):
        self.ops.append(('c', x1, y1, x2, y2, x3, y3))
    def close(self):
        self.ops.append(('h',))


_PDF_OP = {'m': '%s %s m', 'l': '%s %s l', 'c': '%s %s %s %s %s %s c', 'h': 'h'}


@lru_cache(maxsize = 64)
def _font_streams(ttf, kept):
    """A font's subset and ToUnicode map for a glyph set, deflated, and the length of the raw subset. Drawings keep
    using the same few glyph sets, and these streams were a third of the time a small PDF took."""
    raw = subset(ttf, kept)
    # Map only the glyphs the page uses; the whole cmap made up ~40% of a typical GlycoDraw PDF. A glyph of several
    # characters stands for its first one outside the private use area: Century Gothic draws the hyphen and the soft
    # hyphen with one glyph, and readers took the latter, so that no search for 'b1-4' found it
    used, chars = set(kept), {}
    for ch, g in sorted(ttf.cmap.items(), key = lambda v: (0xE000 <= v[0] < 0xF900, v[0])):
        if g in used:
            chars.setdefault(g, ch)
    pairs = sorted(chars.items())
    cmap = ('/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapName /A def /CMapType 2 def\n'
            '1 begincodespacerange <0000> <FFFF> endcodespacerange\n')
    for i in range(0, len(pairs), 100):
        chunk = pairs[i:i+100]
        cmap += '%d beginbfchar\n' % len(chunk)
        cmap += ''.join('<%04X> <%s>\n' % (g, ''.join('%04X' % s for s in _utf16(ch))) for g, ch in chunk)
        cmap += 'endbfchar\n'
    cmap += 'endcmap CMapName currentdict /CMap defineresource pop end end'
    return zlib.compress(raw, 9), len(raw), zlib.compress(cmap.encode('latin-1'), 9)


class Canvas:
    def __init__(self, target, pagesize=(595.27, 841.89)):
        """Records a resolved display list; every op carries its own CTM and graphics state."""
        self.target = target
        self.width, self.height = pagesize
        self.ops = []
        self.info = {}
        self.used = {}
        self.glyphs = {}
        self.state = {'ctm': (1.0, 0.0, 0.0, 1.0, 0.0, 0.0), 'fill_rgb': (0.0, 0.0, 0.0), 'fill_alpha': 1.0,
                      'stroke_rgb': (0.0, 0.0, 0.0), 'stroke_alpha': 1.0, 'line_width': 1.0,
                      'cap': 0, 'join': 0, 'dash': None, 'clip': None, 'even_odd': False, 'fill_grad': None}
        self.stack = []
        self._font = None
        self._size = 0
        self.shadow = None
        self.sticker = None
        # For print: `cmyk` turns an (N, 3) array of RGB in [0, 1] into an (N, 4) array of CMYK, which every color of
        # the PDF then goes through, and `pdfx`, a dict of the output intent's ICC `profile` bytes, its registered
        # `condition` and `info`, and optionally `title` and `date` (seconds since the epoch), makes the PDF a PDF/X-4
        self.cmyk = None
        self.pdfx = None
        # Files that travel inside the PDF, each a dict of its `name`, its `data` bytes, optionally those bytes already
        # deflated by zlib as `packed`, its `mime` type, a `description`, and its `relationship` to the page (PDF 2.0's
        # AFRelationship: Source, Data, Alternative, Supplement, or Unspecified); readers list them as attachments
        self.attachments = []
        # What the page shows, in words, for readers who cannot see it, and its language as a BCP 47 tag such as 'en-US'
        # (see setAlt)
        self.alt = None
        self.lang = None

    # --- state ---
    def saveState(self):
        self.stack.append(dict(self.state))
    def restoreState(self):
        if self.stack: self.state = self.stack.pop()
    def setFillColorRGB(self, r, g, b, alpha=None):
        self.state['fill_rgb'] = (r, g, b)
        if alpha is not None: self.state['fill_alpha'] = alpha
    def setFillGradient(self, kind, coords, stops):
        """Gradient fill in the current user space; supersedes the flat fill until reset.

        kind is 'radial' with coords (cx, cy, r), or 'linear' with coords (x1, y1, x2, y2).
        """
        self.state['fill_grad'] = (kind, tuple(float(v) for v in coords), tuple(norm_stops(stops)))
    def setStrokeColorRGB(self, r, g, b, alpha=None):
        self.state['stroke_rgb'] = (r, g, b)
        if alpha is not None: self.state['stroke_alpha'] = alpha
    def setLineWidth(self, w):
        self.state['line_width'] = w
    def setLineCap(self, mode):
        self.state['cap'] = mode
    def setLineJoin(self, mode):
        self.state['join'] = mode
    def setDash(self, pattern=None, phase=0):
        self.state['dash'] = ([float(v) for v in pattern], float(phase)) if pattern else None
    # --- transforms ---
    def transform(self, a, b, c, d, e, f):
        self.state['ctm'] = _mul((a, b, c, d, e, f), self.state['ctm'])
    def translate(self, dx, dy):
        self.transform(1, 0, 0, 1, dx, dy)
    def scale(self, sx, sy):
        self.transform(sx, 0, 0, sy, 0, 0)
    def rotate(self, deg):
        r = math.radians(deg)
        self.transform(math.cos(r), math.sin(r), -math.sin(r), math.cos(r), 0, 0)
    # --- geometry ---
    def beginPath(self):
        return Path()
    def drawPath(self, path, fill=0, stroke=1):
        if not path.ops: return
        op = dict(self.state)
        op.update(kind='path', path=list(path.ops), fill=bool(fill), stroke=bool(stroke))
        self.ops.append(op)
    def rect(self, x, y, width, height, fill=0, stroke=1):
        p = Path()
        p.moveTo(x, y)
        p.lineTo(x + width, y)
        p.lineTo(x + width, y + height)
        p.lineTo(x, y + height)
        p.close()
        self.drawPath(p, fill=fill, stroke=stroke)
    def circle(self, cx, cy, r, fill=0, stroke=1):
        self.ellipse(cx - r, cy - r, cx + r, cy + r, fill=fill, stroke=stroke)
    def ellipse(self, x1, y1, x2, y2, fill=0, stroke=1):
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        rx, ry = abs(x2 - x1) / 2.0, abs(y2 - y1) / 2.0
        ox, oy = rx * _KAPPA, ry * _KAPPA
        p = Path()
        p.moveTo(cx - rx, cy)
        p.curveTo(cx - rx, cy + oy, cx - ox, cy + ry, cx, cy + ry)
        p.curveTo(cx + ox, cy + ry, cx + rx, cy + oy, cx + rx, cy)
        p.curveTo(cx + rx, cy - oy, cx + ox, cy - ry, cx, cy - ry)
        p.curveTo(cx - ox, cy - ry, cx - rx, cy - oy, cx - rx, cy)
        p.close()
        self.drawPath(p, fill=fill, stroke=stroke)
    # --- text ---
    def setFont(self, name, size):
        self._font, self._size = pdfmetrics.fonts[name], size
        self.used[name] = self._font
    def drawString(self, x, y, text, charSpace=0):
        if not text or self._font is None: return
        self.glyphs.setdefault(self._font.name, set()).update(self._font.ttf.gid(ch) for ch in text)
        op = dict(self.state)
        op.update(kind='text', x=x, y=y, text=text, font=self._font.name, ttf=self._font.ttf,
                  size=self._size, char_space=charSpace)
        self.ops.append(op)

    def drawMarkers(self, path, xs, ys, fill=1, stroke=0):
        """One path, written around its own origin, painted with the current state at each (x, y). For PDF output only,
        where the path is stored once as a form, as matplotlib does: to_png and to_svg do not take this op."""
        if not path.ops: return
        op = dict(self.state)
        op.update(kind='markers', path=list(path.ops), xs=xs, ys=ys, fill=bool(fill), stroke=bool(stroke))
        self.ops.append(op)

    def drawStrokes(self, path, widths, alphas):
        """One path stroked in the current stroke color at each width with its alpha, from the bottom up, as a glow
        around a line. For raster output only, which blends them once: to_pdf and to_svg do not take this op."""
        if not path.ops: return
        op = dict(self.state)
        op.update(kind='strokes', path=list(path.ops), widths=list(widths), alphas=list(alphas), fill=False,
                  stroke=True)
        self.ops.append(op)

    def drawImage(self, png):
        """PNG bytes onto the unit square of the current user space, first row at the top, as PDF images go.

        Covers what matplotlib embeds for rasterized artists (colorbars, imshow): 8-bit, non-interlaced
        gray, gray+alpha, RGB or RGBA. Anything else is skipped rather than drawn wrong.
        """
        pos, idat, head = 8, [], None
        while png[:8] == b'\x89PNG\r\n\x1a\n' and pos + 8 <= len(png):
            n, tag = struct.unpack('>I4s', png[pos:pos + 8])
            if tag == b'IHDR':
                head = struct.unpack('>IIBBBBB', png[pos + 8:pos + 21])
            elif tag == b'IDAT':
                idat.append(png[pos + 8:pos + 8 + n])
            pos += 12 + n
        bpp = {0: 1, 2: 3, 4: 2, 6: 4}.get(head[3]) if head and head[2] == 8 and not head[6] else None
        if not bpp: return
        w, h = head[0], head[1]
        raw = np.frombuffer(zlib.decompress(b''.join(idat)), np.uint8)[:h * (w * bpp + 1)].reshape(h, -1)
        kinds, px = raw[:, 0], raw[:, 1:].reshape(h, w, bpp)
        # Average and Paeth, which Pillow and so matplotlib write, take each byte from its left, upper, and upper left
        # neighbors. A diagonal of the image costs about as much as 100 bytes one by one
        if np.count_nonzero(kinds > 2) * w * bpp < 100 * (h + w):
            px, above = px.copy(), np.zeros((w, bpp), np.uint8)
            for r, kind in enumerate(kinds.tolist()):
                # Up and None are whole-row operations, and Sub runs along each channel
                if kind == 1:
                    np.add.accumulate(px[r], axis = 0, out = px[r])
                elif kind == 2:
                    px[r] += above
                elif kind:
                    line, up = ([0] * bpp + v.ravel().tolist() for v in (px[r], above))
                    for i in range(bpp, len(line)):
                        a, b, c = line[i - bpp], up[i], up[i - bpp]
                        pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                        line[i] = line[i] + ((a + b) >> 1 if kind == 3 else a if pa <= pb and pa <= pc else
                                             b if pb <= pc else c) & 255
                    px[r] = np.reshape(line[bpp:], (w, bpp))
                above = px[r]
        else:
            # The pixels of one diagonal, row + column, need only the two diagonals before it, so they are undone at
            # once. Row r stands r + 2 places further on, which makes each diagonal a row of `lined`, whose first column
            # and the places left of each row are the zeros beyond the image
            lined, rows = np.zeros((h + w + 1, h + 1, bpp), np.int16), np.arange(h)[:, None]
            lined[rows + np.arange(w) + 2, rows + 1] = px
            for t in range(2, h + w + 1):
                r0, r1 = max(0, t - 1 - w), min(h, t - 1)
                a, b, c = lined[t - 1, r0 + 1:r1 + 1], lined[t - 1, r0:r1], lined[t - 2, r0:r1]
                pa, pb, pc = np.abs(b - c), np.abs(a - c), np.abs(a + b - 2 * c)
                paeth = np.where((pa <= pb) & (pa <= pc), a, np.where(pb <= pc, b, c))
                here = lined[t, r0 + 1:r1 + 1]
                here += np.choose(kinds[r0:r1, None], (0, a, b, (a + b) >> 1, paeth))
                here &= 255
            px = lined[rows + np.arange(w) + 2, rows + 1].astype(np.uint8)
        rgb = px[:, :, :3] if bpp > 2 else np.repeat(px[:, :, :1], 3, axis = 2)
        op = dict(self.state)
        op.update(kind = 'image', w = w, h = h, rgb = rgb.tobytes(),
                  alpha = px[:, :, -1].tobytes() if bpp in (2, 4) else None)
        self.ops.append(op)

    # --- metadata ---
    def setTitle(self, v):
        self.info['Title'] = v
    def setAuthor(self, v):
        self.info['Author'] = v
    def setSubject(self, v):
        self.info['Subject'] = v
    def setKeywords(self, v):
        self.info['Keywords'] = v
    def setAlt(self, text, lang = 'en-US'):
        """Alt text: the PDF becomes a tagged PDF whose page is one figure with `text` as its /Alt, in `lang`, as
        screen readers and accessibility checkers look for, a PDF/X also carries it as its XMP description, and the SVG
        holds it as its desc, with the title as its title, both named by the drawing's aria-labelledby."""
        self.alt, self.lang = text, lang

    # --- backends ---
    def _effects(self):
        """Resolved (shadow, sticker) specs; a die cut casts the shadow itself unless told otherwise."""
        sticker = sticker_params(self.ops, self.sticker)
        return shadow_params(self.ops, self.shadow or (sticker['shadow'] if sticker else False)), sticker

    def to_png(self, scale_x = 1.0, scale_y = 1.0, background = None, texts = ()):
        from . import raster
        shadow, sticker = self._effects()
        return raster.encode_png(
            raster.render(self.ops, self.width, self.height, scale_x, scale_y, background, shadow, sticker), texts,
            (72.0 * scale_x, 72.0 * scale_y))

    def to_svg(self):
        from .svgout import emit
        return emit(self.ops, self.width, self.height, *self._effects(), title = self.info.get('Title', '') if self.alt
                    else '', desc = self.alt or '')

    def to_eps(self, dpi = 300.0, title = '', creator = 'glycorender'):
        """The page as Encapsulated PostScript (EPSF-3.0, LanguageLevel 3) bytes: shapes, gradients as smooth
        shadings, and images as PostScript draws them, and text as text in its own TrueType font, a Type 42 subset of
        the glyphs it uses, set glyph by glyph where the PDF sets it. PostScript has no transparency, so whatever is
        translucent is flattened exactly: each region where such ops lie is drawn, with everything under them, as one
        image at `dpi`, as the rasterizer draws it, in their place in the stack, and everything else stays vector, so
        a page whose only translucency is a soft shadow under everything stays vector but for that. With `cmyk` set,
        every color goes through it, as in the PDF."""
        from . import raster
        shadow, sticker = self._effects()
        visible = []
        for op in self.ops:
            op = dict(op)
            if op['kind'] in ('path', 'markers', 'strokes'):
                op['fill'] = op['fill'] and (op['fill_alpha'] > 0 or bool(op.get('fill_grad')))
                op['stroke'] = op['stroke'] and op['stroke_alpha'] > 0
                if not (op['fill'] or op['stroke']):
                    continue
            elif op['fill_alpha'] <= 0 or op['kind'] == 'image' and op['alpha'] is not None and not any(op['alpha']):
                continue
            visible.append(op)
        def clear(op):
            if op['kind'] == 'image':
                return op['fill_alpha'] < 1 or op['alpha'] is not None and op['alpha'].count(255) < len(op['alpha'])
            if op['kind'] == 'text':
                return op['fill_alpha'] < 1
            grad = op.get('fill_grad')
            return op['kind'] == 'strokes' or op['fill'] and (op['fill_alpha'] < 1 or bool(grad) and any(
                c[3] < 1 for _, c in grad[2])) or op['stroke'] and op['stroke_alpha'] < 1
        # Regions of translucent ops, each the op's box on the page, past a stroke by as far as a miter reaches, within
        # its clips, merged where they meet, with the last such op each holds; with a shadow or a sticker, the page
        flat = set(range(len(visible))) if shadow or sticker else {i for i, op in enumerate(visible) if clear(op)}
        regions = [[0.0, 0.0, self.width, self.height, len(visible) - 1]] if (shadow or sticker) and visible else []
        for i in sorted(flat) if not regions else ():
            op, m = visible[i], visible[i]['ctm']
            if op['kind'] == 'image':
                pts = [(0, 0), (1, 0), (0, 1), (1, 1)]
            elif op['kind'] == 'text':
                run = op['ttf'].string_width(op['text'], op['size']) + op['char_space'] * len(op['text'])
                pts = [(op['x'], op['y'] - 0.4 * op['size']), (op['x'] + run, op['y'] + 1.2 * op['size'])]
            else:
                pts = [(seg[j], seg[j + 1]) for seg in op['path'] for j in range(1, len(seg), 2)]
                if op['kind'] == 'markers':
                    pts = [(x + px, y + py) for x, y in zip(op['xs'], op['ys']) for px, py in pts]
            grow = (max(op.get('widths') or [op['line_width']]) * 5 * math.sqrt(abs(m[0] * m[3] - m[1] * m[2]))
                    if op.get('stroke') else 0.0) + 1.0
            xs, ys = [m[0] * x + m[2] * y + m[4] for x, y in pts], [m[1] * x + m[3] * y + m[5] for x, y in pts]
            box = [min(xs) - grow, min(ys) - grow, max(xs) + grow, max(ys) + grow]
            for (bx, by, bw, bh), cm in op.get('clip') or ():
                cx = [cm[0] * x + cm[2] * y + cm[4] for x in (bx, bx + bw) for y in (by, by + bh)]
                cy = [cm[1] * x + cm[3] * y + cm[5] for x in (bx, bx + bw) for y in (by, by + bh)]
                box = [max(box[0], min(cx)), max(box[1], min(cy)), min(box[2], max(cx)), min(box[3], max(cy))]
            regions.append(box + [i])
        merged = True
        while merged:
            merged = False
            for a in range(len(regions)):
                for b in range(a + 1, len(regions)):
                    p, q = regions[a], regions[b]
                    if p[0] <= q[2] and q[0] <= p[2] and p[1] <= q[3] and q[1] <= p[3]:
                        regions[a] = [min(p[0], q[0]), min(p[1], q[1]), max(p[2], q[2]), max(p[3], q[3]),
                                      max(p[4], q[4])]
                        del regions[b]
                        merged = True
                        break
                if merged:
                    break
        s = dpi / 72.0
        paint = lambda rgb: ('%s %s %s setrgbcolor' % tuple(fmt(v) for v in rgb) if self.cmyk is None else
                             '%s %s %s %s setcmykcolor' % tuple(fmt(round(float(v), 4))
                                                                for v in self.cmyk(np.array([rgb], float))[0]))
        def image(px, w, h, n):
            # Rows from the top, deflated and in ASCII85, as PostScript's filters read them from the file itself, kept
            # apart from the deflated page around them (a tuple), as data deflated twice only grows
            data = base64.a85encode(zlib.compress(px, 6), wrapcol = 76).decode('ascii')
            space = {3: '/DeviceRGB', 4: '/DeviceCMYK'}[n]
            return ('%s setcolorspace << /ImageType 1 /Width %d /Height %d /BitsPerComponent 8 /Decode [%s] '
                    '/ImageMatrix [%d 0 0 %d 0 %d] /DataSource currentfile /ASCII85Decode filter /FlateDecode filter '
                    '>> image\n%s~>' % (space, w, h, ' '.join(['0 1'] * n), w, -h, h, data), )
        pictures = {}
        for x0, y0, x1, y1, last in regions:
            # On the output's pixel grid, within the page, everything up to the region's last translucent op drawn as
            # the rasterizer draws it, moved so that the region's corner is the origin
            x0, y0 = max(0.0, math.floor(x0 * s) / s), max(0.0, math.floor(y0 * s) / s)
            x1, y1 = min(self.width, math.ceil(x1 * s) / s), min(self.height, math.ceil(y1 * s) / s)
            if x1 <= x0 or y1 <= y0:
                continue
            shift = (1, 0, 0, 1, -x0, -y0)
            # Markers, which the rasterizer does not take, as a path each
            below = [v for op in visible[:last + 1] for v in (
                [dict(op, kind = 'path', ctm = _mul((1, 0, 0, 1, x, y), op['ctm'])) for x, y in zip(op['xs'], op['ys'])]
                if op['kind'] == 'markers' else [op])]
            moved = [dict(op, ctm = _mul(op['ctm'], shift), clip = op.get('clip') and tuple(
                (box, _mul(m, shift)) for box, m in op['clip'])) for op in below]
            px = raster.render(moved, x1 - x0, y1 - y0, s, s, (1.0, 1.0, 1.0), shadow, sticker)
            h, w = px.shape[:2]
            body, n = self._image_colors(np.ascontiguousarray(px[:, :, :3]).tobytes())
            pictures.setdefault(last, []).extend([
                'gsave %s %s translate %s %s scale' % (fmt(x0), fmt(y0), fmt(x1 - x0), fmt(y1 - y0)),
                image(body, w, h, n), 'grestore'])
        # Fonts of the text drawn as vector, each a Type 42 font over the subset of its glyphs, in encodings of 255
        # glyphs each, as a PostScript font shows one byte per glyph
        used = {}
        for i, op in enumerate(visible):
            if op['kind'] == 'text' and i not in flat:
                used.setdefault(op['font'], (op['ttf'], set()))[1].update(op['ttf'].gid(ch) for ch in op['text'])
        resources, codes = [], {}
        for k, (name, (ttf, gids)) in enumerate(used.items()):
            kept = sorted(g for g in gids if g < ttf.num_glyphs)
            raw = subset(ttf, kept)
            # The font as strings that end at tables or, in a large glyf, at glyphs, each with the extra byte that
            # PostScript interpreters before 2013 expect, as no string may pass 65,535 bytes
            count = struct.unpack('>H', raw[4:6])[0]
            entries = sorted((struct.unpack('>4sIII', raw[12 + 16 * t:28 + 16 * t]) for t in range(count)),
                             key = lambda e: e[2])
            cuts, at = [0, 12 + 16 * count], {e[0]: e for e in entries}
            for tag, _, offset, length in entries:
                if tag == b'glyf' and length > 65000:
                    lo = at[b'loca'][2]
                    starts = struct.unpack('>%dI' % (at[b'loca'][3] // 4), raw[lo:lo + at[b'loca'][3]])
                    base = prev = offset
                    for v in starts:
                        if offset + v - base > 65000:
                            cuts.append(prev)
                            base = prev
                        prev = offset + v
                cuts.append(offset + length + -length % 4)
            cuts = sorted(set(min(c, len(raw)) for c in cuts))
            sfnts = '\n'.join('<%s00>' % '\n'.join(raw[a:b].hex()[j:j + 72] for j in range(0, 2 * (b - a), 72))
                              for a, b in zip(cuts, cuts[1:]) if b > a)
            unit = ttf.units_per_em
            resources.append('/VCS%d [\n%s\n] def' % (k, sfnts))
            for part in range(0, len(kept), 255):
                chunk, label = kept[part:part + 255], 'VC%d_%d+%s' % (k, part // 255, name)
                for code, g in enumerate(chunk, 1):
                    codes[name, g] = (label, code)
                resources.append(
                    '%%%%BeginResource: font %s\n11 dict begin\n/FontName /%s def\n/FontType 42 def\n'
                    '/FontMatrix [1 0 0 1 0 0] def\n/FontBBox [%s] def\n/PaintType 0 def\n'
                    '/Encoding 256 array 0 1 255 {1 index exch /.notdef put} for\n%s\nreadonly def\n'
                    '/CharStrings %d dict dup begin /.notdef 0 def\n%s\nend readonly def\n/sfnts VCS%d def\n'
                    'FontName currentdict end definefont pop\n%%%%EndResource' % (
                        label, label, ' '.join(fmt(v / unit) for v in ttf.bbox),
                        '\n'.join('dup %d /g%d put' % (code, g) for code, g in enumerate(chunk, 1)), len(chunk) + 1,
                        '\n'.join('/g%d %d def' % (g, g) for g in chunk), k))
        # The page, op by op, each in its own graphics state, with its clips from the page's own user space
        # Paths in one-letter operators of the file's own dictionary, as the PDF's are, on lines of up to 200 characters
        verbs = {'m': '%s %s m', 'l': '%s %s l', 'c': '%s %s %s %s %s %s c', 'h': 'h'}
        body, procedures = [], {}
        for i, op in enumerate(visible):
            if i not in flat:
                out = ['gsave']
                for (bx, by, bw, bh), cm in op.get('clip') or ():
                    out.append('VCM setmatrix [%s] concat %s %s %s %s rectclip' % (
                        ' '.join(fmt(v) for v in cm), fmt(bx), fmt(by), fmt(bw), fmt(bh)))
                out.append('VCM setmatrix' + ('' if tuple(op['ctm']) == (1, 0, 0, 1, 0, 0) else
                                              ' [%s] concat' % ' '.join(fmt(v) for v in op['ctm'])))
                if op['kind'] == 'image':
                    px, n = self._image_colors(op['rgb'])
                    out.append(image(px, op['w'], op['h'], n))
                elif op['kind'] == 'text':
                    ttf, size = op['ttf'], op['size']
                    gids = [ttf.gid(ch) for ch in op['text']]
                    # Each glyph moves on by its advance, the spacing, and its kern with the next, as the PDF's TJ does
                    steps = [ttf.width(g) * size / 1000.0 + op['char_space'] + (
                        ttf.kern(g, gids[j + 1]) * size / ttf.units_per_em if j + 1 < len(gids) else 0.0)
                        for j, g in enumerate(gids)]
                    out.append(paint(op['fill_rgb']))
                    out.append('%s %s moveto' % (fmt(op['x']), fmt(op['y'])))
                    # Runs of glyphs of one encoding, each shown from where the last ended
                    runs = []
                    for j, g in enumerate(gids):
                        label = codes[op['font'], g][0]
                        if runs and runs[-1][0] == label:
                            runs[-1][1].append(j)
                        else:
                            runs.append((label, [j]))
                    for label, idx in runs:
                        out.append('/%s %s selectfont <%s> [%s] xshow' % (
                            label, fmt(size), ''.join('%02X' % codes[op['font'], gids[j]][1] for j in idx),
                            ' '.join(fmt(round(steps[j], 4)) for j in idx)))
                else:
                    eo = 'eo' if op.get('even_odd') else ''
                    lines, line = [], ''
                    for seg in op['path']:
                        word = verbs[seg[0]] % tuple(fmt(v) for v in seg[1:])
                        if line and len(line) + len(word) > 199:
                            lines.append(line)
                            line = ''
                        line = line + ' ' + word if line else word
                    shape = '\n'.join(lines + [line])
                    draw = []
                    grad = op.get('fill_grad') if op['fill'] else None
                    if grad:
                        # The shading painted through the shape as a clip, as in the PDF, its function inline
                        kind, geo, stops = grad
                        stops, space, channels = self._shade(stops)
                        vals = ['[%s]' % ' '.join(fmt(round(c[j], 4)) for j in channels) for _, c in stops]
                        piece = '<< /FunctionType 2 /Domain [0 1] /C0 %s /C1 %s /N 1 >>'
                        pieces = [piece % (vals[j], vals[j + 1]) for j in range(len(stops) - 1)] or [
                            piece % (vals[0], vals[0])]
                        bounds, prev = [], 0.0
                        for o, _ in stops[1:-1]:
                            prev = max(o, prev + 1e-6)
                            bounds.append(prev)
                        function = pieces[0] if len(pieces) == 1 else (
                            '<< /FunctionType 3 /Domain [0 1] /Functions [%s] /Bounds [%s] /Encode [%s] >>' % (
                                ' '.join(pieces), ' '.join(map(fmt, bounds)), ' '.join(['0 1'] * len(pieces))))
                        coords = ('%s %s 0 %s %s %s' % (fmt(geo[0]), fmt(geo[1]), fmt(geo[0]), fmt(geo[1]),
                                                         fmt(geo[2])) if kind == 'radial' else
                                  ' '.join(fmt(v) for v in geo))
                        draw.append('gsave newpath\n%s\n%sclip newpath << /ShadingType %d /ColorSpace /Device%s '
                                    '/Coords [%s] /Function %s /Extend [true true] >> shfill grestore' % (
                                        shape, eo, 3 if kind == 'radial' else 2, space, coords, function))
                    draw.append('newpath\n' + shape)
                    if op['fill'] and not grad:
                        draw.append(paint(op['fill_rgb']))
                        draw.append('gsave %sfill grestore' % eo if op['stroke'] else '%sfill' % eo)
                    if op['stroke']:
                        draw.append(paint(op['stroke_rgb']))
                        draw.append('%s setlinewidth %d setlinecap %d setlinejoin' % (
                            fmt(op['line_width']), op['cap'], op['join']))
                        draw.append('[%s] %s setdash' % (' '.join(fmt(v) for v in op['dash'][0]),
                                                         fmt(op['dash'][1])) if op['dash'] else '[] 0 setdash')
                        draw.append('stroke')
                    if op['kind'] == 'markers':
                        # A marker drawn once as a procedure, as the PDF stores it once as a form, and called at each
                        # point, its procedure defined where it is first used
                        text = 'gsave translate\n%s\ngrestore' % '\n'.join(draw)
                        if text not in procedures:
                            procedures[text] = 'VK%d' % len(procedures)
                            out.append('/%s {%s} bind def' % (procedures[text], text))
                        calls = ['%s %s %s' % (fmt(x), fmt(y), procedures[text]) for x, y in zip(op['xs'], op['ys'])]
                        out.extend(' '.join(calls[j:j + 8]) for j in range(0, len(calls), 8))
                    else:
                        out += ['gsave', *draw, 'grestore']
                out.append('grestore')
                body.extend(out)
            body.extend(pictures.get(i, ()))
        # The page in deflated runs, which PostScript runs through its own filters as it reads them, as a PDF's content
        # is a deflated stream, with each image's own stream between them
        page, run = [], []
        for item in body + [()]:
            if isinstance(item, str):
                run.append(item)
                continue
            if run:
                page += ['currentfile /ASCII85Decode filter /FlateDecode filter cvx exec',
                         base64.a85encode(zlib.compress('\n'.join(run).encode('latin-1'), 9), wrapcol = 76).decode(
                             'ascii') + '~>']
            run = []
            page += list(item)
        w, h = self.width, self.height
        # On one line, as whatever follows a line break in a comment is PostScript to run
        name = ' '.join(title.splitlines()).encode('latin-1', 'replace').decode('latin-1')
        name = name.replace('\\', '\\\\').replace('(', '\\(').replace(')', '\\)')
        head = ['%!PS-Adobe-3.0 EPSF-3.0', '%%%%BoundingBox: 0 0 %d %d' % (math.ceil(w - 1e-6), math.ceil(h - 1e-6)),
                '%%%%HiResBoundingBox: 0 0 %s %s' % (fmt(w), fmt(h)), '%%%%Creator: %s' % creator,
                '%%%%Title: (%s)' % name, '%%LanguageLevel: 3', '%%Pages: 1']
        fonts = ['font ' + r.split('\n')[0].split()[-1] for r in resources if r.startswith('%%BeginResource')]
        head += ['%%%%DocumentSuppliedResources: %s' % '\n%%+ '.join(fonts)] if fonts else []
        head += ['%%EndComments', '%%BeginProlog', '%%EndProlog', '%%BeginSetup', *resources, '%%EndSetup',
                 '%%Page: 1 1', 'save 8 dict begin /VCM matrix currentmatrix def',
                 '/m /moveto load def /l /lineto load def /c /curveto load def /h /closepath load def', *page,
                 'end restore showpage', '%%Trailer', '%%EOF']
        return ('\n'.join(head) + '\n').encode('latin-1')

    # --- PDF output ---
    def _path_bbox(self, path, grad):
        kind, coords = grad[0], grad[1]
        if kind == 'radial':
            cx, cy, r = coords
            xs, ys = [cx - r, cx + r], [cy - r, cy + r]
        else:
            xs, ys = [coords[0], coords[2]], [coords[1], coords[3]]
        for seg in path:
            for i in range(1, len(seg), 2):
                xs.append(seg[i])
                ys.append(seg[i + 1])
        return (min(xs), min(ys), max(xs), max(ys))
    def _paint(self, rgb, operator):
        """A color operator: RGB as `rg` or `RG`, or through `cmyk` as `k` or `K`."""
        if self.cmyk is None:
            return '%s %s %s %s' % (*(fmt(v) for v in rgb), operator)
        return '%s %s %s %s %s' % (*(fmt(round(float(v), 4)) for v in self.cmyk(np.array([rgb], float))[0]),
                                   'k' if operator == 'rg' else 'K')
    def _image_colors(self, px):
        """An image's RGB bytes as the output takes them, with their number of channels: as they are, or through `cmyk`,
        each color once, as a layer of marks or a heatmap holds few beside its many pixels."""
        if self.cmyk is None:
            return px, 3
        rgb = np.frombuffer(px, np.uint8).reshape(-1, 3)
        found, back = np.unique(rgb[:, 0].astype(np.int32) << 16 | rgb[:, 1].astype(np.int32) << 8 | rgb[:, 2],
                                return_inverse = True)
        cmyk = self.cmyk(np.stack([found >> 16, found >> 8 & 255, found & 255], 1) / 255.0)
        return (np.clip(cmyk, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)[back.ravel()].tobytes(), 4
    def _content(self, alphas, shadings, images, forms):
        buf = []
        for op in self.ops:
            buf.append('q')
            cur = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
            for box, ctm in op.get('clip') or ():
                buf.append('%s %s %s %s %s %s cm' % tuple(fmt(v) for v in _mul(ctm, _inv(cur))))
                buf.append('%s %s %s %s re W n' % tuple(fmt(v) for v in box))
                cur = ctm
            buf.append('%s %s %s %s %s %s cm' % tuple(fmt(v) for v in _mul(op['ctm'], _inv(cur))))
            if op['kind'] == 'path' or op['kind'] == 'markers':
                grad = op.get('fill_grad')
                path = [_PDF_OP[seg[0]] % tuple(fmt(v) for v in seg[1:]) if len(seg) > 1 else _PDF_OP[seg[0]]
                        for seg in op['path']]
                eo = '*' if op.get('even_odd') else ''
                if op['kind'] == 'markers':
                    # A form inherits the color, alpha, and line width set below; its box depends on that line width
                    paint = ('B' + eo) if (op['fill'] and op['stroke']) else ('f' + eo) if op['fill'] else 'S'
                    name = forms.setdefault((tuple(op['path']), paint, op['line_width'] if op['stroke'] else 0.0),
                                            'M%d' % len(forms))
                    path = ['q 1 0 0 1 %s %s cm /%s Do Q' % (fmt(x), fmt(y), name)
                            for x, y in zip(op['xs'], op['ys'])]
                if op['fill'] and grad:  # paint the shading through the shape used as a clip
                    idx = _grad_index(shadings, grad, self._path_bbox(op['path'], grad), op['fill_alpha'])
                    buf.append('q')
                    buf.extend(path)
                    buf.append('W%s n' % eo)
                    buf.append('/GSh%d gs /Sh%d sh Q' % (idx, idx))
                solid = op['fill'] and not grad
                if not (solid or op['stroke']):
                    buf.append('Q')
                    continue
                if solid:
                    buf.append('/%s gs' % _alpha_name(alphas, op['fill_alpha'], False))
                    buf.append(self._paint(op['fill_rgb'], 'rg'))
                if op['stroke']:
                    buf.append('/%s gs' % _alpha_name(alphas, op['stroke_alpha'], True))
                    buf.append(self._paint(op['stroke_rgb'], 'RG'))
                    buf.append('%s w %d J %d j' % (fmt(op['line_width']), op['cap'], op['join']))
                    if op['dash']:
                        buf.append('[%s] %s d' % (' '.join(fmt(v) for v in op['dash'][0]), fmt(op['dash'][1])))
                buf.extend(path)
                if op['kind'] == 'path':
                    buf.append(('B' + eo) if (solid and op['stroke']) else ('f' + eo) if solid else 'S')
            elif op['kind'] == 'image':
                buf.append('/%s gs /Im%d Do' % (_alpha_name(alphas, op['fill_alpha'], False), len(images)))
                images.append(op)
            else:
                buf.append('/%s gs' % _alpha_name(alphas, op['fill_alpha'], False))
                buf.append(self._paint(op['fill_rgb'], 'rg'))
                buf.append('BT /%s %s Tf %s Tc 1 0 0 1 %s %s Tm %s TJ ET'
                           % (op['font'], fmt(op['size']), fmt(op['char_space']), fmt(op['x']), fmt(op['y']),
                              _kerned_run(op['ttf'], op['text'])))
            buf.append('Q')
        return '\n'.join(buf)

    def _sticker_content(self, alphas, spec):
        """The die-cut layer: every shape re-emitted in flat color, fattened by a round stroke."""
        buf = []
        layers = [(spec['width'] + spec['edge'], spec['edge_color'])] if spec['edge'] > 0 else []
        for grow, color in layers + [(spec['width'], spec['color'])]:
            for op in self.ops:
                # Text and shapes have a silhouette to cut around; an image or a form of markers has none of its own
                if op['kind'] not in ('path', 'text') or op['kind'] == 'path' and not (op['fill'] or op['stroke']):
                    continue
                buf.append('q')
                cur = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
                for box, ctm in op.get('clip') or ():
                    buf.append('%s %s %s %s %s %s cm' % tuple(fmt(v) for v in _mul(ctm, _inv(cur))))
                    buf.append('%s %s %s %s re W n' % tuple(fmt(v) for v in box))
                    cur = ctm
                buf.append('%s %s %s %s %s %s cm' % tuple(fmt(v) for v in _mul(op['ctm'], _inv(cur))))
                buf.append('/%s gs /%s gs' % (_alpha_name(alphas, 1.0, False), _alpha_name(alphas, 1.0, True)))
                buf.append('%s %s' % (self._paint(color, 'rg'), self._paint(color, 'RG')))
                is_path = op['kind'] == 'path'
                buf.append('%s w 1 J 1 j' % fmt((op['line_width'] if is_path and op['stroke'] else 0.0) + 2 * grow))
                if is_path:
                    buf.extend(_PDF_OP[seg[0]] % tuple(fmt(v) for v in seg[1:]) if len(seg) > 1 else _PDF_OP[seg[0]]
                               for seg in op['path'])
                    buf.append(('B*' if op.get('even_odd') else 'B') if op['fill'] else 'S')
                else:
                    buf.append('BT /%s %s Tf %s Tc 2 Tr 1 0 0 1 %s %s Tm %s TJ ET'
                               % (op['font'], fmt(op['size']), fmt(op['char_space']), fmt(op['x']), fmt(op['y']),
                                  _kerned_run(op['ttf'], op['text'])))
                buf.append('Q')
        return '\n'.join(buf)
    def _shadow_object(self, out, spec, sticker):
        """Flat shadow color behind a grayscale soft mask; a blurred shadow cannot stay vector."""
        from . import raster
        w, h, rows = raster.shadow_alpha(self.ops, self.width, self.height, spec, sticker)
        packed = zlib.compress(rows, 9)
        smask = out.add(('<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /DeviceGray '
                         '/BitsPerComponent 8 /Filter /FlateDecode /DecodeParms << /Predictor 15 /Columns %d >> '
                         '/Length %d >>\nstream\n' % (w, h, w, len(packed))).encode() + packed + b'\nendstream')
        # The color is one flat value, so the image under the mask is a one-entry palette at a bit per pixel
        body = zlib.compress(bytes((w + 7) // 8 * h), 9)
        rgb = spec['color'] if self.cmyk is None else self.cmyk(np.array([spec['color']], float))[0]
        color = ''.join('%02X' % int(round(v * 255)) for v in rgb)
        return out.add(('<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace [/Indexed /Device%s 0 '
                        '<%s>] /BitsPerComponent 1 /Filter /FlateDecode /SMask %d 0 R /Length %d >>\nstream\n'
                        % (w, h, 'RGB' if self.cmyk is None else 'CMYK', color, smask, len(body))).encode() + body
                       + b'\nendstream')
    def _shade(self, stops):
        """A gradient's stops as a shading takes them, (stops, color space, channels): in RGB, or through `cmyk` with
        each stretch between stops in four steps, so that a gradient through CMYK keeps to the one through RGB that it
        stands for."""
        if self.cmyk is None:
            return stops, 'RGB', (0, 1, 2)
        fine = [(o0 + (o1 - o0) * t / 4, tuple(a + (b - a) * t / 4 for a, b in zip(c0[:3], c1[:3])))
                for (o0, c0), (o1, c1) in zip(stops[:-1], stops[1:]) for t in range(4)] + [(stops[-1][0],
                                                                                            stops[-1][1][:3])]
        cmyk = self.cmyk(np.array([c for _, c in fine], float))
        return [(o, tuple(float(v) for v in c)) for (o, _), c in zip(fine, cmyk)], 'CMYK', (0, 1, 2, 3)

    def _shading_objects(self, out, grad, bbox, alpha):
        """Radial shading plus the luminosity soft mask that carries its per-stop alpha."""
        kind, geo, stops = grad
        if kind == 'radial':
            cx, cy, r = geo
            stype, coords = 3, '[%s %s 0 %s %s %s]' % (fmt(cx), fmt(cy), fmt(cx), fmt(cy), fmt(r))
        else:
            stype, coords = 2, '[%s %s %s %s]' % tuple(fmt(v) for v in geo)
        colors, space, channels = self._shade(stops)
        sh = out.add(('<< /ShadingType %d /ColorSpace /Device%s /Coords %s /Function %d 0 R /Extend [true true] >>'
                      % (stype, space, coords, _stop_function(out, colors, channels))).encode())
        # The op's alpha goes into the mask, not next to it as /ca, which MuPDF applies inside the mask as well as out
        alpha_sh = out.add(
            ('<< /ShadingType %d /ColorSpace /DeviceGray /Coords %s /Function %d 0 R /Extend [true true] >>'
             % (stype, coords, _stop_function(out, [(o, (c[3] * alpha,) * 4) for o, c in stops], (3,)))).encode())
        body = b'/S0 sh'
        form = out.add(('<< /Type /XObject /Subtype /Form /BBox [%s %s %s %s] '
                        '/Group << /Type /Group /S /Transparency /CS /DeviceGray >> '
                        '/Resources << /Shading << /S0 %d 0 R >> >> /Length %d >>\nstream\n'
                        % (fmt(bbox[0]), fmt(bbox[1]), fmt(bbox[2]), fmt(bbox[3]), alpha_sh, len(body))).encode()
                       + body + b'\nendstream')
        return sh, '<< /Type /ExtGState /SMask << /S /Luminosity /G %d 0 R /BC [0] >> /ca 1 /CA 1 >>' % form
    def _font_objects(self, out, name, font):
        ttf = font.ttf
        scale = 1000.0 / ttf.units_per_em
        kept = sorted(g for g in self.glyphs.get(name, set()) if g < ttf.num_glyphs)
        # A subset must be named TAG+Font (ISO 32000-1, 9.6.4), or readers take it for the complete font; the tag
        # is derived from the glyph set, so the output stays reproducible and different subsets never share a name
        crc = zlib.crc32(str(kept).encode())
        base = ''.join(chr(65 + crc // 26 ** i % 26) for i in range(6)) + '+' + name
        packed, raw_length, packed_cmap = _font_streams(ttf, tuple(kept))
        file_ref = out.add(b'<< /Length %d /Length1 %d /Filter /FlateDecode >>\nstream\n' % (len(packed), raw_length)
                           + packed + b'\nendstream')
        flags = 4 | (1 if ttf.mac_style & 2 else 0) << 6
        desc = out.add(('<< /Type /FontDescriptor /FontName /%s /Flags %d /FontBBox [%d %d %d %d] '
                        '/ItalicAngle %s /Ascent %d /Descent %d /CapHeight %d /StemV 80 /FontFile2 %d 0 R >>'
                        % (base, flags, *[int(v * scale) for v in ttf.bbox], fmt(ttf.italic_angle),
                           int(ttf.ascent * scale), int(ttf.descent * scale), int(ttf.cap_height * scale),
                           file_ref)).encode())
        widths = '[%s]' % ' '.join('%d [%d]' % (g, int(round(ttf.width(g)))) for g in kept)
        cid = out.add(('<< /Type /Font /Subtype /CIDFontType2 /BaseFont /%s /CIDSystemInfo '
                       '<< /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> /FontDescriptor %d 0 R '
                       '/DW 1000 /W %s /CIDToGIDMap /Identity >>' % (base, desc, widths)).encode())
        tou = out.add(b'<< /Length %d /Filter /FlateDecode >>\nstream\n' % len(packed_cmap) + packed_cmap
                      + b'\nendstream')
        return out.add(('<< /Type /Font /Subtype /Type0 /BaseFont /%s /Encoding /Identity-H '
                        '/DescendantFonts [%d 0 R] /ToUnicode %d 0 R >>' % (base, cid, tou)).encode())
    def save(self):
        out = _Writer()
        alphas, shadings, images, forms = {}, {}, [], {}
        body = self._content(alphas, shadings, images, forms)
        shadow, sticker = self._effects()
        if sticker:
            body = self._sticker_content(alphas, sticker) + '\n' + body
        xobj = ''
        from .raster import deflate_rows
        for i, op in enumerate(images):
            smask = ''
            # Rows filtered as in a PNG, which a soft shadow or a smooth heatmap packs far tighter with
            if op['alpha'] is not None and op['alpha'].count(255) < len(op['alpha']):
                packed = deflate_rows(op['alpha'], op['h'])
                smask = '/SMask %d 0 R ' % out.add(
                    ('<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /DeviceGray '
                     '/BitsPerComponent 8 /Filter /FlateDecode /DecodeParms << /Predictor 15 /Columns %d >> '
                     '/Length %d >>\nstream\n'
                     % (op['w'], op['h'], op['w'], len(packed))).encode() + packed + b'\nendstream')
            px, n = self._image_colors(op['rgb'])
            packed = deflate_rows(px, op['h'])
            xobj += '/Im%d %d 0 R ' % (i, out.add(
                ('<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /Device%s /BitsPerComponent 8 %s'
                 '/Filter /FlateDecode /DecodeParms << /Predictor 15 /Colors %d /Columns %d >> /Length %d >>\nstream\n'
                 % (op['w'], op['h'], {3: 'RGB', 4: 'CMYK'}[n], smask, n, op['w'], len(packed))).encode() + packed
                + b'\nendstream'))
        for (path, paint, width), name in forms.items():
            # Past the path's own points by as far as a miter at the default limit can reach
            xs = [seg[i] for seg in path for i in range(1, len(seg), 2)]
            ys = [seg[i] for seg in path for i in range(2, len(seg), 2)]
            bbox = ' '.join(fmt(v) for v in (min(xs) - 5 * width, min(ys) - 5 * width, max(xs) + 5 * width,
                                              max(ys) + 5 * width))
            draw = [_PDF_OP[seg[0]] % tuple(fmt(v) for v in seg[1:]) if len(seg) > 1 else _PDF_OP[seg[0]]
                    for seg in path]
            packed = zlib.compress('\n'.join(draw + [paint]).encode('latin-1'), 9)
            xobj += '/%s %d 0 R ' % (name, out.add(('<< /Type /XObject /Subtype /Form /BBox [%s] /Filter /FlateDecode '
                                                    '/Length %d >>\nstream\n' % (bbox, len(packed))).encode()
                                                   + packed + b'\nendstream'))
        if shadow:
            xobj += '/Shadow %d 0 R' % self._shadow_object(out, shadow, sticker)
            body = 'q %s 0 0 %s 0 0 cm /Shadow Do Q\n' % (fmt(self.width), fmt(self.height)) + body
        if self.alt:
            # The whole page is the one marked figure that the structure tree's /Alt describes
            body = '/Figure << /MCID 0 >> BDC\n' + body + '\nEMC'
        # Level 9 gains a percent or two over 6 at twice the time, which only a very large page would notice
        content = zlib.compress(body.encode('latin-1'), 9 if len(body) < 1 << 20 else 6)
        stream = out.add(b'<< /Length %d /Filter /FlateDecode >>\nstream\n' % len(content) + content + b'\nendstream')
        fonts = ' '.join('/%s %d 0 R' % (n, self._font_objects(out, n, f)) for n, f in self.used.items())
        gs = [('/%s << /Type /ExtGState /%s %s >>' % (n, 'CA' if k[1] else 'ca', fmt(k[0]))) for k, n in
              alphas.items()]
        sh = []
        for (grad, bbox, alpha), idx in shadings.items():
            ref, ext = self._shading_objects(out, grad, bbox, alpha)
            sh.append('/Sh%d %d 0 R' % (idx, ref))
            gs.append('/GSh%d %s' % (idx, ext))
        res = '<< /Font << %s >> /ExtGState << %s >> /Shading << %s >> /XObject << %s >> >>' % (
            fonts, ' '.join(gs), ' '.join(sh), xobj)
        pages_ref = out.reserve()
        # Transparent content on a page of its own color space, as matplotlib does, or a reader may blend it in another
        # one, such as Acrobat's working CMYK, and shift its colors
        clear = (shadow or shadings or any(k[0] < 1 for k in alphas) or
                 any(op['alpha'] is not None and op['alpha'].count(255) < len(op['alpha']) for op in images))
        group = (' /Group << /Type /Group /S /Transparency /CS /Device%s >>' % ('RGB' if self.cmyk is None else 'CMYK')
                 if clear else '')
        # PDF/X has the trimmed page say where it ends
        trim = ' /TrimBox [0 0 %s %s]' % (fmt(self.width), fmt(self.height)) if self.pdfx else ''
        page = out.add(('<< /Type /Page /Parent %d 0 R /MediaBox [0 0 %s %s]%s /Resources %s /Contents %d 0 R%s%s >>'
                        % (pages_ref, fmt(self.width), fmt(self.height), trim, res, stream, group,
                           ' /StructParents 0' if self.alt else '')).encode())
        out.set(pages_ref, ('<< /Type /Pages /Kids [%d 0 R] /Count 1 >>' % page).encode())
        # Non-ASCII text strings go out as UTF-16BE with a BOM, so α, β, and → survive instead of becoming '?'
        string = lambda v: (b'(%s)' % _esc(v.encode('ascii')) if v.isascii() else
                            b'<FEFF%s>' % v.encode('utf-16-be').hex().upper().encode())
        # A tagged PDF: a document element holding the page's one figure, with its alt text and box, which the page's
        # marked content and the parent tree tie to its place in the content stream
        tags = b' /Lang %s' % string(self.lang) if self.lang else b''
        if self.alt:
            tree, doc = out.reserve(), out.reserve()
            figure = out.add(b'<< /Type /StructElem /S /Figure /P %d 0 R /Pg %d 0 R /K 0 /Alt %s /A << /O /Layout '
                             b'/BBox [0 0 %s %s] >> >>' % (doc, page, string(self.alt), fmt(self.width).encode(),
                                                          fmt(self.height).encode()))
            out.set(doc, b'<< /Type /StructElem /S /Document /P %d 0 R /K [%d 0 R] >>' % (tree, figure))
            out.set(tree, b'<< /Type /StructTreeRoot /K %d 0 R /ParentTree << /Nums [0 [%d 0 R]] >> '
                          b'/ParentTreeNextKey 1 >>' % (doc, figure))
            tags += b' /MarkInfo << /Marked true >> /StructTreeRoot %d 0 R' % tree
            if self.info.get('Title') or (self.pdfx or {}).get('title'):
                tags += b' /ViewerPreferences << /DisplayDocTitle true >>'
        if self.pdfx:
            # PDF/X is a print exchange of the page alone
            if self.attachments:
                raise ValueError('A PDF/X carries no attachments; leave out either pdfx or attachments')
            return self._save_pdfx(out, pages_ref, content, tags)
        files = []
        for spec in self.attachments:
            packed = spec.get('packed') or zlib.compress(spec['data'], 6)
            mime = ''.join(ch if ch.isalnum() or ch in '.+-_' else '#%02X' % ord(ch) for ch in spec.get(
                'mime', 'application/octet-stream'))
            embedded = out.add(b'<< /Type /EmbeddedFile /Subtype /%s /Params << /Size %d >> /Filter /FlateDecode '
                               b'/Length %d >>\nstream\n' % (mime.encode(), len(spec['data']), len(packed)) + packed
                               + b'\nendstream')
            name = string(spec['name'])
            files.append((spec['name'], out.add(
                b'<< /Type /Filespec /F %s /UF %s /Desc %s /AFRelationship /%s /EF << /F %d 0 R /UF %d 0 R >> >>' % (
                    name, name, string(spec.get('description', '')), spec.get('relationship', 'Unspecified').encode(),
                    embedded, embedded))))
        # A name tree's keys come sorted
        files.sort()
        attached = (b' /Names << /EmbeddedFiles << /Names [%s] >> >> /AF [%s]' % (
            b' '.join(b'%s %d 0 R' % (string(n), ref) for n, ref in files),
            b' '.join(b'%d 0 R' % ref for _, ref in files)) if files else b'')
        root = out.add(b'<< /Type /Catalog /Pages %d 0 R%s%s >>' % (pages_ref, attached, tags))
        info = None
        if self.info:
            info = out.add(b'<< ' + b' '.join(b'/%s %s' % (k.encode(), string(v)) for k, v in self.info.items())
                           + b' >>')
        self._write(out.render(root, info))
    def _write(self, data):
        if hasattr(self.target, 'write'):
            self.target.write(data)
        else:
            with open(str(self.target), 'wb') as fh:
                fh.write(data)
    def _save_pdfx(self, out, pages_ref, content, tags):
        """The catalog, metadata, and trailer of a PDF/X-4 (ISO 15930-7): an output intent naming the registered
        print condition with its ICC profile, a title and dates kept alike in the Info dictionary and the XMP
        metadata, with the alt text as its description, the trapping left to the printer, a document ID, and the
        catalog's `tags` of a tagged PDF."""
        spec = self.pdfx
        stamp = time.gmtime(spec.get('date') or int(os.environ.get('SOURCE_DATE_EPOCH', time.time())))
        title = spec.get('title') or self.info.get('Title') or 'Figure'
        packed = zlib.compress(spec['profile'], 9)
        icc = out.add(b'<< /N 4 /Filter /FlateDecode /Length %d >>\nstream\n' % len(packed) + packed + b'\nendstream')
        text = lambda v: '(%s)' % _esc(v.encode('latin-1', 'replace')).decode('latin-1')
        intent = out.add(('<< /Type /OutputIntent /S /GTS_PDFX /OutputConditionIdentifier %s /RegistryName %s /Info %s '
                          '/DestOutputProfile %d 0 R >>' % (text(spec['condition']), text(spec.get(
                              'registry', 'http://www.color.org')), text(spec.get('info', spec['condition'])),
                                                          icc)).encode())
        ident = hashlib.md5(content + time.strftime('%Y%m%d%H%M%S', stamp).encode() + title.encode()).hexdigest()
        when = time.strftime('%Y-%m-%dT%H:%M:%SZ', stamp)
        escape = lambda v: v.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
        xmp = ('<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>\n'
               '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
               '<rdf:Description rdf:about="" xmlns:dc="http://purl.org/dc/elements/1.1/" '
               'xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmlns:pdf="http://ns.adobe.com/pdf/1.3/" '
               'xmlns:xmpMM="http://ns.adobe.com/xap/1.0/mm/" xmlns:pdfxid="http://www.npes.org/pdfx/ns/id/">'
               '<dc:format>application/pdf</dc:format><dc:title><rdf:Alt><rdf:li xml:lang="x-default">%s</rdf:li>'
               '</rdf:Alt></dc:title>%s<xmp:CreateDate>%s</xmp:CreateDate><xmp:ModifyDate>%s</xmp:ModifyDate>'
               '<xmp:MetadataDate>%s</xmp:MetadataDate><xmp:CreatorTool>%s</xmp:CreatorTool>'
               '<pdf:Producer>glycorender</pdf:Producer><pdf:Trapped>False</pdf:Trapped>'
               '<xmpMM:DocumentID>uuid:%s</xmpMM:DocumentID><xmpMM:InstanceID>uuid:%s</xmpMM:InstanceID>'
               '<xmpMM:RenditionClass>default</xmpMM:RenditionClass><xmpMM:VersionID>1</xmpMM:VersionID>'
               '<pdfxid:GTS_PDFXVersion>PDF/X-4</pdfxid:GTS_PDFXVersion></rdf:Description></rdf:RDF></x:xmpmeta>\n'
               '<?xpacket end="w"?>' % (escape(title), '<dc:description><rdf:Alt><rdf:li xml:lang="%s">%s</rdf:li>'
                                        '</rdf:Alt></dc:description>' % (escape(self.lang or 'x-default'),
                                                                          escape(self.alt)) if self.alt else '',
                                        when, when, when, escape(spec.get('creator', 'glycorender')),
                                        '%s-%s-%s-%s-%s' % (ident[:8], ident[8:12], ident[12:16], ident[16:20],
                                                            ident[20:]), ident)).encode('utf-8')
        meta = out.add(b'<< /Type /Metadata /Subtype /XML /Length %d >>\nstream\n' % len(xmp) + xmp + b'\nendstream')
        root = out.add(('<< /Type /Catalog /Pages %d 0 R /OutputIntents [%d 0 R] /Metadata %d 0 R'
                        % (pages_ref, intent, meta)).encode() + tags + b' >>')
        date = time.strftime("D:%Y%m%d%H%M%SZ", stamp)
        info = out.add(('<< /Title %s /Creator %s /Producer (glycorender) /CreationDate (%s) /ModDate (%s) '
                        '/Trapped /False /GTS_PDFXVersion (PDF/X-4) >>' % (text(title), text(spec.get(
                            'creator', 'glycorender')), date, date)).encode())
        self._write(out.render(root, info, '1.6', ident))


class _Writer:
    def __init__(self):
        """Writes out the pdf."""
        self.objs = []
    def reserve(self):
        self.objs.append(None)
        return len(self.objs)
    def set(self, num, body):
        self.objs[num - 1] = body
    def add(self, body):
        self.objs.append(body)
        return len(self.objs)
    def render(self, root, info, version = '1.4', ident = None):
        out = BytesIO()
        out.write(b'%%PDF-%s\n%%\xe2\xe3\xcf\xd3\n' % version.encode())
        offsets = []
        for i, body in enumerate(self.objs, 1):
            offsets.append(out.tell())
            out.write(b'%d 0 obj\n' % i + body + b'\nendobj\n')
        xref = out.tell()
        out.write(b'xref\n0 %d\n0000000000 65535 f \n' % (len(self.objs) + 1))
        for off in offsets:
            out.write(b'%010d 00000 n \n' % off)
        trailer = b'trailer\n<< /Size %d /Root %d 0 R' % (len(self.objs) + 1, root)
        if info:
            trailer += b' /Info %d 0 R' % info
        if ident:
            trailer += b' /ID [<%s> <%s>]' % (ident.encode(), ident.encode())
        out.write(trailer + b' >>\nstartxref\n%d\n%%%%EOF\n' % xref)
        return out.getvalue()
