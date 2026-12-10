"""Minimal TrueType reader: enough for PDF embedding and text measurement."""
import struct
import zlib


class TTF:
    def __init__(self, path):
        """Font class."""
        self.path = path
        with open(path, 'rb') as fh:
            self.data = fh.read()
        d = self.data
        num_tables = struct.unpack('>H', d[4:6])[0]
        self.tables = {}
        for i in range(num_tables):
            off = 12 + 16 * i
            tag = d[off:off+4].decode('latin-1')
            t_off, t_len = struct.unpack('>II', d[off+8:off+16])
            self.tables[tag] = (t_off, t_len)
        h = self.tables['head'][0]
        self.units_per_em = struct.unpack('>H', d[h+18:h+20])[0]
        self.bbox = [struct.unpack('>h', d[h+36+2*i:h+38+2*i])[0] for i in range(4)]
        self.mac_style = struct.unpack('>H', d[h+44:h+46])[0]
        hh = self.tables['hhea'][0]
        self.ascent, self.descent = struct.unpack('>hh', d[hh+4:hh+8])
        num_h = struct.unpack('>H', d[hh+34:hh+36])[0]
        hm = self.tables['hmtx'][0]
        self.advances = [struct.unpack('>H', d[hm+4*i:hm+4*i+2])[0] for i in range(num_h)]
        self.num_glyphs = struct.unpack('>H', d[self.tables['maxp'][0]+4:self.tables['maxp'][0]+6])[0]
        self.italic_angle = 0
        if 'post' in self.tables:
            p = self.tables['post'][0]
            self.italic_angle = struct.unpack('>i', d[p+4:p+8])[0] / 65536.0
        self.cap_height = 0
        if 'OS/2' in self.tables:
            o, ol = self.tables['OS/2']
            if ol >= 90:
                self.cap_height = struct.unpack('>h', d[o+88:o+90])[0]
        self.cmap = self._read_cmap()
        self._kern_cache = None
        self._gsub_cache = None
        self._gpos_cache = None
        self._color_cache = None
        self._loca_cache = None
        self._outline_cache = {}
        # An OS/2 table before version 2 (Century Gothic's) states no cap height: take the top of H, as the ascent
        # stands almost a third of an em higher
        h = self.gid('H')
        if not self.cap_height and h and 'glyf' in self.tables and self._loca()[h+1] > self._loca()[h]:
            at = self.tables['glyf'][0] + self._loca()[h]
            self.cap_height = struct.unpack('>h', d[at+8:at+10])[0]
        self.cap_height = self.cap_height or self.ascent

    def _read_cmap(self):
        d, (off, _) = self.data, self.tables['cmap']
        n = struct.unpack('>H', d[off+2:off+4])[0]
        best = None
        for i in range(n):
            pid, eid, sub = struct.unpack('>HHI', d[off+4+8*i:off+12+8*i])
            score = {(3, 10): 4, (3, 1): 3, (0, 4): 3, (0, 3): 3, (0, 6): 2}.get((pid, eid), 1)
            if best is None or score > best[0]:
                best = (score, off + sub)
        table = {}
        if best is None:
            return table
        sub = best[1]
        fmt = struct.unpack('>H', d[sub:sub+2])[0]
        if fmt == 4:
            segx2 = struct.unpack('>H', d[sub+6:sub+8])[0]
            seg = segx2 // 2
            ends = struct.unpack('>%dH' % seg, d[sub+14:sub+14+segx2])
            s2 = sub + 16 + segx2
            starts = struct.unpack('>%dH' % seg, d[s2:s2+segx2])
            deltas = struct.unpack('>%dh' % seg, d[s2+segx2:s2+2*segx2])
            ro_at = s2 + 2 * segx2
            ranges = struct.unpack('>%dH' % seg, d[ro_at:ro_at+segx2])
            for i in range(seg):
                for ch in range(starts[i], min(ends[i], 0xFFFF) + 1):
                    if ranges[i] == 0:
                        g = (ch + deltas[i]) & 0xFFFF
                    else:
                        gi = ro_at + 2 * i + ranges[i] + 2 * (ch - starts[i])
                        if gi + 2 > len(d):
                            continue
                        g = struct.unpack('>H', d[gi:gi+2])[0]
                        if g:
                            g = (g + deltas[i]) & 0xFFFF
                    if g:
                        table[ch] = g
        elif fmt == 12:
            ngroups = struct.unpack('>I', d[sub+12:sub+16])[0]
            for i in range(ngroups):
                s, e, gs = struct.unpack('>III', d[sub+16+12*i:sub+28+12*i])
                for ch in range(s, min(e, s + 0x10000) + 1):
                    table[ch] = gs + (ch - s)
        return table

    def gid(self, ch):
        return self.cmap.get(ord(ch), 0)

    def _loca(self):
        if self._loca_cache is None:
            d, n = self.data, self.num_glyphs
            l_off = self.tables['loca'][0]
            if struct.unpack('>h', d[self.tables['head'][0]+50:self.tables['head'][0]+52])[0]:
                self._loca_cache = struct.unpack('>%dI' % (n+1), d[l_off:l_off+4*(n+1)])
            else:
                self._loca_cache = [2*v for v in struct.unpack('>%dH' % (n+1), d[l_off:l_off+2*(n+1)])]
        return self._loca_cache

    def outline(self, gid, depth = 0):
        """Glyph outline in font units as M/L/Q/Z commands (y up)."""
        if gid in self._outline_cache:
            return self._outline_cache[gid]
        cmds = []
        if 'glyf' not in self.tables or gid >= self.num_glyphs or depth > 4:
            return cmds
        loca, g_off, d = self._loca(), self.tables['glyf'][0], self.data
        start, end = g_off + loca[gid], g_off + loca[gid+1]
        if end - start >= 10:
            if struct.unpack('>h', d[start:start+2])[0] >= 0:
                for contour in _simple_outline(d, start):
                    cmds.extend(_contour_to_cmds(contour))
            else:
                pos = start + 10
                while True:
                    flags, comp = struct.unpack('>HH', d[pos:pos+4])
                    pos += 4
                    if flags & 1:
                        a1, a2 = struct.unpack('>hh', d[pos:pos+4])
                        pos += 4
                    else:
                        a1, a2 = struct.unpack('>bb', d[pos:pos+2])
                        pos += 2
                    xx = yy = 1.0
                    xy = yx = 0.0
                    if flags & 8:
                        xx = yy = struct.unpack('>h', d[pos:pos+2])[0] / 16384.0
                        pos += 2
                    elif flags & 0x40:
                        xx, yy = [v / 16384.0 for v in struct.unpack('>hh', d[pos:pos+4])]
                        pos += 4
                    elif flags & 0x80:
                        xx, yx, xy, yy = [v / 16384.0 for v in struct.unpack('>hhhh', d[pos:pos+8])]
                        pos += 8
                    dx, dy = (a1, a2) if flags & 2 else (0, 0)
                    for cmd, args in self.outline(comp, depth + 1):
                        out = []
                        for i in range(0, len(args), 2):
                            x, y = args[i], args[i+1]
                            out += [xx * x + xy * y + dx, yx * x + yy * y + dy]
                        cmds.append((cmd, tuple(out)))
                    if not flags & 0x20:
                        break
        self._outline_cache[gid] = cmds
        return cmds

    def width(self, gid):
        if not self.advances:
            return 0
        a = self.advances[gid] if gid < len(self.advances) else self.advances[-1]
        return a * 1000.0 / self.units_per_em

    def kern(self, left, right):
        """Horizontal kerning adjustment between two glyphs, in font units."""
        if self._kern_cache is None:
            try:
                self._kern_cache = _read_kerning(self)
            except Exception:
                self._kern_cache = {}  # malformed GPOS: set text unkerned rather than fail
        return self._kern_cache.get((left, right), 0)

    def shape(self, text):
        """Glyph ids of `text` as a shaper sets them: through the font's single, ligature, and chained-context
        substitutions under ccmp, rlig, liga, and calt, each lookup over the whole run in lookup order."""
        gids = [self.gid(ch) for ch in text]
        if self._gsub_cache is None:
            self._gsub_cache = _read_substitutions(self) if 'GSUB' in self.tables else ({}, [])
        lookups, wanted = self._gsub_cache
        for index in wanted:
            i = 0
            while i < len(gids):
                i = _substitute(lookups, index, gids, i)
        return gids

    def place(self, text):
        """Glyphs of `text` as a shaper places them, [(glyph id, x offset, advance), ...] in font units: shape's glyphs,
        moved and spaced by the single and chained-context positioning that kern, dist, and mark name, each lookup over
        the whole run in lookup order. Pair kerning stays with kern()."""
        gids = self.shape(text)
        if self._gpos_cache is None:
            self._gpos_cache = _read_layout(self, 'GPOS', (b'kern', b'dist', b'mark')) if 'GPOS' in self.tables else ({}, [])
        lookups, wanted = self._gpos_cache
        last = len(self.advances) - 1
        placed = [[0, self.advances[min(g, last)] if self.advances else 0] for g in gids]
        for index in wanted:
            i = 0
            while i < len(gids):
                i = _position(lookups, index, gids, placed, i)
        return [(g, x, a) for g, (x, a) in zip(gids, placed)]

    def ligatures(self):
        """Each ligature's glyph id and the glyph ids it stands for."""
        self.shape('')
        return {lig: (first, *rest) for kind, table in self._gsub_cache[0].values() if kind == 4
                for first, found in table.items() for rest, lig in found}

    def layers(self, gid):
        """A color glyph's layers, bottom first, from COLR (version 0) and CPAL's first palette: (glyph id, (r, g, b))
        each, the color None where the layer takes the text's color; empty for a glyph without color."""
        if self._color_cache is None:
            self._color_cache = _read_colors(self) if 'COLR' in self.tables and 'CPAL' in self.tables else {}
        return self._color_cache.get(gid, [])

    def string_width(self, text, size):
        gids = [self.gid(ch) for ch in text]
        total = sum(self.width(g) for g in gids)
        total += sum(self.kern(a, b) for a, b in zip(gids, gids[1:])) * 1000.0 / self.units_per_em
        return total * size / 1000.0


def subset(font, gids):
    """Rebuild a TrueType file keeping only `gids` (glyph ids stay stable, so Identity-H needs no remapping)."""
    d, tables = font.data, font.tables
    if 'glyf' not in tables or 'loca' not in tables:
        return d  # CFF-flavoured or otherwise unsupported: ship it whole
    head_off = tables['head'][0]
    long_loca = struct.unpack('>h', d[head_off+50:head_off+52])[0]
    g_off, _ = tables['glyf']
    l_off, _ = tables['loca']
    n = font.num_glyphs
    if long_loca:
        loca = list(struct.unpack('>%dI' % (n+1), d[l_off:l_off+4*(n+1)]))
    else:
        loca = [2*v for v in struct.unpack('>%dH' % (n+1), d[l_off:l_off+2*(n+1)])]
    keep, pending = set(), list(gids) + [0]
    while pending:  # composite glyphs pull in their components
        gid = pending.pop()
        if gid in keep or gid >= n:
            continue
        keep.add(gid)
        start, end = g_off + loca[gid], g_off + loca[gid+1]
        if end - start < 10 or struct.unpack('>h', d[start:start+2])[0] >= 0:
            continue
        pos = start + 10
        while True:
            flags, comp = struct.unpack('>HH', d[pos:pos+4])
            pending.append(comp)
            pos += 8 if flags & 1 else 6
            if flags & 8: pos += 2
            elif flags & 0x40: pos += 4
            elif flags & 0x80: pos += 8
            if not flags & 0x20:
                break
    glyf, new_loca = bytearray(), [0]
    for gid in range(n):
        if gid in keep:
            glyf += d[g_off+loca[gid]:g_off+loca[gid+1]]
        while len(glyf) % 4:
            glyf += b'\x00'
        new_loca.append(len(glyf))
    out = {'glyf': bytes(glyf), 'loca': struct.pack('>%dI' % (n+1), *new_loca)}
    for tag in ('head', 'hhea', 'maxp', 'hmtx', 'cvt ', 'fpgm', 'prep'):
        if tag in tables:
            o, ln = tables[tag]
            out[tag] = d[o:o+ln]
    # Metrics of the glyphs left out are zeroed, which compresses to nothing: a third of a subset font was metrics of
    # glyphs it does not have. The last full record stays, as every glyph after it shares its advance
    num_h = struct.unpack('>H', d[tables['hhea'][0]+34:tables['hhea'][0]+36])[0]
    hmtx = bytearray(len(out['hmtx']))
    for gid in keep | {num_h - 1}:
        at, size = (4 * gid, 4) if gid < num_h else (4 * num_h + 2 * (gid - num_h), 2)
        hmtx[at:at+size] = out['hmtx'][at:at+size]
    out['hmtx'] = bytes(hmtx)
    out['head'] = out['head'][:50] + struct.pack('>h', 1) + out['head'][52:]  # loca is now long format
    tags = sorted(out)
    header = struct.pack('>IHHHH', 0x00010000, len(tags), 0, 0, 0)
    offset = len(header) + 16 * len(tags)
    directory, body = b'', b''
    for tag in tags:
        blob = out[tag] + b'\x00' * (-len(out[tag]) % 4)
        directory += tag.encode('latin-1') + struct.pack('>III', 0, offset + len(body), len(out[tag]))
        body += blob
    return header + directory + body


def subset_web(font, text, woff = True):
    """A font of `text`'s characters alone, for a web page or an SVG's @font-face, as WOFF or else as TrueType: glyphs
    renumbered from 0, components included, with the cmap, OS/2, name, and post (version 3, without names) that
    browsers ask of a font."""
    d, tables = font.data, font.tables
    loca, g_off = font._loca(), tables['glyf'][0]
    chars = sorted({ord(ch) for ch in text if font.cmap.get(ord(ch)) and ord(ch) <= 0xFFFF})
    keep, pending = [], [0] + [font.cmap[c] for c in chars]
    while pending:
        gid = pending.pop(0)
        if gid in keep or gid >= font.num_glyphs:
            continue
        keep.append(gid)
        start, end = g_off + loca[gid], g_off + loca[gid + 1]
        if end - start >= 10 and struct.unpack('>h', d[start:start + 2])[0] < 0:
            pos = start + 10
            while True:
                flags, comp = struct.unpack('>HH', d[pos:pos + 4])
                pending.append(comp)
                pos += 4 + (4 if flags & 1 else 2) + (2 if flags & 8 else 4 if flags & 0x40 else 8 if flags & 0x80
                                                      else 0)
                if not flags & 0x20:
                    break
    new = {g: i for i, g in enumerate(keep)}
    glyf, offsets, hmtx = bytearray(), [0], b''
    num_h = struct.unpack('>H', d[tables['hhea'][0] + 34:tables['hhea'][0] + 36])[0]
    for gid in keep:
        glyph = bytearray(d[g_off + loca[gid]:g_off + loca[gid + 1]])
        if len(glyph) >= 10 and struct.unpack('>h', glyph[:2])[0] < 0:
            pos = 10
            while True:
                flags, comp = struct.unpack('>HH', glyph[pos:pos + 4])
                glyph[pos + 2:pos + 4] = struct.pack('>H', new[comp])
                pos += 4 + (4 if flags & 1 else 2) + (2 if flags & 8 else 4 if flags & 0x40 else 8 if flags & 0x80
                                                      else 0)
                if not flags & 0x20:
                    break
        glyf += glyph + b'\x00' * (-len(glyph) % 4)
        offsets.append(len(glyf))
        at = tables['hmtx'][0] + 4 * min(gid, num_h - 1)
        lsb = (struct.unpack('>h', d[tables['hmtx'][0] + 4 * num_h + 2 * (gid - num_h):][:2])[0] if gid >= num_h
               else struct.unpack('>h', d[at + 2:at + 4])[0])
        hmtx += d[at:at + 2] + struct.pack('>h', lsb)
    # cmap format 4, a segment per character and the closing one
    ends, starts = chars + [0xFFFF], chars + [0xFFFF]
    deltas = [(new[font.cmap[c]] - c) & 0xFFFF for c in chars] + [1]
    seg = len(ends)
    power = 2 ** (seg.bit_length() - 1)
    sub = struct.pack('>HHHHHHH', 4, 16 + 8 * seg, 0, 2 * seg, 2 * power, power.bit_length() - 1, 2 * (seg - power))
    sub += struct.pack('>%dH' % seg, *ends) + b'\x00\x00' + struct.pack('>%dH' % seg, *starts)
    sub += struct.pack('>%dH' % seg, *deltas) + b'\x00\x00' * seg
    raw = lambda tag: d[tables[tag][0]:tables[tag][0] + tables[tag][1]]
    head, hhea, maxp = bytearray(raw('head')), bytearray(raw('hhea')), bytearray(raw('maxp'))
    head[8:12], head[50:52] = b'\x00' * 4, struct.pack('>h', 1)
    hhea[34:36], maxp[4:6] = struct.pack('>H', len(keep)), struct.pack('>H', len(keep))
    out = {'cmap': struct.pack('>HHHHI', 0, 1, 3, 1, 12) + sub, 'glyf': bytes(glyf), 'head': bytes(head),
           'hhea': bytes(hhea), 'hmtx': hmtx, 'loca': struct.pack('>%dI' % len(offsets), *offsets), 'maxp': bytes(maxp),
           'name': raw('name'), 'OS/2': raw('OS/2'), 'post': struct.pack('>I', 0x00030000) + raw('post')[4:32]}
    tags = sorted(out)
    power = 2 ** (len(tags).bit_length() - 1)
    header = struct.pack('>IHHHH', 0x00010000, len(tags), 16 * power, power.bit_length() - 1, 16 * (len(tags) - power))
    offset = len(header) + 16 * len(tags)
    directory, body = b'', b''
    total = lambda blob: sum(struct.unpack('>%dI' % (len(blob) // 4), blob)) & 0xFFFFFFFF
    for tag in tags:
        blob = out[tag] + b'\x00' * (-len(out[tag]) % 4)
        directory += tag.encode('latin-1') + struct.pack('>III', total(blob), offset + len(body), len(out[tag]))
        body += blob
    data = header + directory + body
    at = len(header) + 16 * tags.index('head') + 8
    head_at = struct.unpack('>I', data[at:at + 4])[0]
    fix = (0xB1B0AFBA - total(data + b'\x00' * (-len(data) % 4))) & 0xFFFFFFFF
    data = data[:head_at + 8] + struct.pack('>I', fix) + data[head_at + 12:]
    if not woff:
        return data
    # WOFF 1.0, which every browser reads: each table deflated where that makes it smaller, half the size in base64
    start, entries, body = 44 + 20 * len(tags), b'', b''
    for i, tag in enumerate(tags):
        checksum, at, length = struct.unpack('>III', data[16 + 16 * i:28 + 16 * i])
        packed = zlib.compress(data[at:at + length], 9)
        packed = packed if len(packed) < length else data[at:at + length]
        entries += tag.encode('latin-1') + struct.pack('>IIII', start + len(body), len(packed), length, checksum)
        body += packed + b'\x00' * (-len(packed) % 4)
    return struct.pack('>4sIIHHIHHIIIII', b'wOFF', 0x00010000, start + len(body), len(tags), 0, len(data), 1, 0, 0,
                       0, 0, 0, 0) + entries + body


def _simple_outline(d, start):
    ncont = struct.unpack('>h', d[start:start+2])[0]
    ends = struct.unpack('>%dH' % ncont, d[start+10:start+10+2*ncont])
    npts = ends[-1] + 1 if ncont else 0
    pos = start + 10 + 2 * ncont
    pos += 2 + struct.unpack('>H', d[pos:pos+2])[0]
    flags = []
    while len(flags) < npts:
        f = d[pos]
        pos += 1
        flags.append(f)
        if f & 8:
            rep = d[pos]
            pos += 1
            flags.extend([f] * rep)
    flags = flags[:npts]
    xs, v = [], 0
    for f in flags:
        if f & 2:
            dx = d[pos]
            pos += 1
            v += dx if f & 16 else -dx
        elif not f & 16:
            v += struct.unpack('>h', d[pos:pos+2])[0]
            pos += 2
        xs.append(v)
    ys, v = [], 0
    for f in flags:
        if f & 4:
            dy = d[pos]
            pos += 1
            v += dy if f & 32 else -dy
        elif not f & 32:
            v += struct.unpack('>h', d[pos:pos+2])[0]
            pos += 2
        ys.append(v)
    contours, first = [], 0
    for end in ends:
        pts = [(xs[i], ys[i], bool(flags[i] & 1)) for i in range(first, end + 1)]
        first = end + 1
        if pts:
            contours.append(pts)
    return contours


def _contour_to_cmds(pts):
    """TrueType quadratic contour (with implied on-curve midpoints) -> M/L/Q/Z commands."""
    if not pts:
        return []
    if not pts[0][2]:  # contour starts off-curve: rotate to an on-curve point or synthesize one
        on = next((i for i, p in enumerate(pts) if p[2]), None)
        if on is None:
            mx, my = (pts[0][0] + pts[-1][0]) / 2.0, (pts[0][1] + pts[-1][1]) / 2.0
            pts = [(mx, my, True)] + pts
        else:
            pts = pts[on:] + pts[:on]
    cmds = [('M', (float(pts[0][0]), float(pts[0][1])))]
    i, n = 1, len(pts)
    while i <= n:
        x, y, on = pts[i % n]
        if on:
            cmds.append(('L', (float(x), float(y))))
            i += 1
            continue
        nx, ny, non = pts[(i + 1) % n]
        if not non:
            nx, ny = (x + nx) / 2.0, (y + ny) / 2.0
            cmds.append(('Q', (float(x), float(y), nx, ny)))
            i += 1
        else:
            cmds.append(('Q', (float(x), float(y), float(nx), float(ny))))
            i += 2
    cmds.append(('Z', ()))
    return cmds


def _coverage(d, off):
    """Coverage table -> {glyph: index}."""
    fmt = struct.unpack('>H', d[off:off + 2])[0]
    if fmt == 1:
        n = struct.unpack('>H', d[off + 2:off + 4])[0]
        return {g: i for i, g in enumerate(struct.unpack('>%dH' % n, d[off + 4:off + 4 + 2 * n]))}
    n = struct.unpack('>H', d[off + 2:off + 4])[0]
    out = {}
    for i in range(n):
        start, end, base = struct.unpack('>HHH', d[off + 4 + 6 * i:off + 10 + 6 * i])
        for g in range(start, end + 1):
            out[g] = base + g - start
    return out


def _class_def(d, off):
    """ClassDef table -> {glyph: class}; unlisted glyphs are class 0."""
    fmt = struct.unpack('>H', d[off:off + 2])[0]
    out = {}
    if fmt == 1:
        start, n = struct.unpack('>HH', d[off + 2:off + 6])
        for i, cls in enumerate(struct.unpack('>%dH' % n, d[off + 6:off + 6 + 2 * n])):
            out[start + i] = cls
    else:
        n = struct.unpack('>H', d[off + 2:off + 4])[0]
        for i in range(n):
            lo, hi, cls = struct.unpack('>HHH', d[off + 4 + 6 * i:off + 10 + 6 * i])
            for g in range(lo, hi + 1):
                out[g] = cls
    return out


def _pair_subtable(d, st, pairs):
    fmt, cov_off, vf1, vf2 = struct.unpack('>HHHH', d[st:st + 8])
    if not vf1 & 0x0004:  # no x-advance on the first glyph: nothing that moves text along
        return
    size1 = 2 * bin(vf1).count('1')
    size2 = 2 * bin(vf2).count('1')
    skip = 2 * bin(vf1 & 0x0003).count('1')  # x/y placement precede x-advance in a ValueRecord
    coverage = _coverage(d, st + cov_off)
    if fmt == 1:
        n = struct.unpack('>H', d[st + 8:st + 10])[0]
        first = {i: g for g, i in coverage.items()}
        for i in range(n):
            ps = st + struct.unpack('>H', d[st + 10 + 2 * i:st + 12 + 2 * i])[0]
            cnt = struct.unpack('>H', d[ps:ps + 2])[0]
            for k in range(cnt):
                rec = ps + 2 + k * (2 + size1 + size2)
                second = struct.unpack('>H', d[rec:rec + 2])[0]
                adj = struct.unpack('>h', d[rec + 2 + skip:rec + 4 + skip])[0]
                if adj:
                    pairs.setdefault((first[i], second), adj)
    elif fmt == 2:
        cd1_off, cd2_off, n1, n2 = struct.unpack('>HHHH', d[st + 8:st + 16])
        cd1, cd2 = _class_def(d, st + cd1_off), _class_def(d, st + cd2_off)
        by_class1, by_class2 = {}, {}
        for g in coverage:
            by_class1.setdefault(cd1.get(g, 0), []).append(g)
        for g, cls in cd2.items():
            by_class2.setdefault(cls, []).append(g)
        rec_size = size1 + size2
        for c1 in range(n1):
            if c1 not in by_class1:
                continue
            for c2 in range(n2):
                if c2 not in by_class2:
                    continue
                rec = st + 16 + (c1 * n2 + c2) * rec_size
                adj = struct.unpack('>h', d[rec + skip:rec + 2 + skip])[0]
                if not adj:
                    continue
                if len(pairs) > 200000:  # pathological font: stop rather than blow up memory
                    return
                for g1 in by_class1[c1]:
                    for g2 in by_class2[c2]:
                        pairs.setdefault((g1, g2), adj)


def _legacy_kern(font):
    """Pairs from the old TrueType 'kern' table, which pre-OpenType fonts use instead of GPOS."""
    d = font.data
    off, _ = font.tables['kern']
    n_tables = struct.unpack('>H', d[off + 2:off + 4])[0]
    pos = off + 4
    pairs = {}
    for _ in range(n_tables):
        length, coverage = struct.unpack('>HH', d[pos + 2:pos + 6])
        if coverage & 0x0001 and not coverage & 0x0006 and (
                coverage >> 8) == 0:  # horizontal, real kerning, format 0
            n = struct.unpack('>H', d[pos + 6:pos + 8])[0]
            for i in range(n):
                rec = pos + 14 + 6 * i
                left, right, value = struct.unpack('>HHh', d[rec:rec + 6])
                if value:
                    pairs[(left, right)] = value
        pos += length or 6
    return pairs


def _read_kerning(font):
    """Pair adjustments from the GPOS 'kern' feature -> {(left, right): x-advance in font units}."""
    d = font.data
    if 'GPOS' not in font.tables:
        return _legacy_kern(font) if 'kern' in font.tables else {}
    base = font.tables['GPOS'][0]
    _script_off, feature_off, lookup_off = [base + v for v in struct.unpack('>HHH', d[base + 4:base + 10])]
    wanted = set()
    n_feat = struct.unpack('>H', d[feature_off:feature_off + 2])[0]
    for i in range(n_feat):
        rec = feature_off + 2 + 6 * i
        if d[rec:rec + 4] != b'kern':
            continue
        f = feature_off + struct.unpack('>H', d[rec + 4:rec + 6])[0]
        n_lu = struct.unpack('>H', d[f + 2:f + 4])[0]
        wanted.update(struct.unpack('>%dH' % n_lu, d[f + 4:f + 4 + 2 * n_lu]))
    if not wanted:
        return _legacy_kern(font) if 'kern' in font.tables else {}
    n_lookups = struct.unpack('>H', d[lookup_off:lookup_off + 2])[0]
    pairs = {}
    for idx in sorted(wanted):
        if idx >= n_lookups:
            continue
        lo = lookup_off + struct.unpack('>H', d[lookup_off + 2 + 2 * idx:lookup_off + 4 + 2 * idx])[0]
        kind, _flag, n_sub = struct.unpack('>HHH', d[lo:lo + 6])
        # Within a lookup the first subtable holding a pair wins (fonts list their exceptions ahead of the class
        # kerning, e.g. Comfortaa's 'Q.' and 'D.'); separate lookups add up
        found = {}
        for j in range(n_sub):
            st = lo + struct.unpack('>H', d[lo + 6 + 2 * j:lo + 8 + 2 * j])[0]
            if kind == 9:  # extension lookup: hop to the real subtable
                real, delta = struct.unpack('>HI', d[st + 2:st + 8])
                if real != 2:
                    continue
                st += delta
            elif kind != 2:
                continue
            _pair_subtable(d, st, found)
        for key, adj in found.items():
            pairs[key] = pairs.get(key, 0) + adj
    if not pairs and 'kern' in font.tables:  # GPOS present but no usable kern feature
        return _legacy_kern(font)
    return pairs


def _read_colors(font):
    """COLR version 0 with CPAL's first palette -> {base glyph: [(layer glyph, (r, g, b) or None), ...]}."""
    d, (c, _), (p, _) = font.data, font.tables['COLR'], font.tables['CPAL']
    version, n_base, base_off, layer_off, _n_layers = struct.unpack('>HHIIH', d[c:c + 14])
    if version != 0:
        return {}
    _v, n_entries, _n_pal, _n_rec, rec_off = struct.unpack('>HHHHI', d[p:p + 12])
    first = struct.unpack('>H', d[p + 12:p + 14])[0]
    palette = []
    for i in range(n_entries):
        b, g, r, _a = d[p + rec_off + 4 * (first + i):p + rec_off + 4 * (first + i) + 4]
        palette.append((r / 255.0, g / 255.0, b / 255.0))
    out = {}
    for i in range(n_base):
        gid, start, count = struct.unpack('>HHH', d[c + base_off + 6 * i:c + base_off + 6 * i + 6])
        found = []
        for j in range(start, start + count):
            layer, index = struct.unpack('>HH', d[c + layer_off + 4 * j:c + layer_off + 4 * j + 4])
            found.append((layer, None if index == 0xFFFF else palette[index]))
        out[gid] = found
    return out


def _read_substitutions(font):
    """GSUB -> ({lookup index: (kind, table)}, the lookup indices of ccmp, rlig, liga, and calt in order), for single
    substitutions ({glyph: glyph}), multiple ones ({glyph: (glyph, ...)}), ligatures ({first glyph: [(rest, ligature),
    ...]}, longest first, as fonts list them), and chained contexts in class or coverage form ([(backtrack, input,
    lookahead, [(position, lookup), ...]), ...]). Other kinds and forms are left out, and their glyphs stay as they
    are."""
    return _read_layout(font, 'GSUB', (b'ccmp', b'rlig', b'liga', b'calt'))


def _read_layout(font, tag, features):
    """GSUB's substitutions (see _read_substitutions) or GPOS's positionings, single ({glyph: (x placement, x
    advance)}) and chained contexts as GSUB's, for the lookups that `features` name, in lookup order."""
    d, base = font.data, font.tables[tag][0]
    _script_off, feature_off, lookup_off = [base + v for v in struct.unpack('>HHH', d[base + 4:base + 10])]
    wanted = set()
    for i in range(struct.unpack('>H', d[feature_off:feature_off + 2])[0]):
        rec = feature_off + 2 + 6 * i
        if d[rec:rec + 4] in features:
            f = feature_off + struct.unpack('>H', d[rec + 4:rec + 6])[0]
            n = struct.unpack('>H', d[f + 2:f + 4])[0]
            wanted.update(struct.unpack('>%dH' % n, d[f + 4:f + 4 + 2 * n]))
    # Lookup kinds as GSUB numbers them: GPOS's single positioning is 1 in both, its chained context 8 is read as 6
    extension, chained = (7, 6) if tag == 'GSUB' else (9, 8)
    lookups = {}
    for index in range(struct.unpack('>H', d[lookup_off:lookup_off + 2])[0]):
        lo = lookup_off + struct.unpack('>H', d[lookup_off + 2 + 2 * index:lookup_off + 4 + 2 * index])[0]
        kind, _flag, n_sub = struct.unpack('>HHH', d[lo:lo + 6])
        table, read = None, 0
        for j in range(n_sub):
            st, real = lo + struct.unpack('>H', d[lo + 6 + 2 * j:lo + 8 + 2 * j])[0], kind
            if kind == extension:
                real, delta = struct.unpack('>HI', d[st + 2:st + 8])
                st += delta
            fmt = struct.unpack('>H', d[st:st + 2])[0]
            if table is None:
                table = [] if real == chained else {}
            cov = (lambda: _coverage(d, st + struct.unpack('>H', d[st + 2:st + 4])[0]))
            if real == 1 and tag == 'GSUB':
                if fmt == 1:
                    delta = struct.unpack('>h', d[st + 4:st + 6])[0]
                    found = {g: (g + delta) & 0xFFFF for g in cov()}
                else:
                    n = struct.unpack('>H', d[st + 4:st + 6])[0]
                    subs = struct.unpack('>%dH' % n, d[st + 6:st + 6 + 2 * n])
                    found = {g: subs[i] for g, i in cov().items()}
                table.update({g: v for g, v in found.items() if g not in table})
            elif real == 1:
                value = struct.unpack('>H', d[st + 4:st + 6])[0]
                if fmt == 1:
                    found = dict.fromkeys(cov(), _value(d, st + 6, value)[0])
                else:
                    size = _value(d, st, value)[1]
                    found = {g: _value(d, st + 8 + size * i, value)[0] for g, i in cov().items()}
                table.update({g: v for g, v in found.items() if g not in table})
            elif real == 2 and tag == 'GSUB':
                offsets = struct.unpack('>%dH' % struct.unpack('>H', d[st + 4:st + 6])[0],
                                        d[st + 6:st + 6 + 2 * struct.unpack('>H', d[st + 4:st + 6])[0]])
                for g, i in cov().items():
                    at = st + offsets[i]
                    n = struct.unpack('>H', d[at:at + 2])[0]
                    table.setdefault(g, struct.unpack('>%dH' % n, d[at + 2:at + 2 + 2 * n]))
            elif real == 4 and tag == 'GSUB':
                n = struct.unpack('>H', d[st + 4:st + 6])[0]
                sets = struct.unpack('>%dH' % n, d[st + 6:st + 6 + 2 * n])
                for g, i in cov().items():
                    at = st + sets[i]
                    for k in range(struct.unpack('>H', d[at:at + 2])[0]):
                        lig = at + struct.unpack('>H', d[at + 2 + 2 * k:at + 4 + 2 * k])[0]
                        glyph, count = struct.unpack('>HH', d[lig:lig + 4])
                        table.setdefault(g, []).append((struct.unpack('>%dH' % (count - 1), d[lig + 4:lig + 2 + 2 *
                                                                                              count]), glyph))
            elif real == chained and fmt in (2, 3):
                table += _chain(font, d, st, fmt)
            else:
                continue
            read = 6 if real == chained else real
        lookups[index] = (read, table if table is not None else {})
    return lookups, sorted(wanted)


def _value(d, at, fmt):
    """A ValueRecord of format `fmt` at `at` -> ((x placement, x advance), its size in bytes); y and device tables are
    read past."""
    fields, place, advance = 0, 0, 0
    for bit in range(8):
        if fmt & (1 << bit):
            if bit in (0, 2):
                v = struct.unpack('>h', d[at + 2 * fields:at + 2 * fields + 2])[0]
                place, advance = (v, advance) if bit == 0 else (place, v)
            fields += 1
    return (place, advance), 2 * fields


def _chain(font, d, st, fmt):
    """A chained context subtable in class (2) or coverage (3) form -> [(backtrack, input, lookahead, [(position,
    lookup), ...]), ...], each a list of glyph sets, GSUB's and GPOS's alike."""
    rules = []
    if fmt == 2:
        # Each class becomes the set of its glyphs, class 0 every glyph its ClassDef leaves out, and the first glyph's
        # within the coverage, so that a rule matches as the coverage form does
        cov = set(_coverage(d, st + struct.unpack('>H', d[st + 2:st + 4])[0]))
        defs = []
        for o in struct.unpack('>HHH', d[st + 4:st + 10]):
            classes = {0: set(range(font.num_glyphs))}
            for g, c in (_class_def(d, st + o) if o else {}).items():
                classes.setdefault(c, set()).add(g)
                classes[0].discard(g)
            defs.append(classes)
        n = struct.unpack('>H', d[st + 10:st + 12])[0]
        for cls, off in enumerate(struct.unpack('>%dH' % n, d[st + 12:st + 12 + 2 * n])):
            at = st + off
            for k in range(struct.unpack('>H', d[at:at + 2])[0] if off else 0):
                rule, groups = at + struct.unpack('>H', d[at + 2 + 2 * k:at + 4 + 2 * k])[0], []
                for which in range(3):
                    n = struct.unpack('>H', d[rule:rule + 2])[0] - (which == 1)
                    groups.append([defs[which].get(c, set()) for c in
                                   struct.unpack('>%dH' % n, d[rule + 2:rule + 2 + 2 * n])])
                    rule += 2 + 2 * n
                groups[1].insert(0, cov & defs[1].get(cls, set()))
                n = struct.unpack('>H', d[rule:rule + 2])[0]
                records = [struct.unpack('>HH', d[rule + 2 + 4 * r:rule + 6 + 4 * r]) for r in range(n)]
                rules.append((*groups, records))
    else:
        at, groups = st + 2, []
        for _ in range(3):
            n = struct.unpack('>H', d[at:at + 2])[0]
            groups.append([set(_coverage(d, st + o)) for o in struct.unpack('>%dH' % n, d[at + 2:at + 2 + 2 * n])])
            at += 2 + 2 * n
        n = struct.unpack('>H', d[at:at + 2])[0]
        rules.append((*groups, [struct.unpack('>HH', d[at + 2 + 4 * k:at + 6 + 4 * k]) for k in range(n)]))
    return rules


def _matched(table, gids, i):
    """The first rule of a chained context that matches at position i: (its input's length, its records), else None."""
    for back, ahead_in, ahead, records in table:
        n = len(ahead_in)
        if (i >= len(back) and i + n + len(ahead) <= len(gids) and
                all(gids[i - 1 - k] in c for k, c in enumerate(back)) and
                all(gids[i + k] in c for k, c in enumerate(ahead_in)) and
                all(gids[i + n + k] in c for k, c in enumerate(ahead))):
            return n, records
    return None


def _position(lookups, index, gids, placed, i):
    """Applies a GPOS lookup at position i to `placed` ([x offset, advance] per glyph), in place, and returns where its
    next match may start."""
    kind, table = lookups.get(index, (0, None))
    if kind == 1:
        x, advance = table.get(gids[i], (0, 0))
        placed[i][0] += x
        placed[i][1] += advance
    elif kind == 6:
        found = _matched(table, gids, i)
        if found:
            for at, nested in found[1]:
                _position(lookups, nested, gids, placed, i + at)
            return i + found[0]
    return i + 1


def _substitute(lookups, index, gids, i):
    """Applies a lookup to `gids` at position i, in place, and returns where its next match may start."""
    kind, table = lookups.get(index, (0, None))
    if kind == 1:
        gids[i] = table.get(gids[i], gids[i])
    elif kind == 2:
        if gids[i] in table:
            sequence = table[gids[i]]
            gids[i:i + 1] = sequence
            return i + len(sequence)
    elif kind == 4:
        for rest, lig in table.get(gids[i], ()):
            if tuple(gids[i + 1:i + 1 + len(rest)]) == rest:
                gids[i:i + 1 + len(rest)] = [lig]
                break
    elif kind == 6:
        found = _matched(table, gids, i)
        if found:
            before = len(gids)
            for at, nested in found[1]:
                _substitute(lookups, nested, gids, i + at)
            # A nested ligature shortens the run, a nested multiple substitution lengthens it: the next match starts
            # right after what the input became
            return i + found[0] - (before - len(gids))
    return i + 1
