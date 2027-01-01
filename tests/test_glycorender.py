"""Tests for glycorender: the SVG subset GlycoDraw emits, and the PNG/PDF/SVG backends."""
import base64, importlib.metadata, math, os, re, shutil, struct, subprocess, sys, threading, zlib
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pytest
import glycorender
from glycorender import pdfwrite, raster, svgdraw, svgin, ttf
from glycorender.pdfwrite import pdfmetrics
from glycorender.render import (_render_svg_to_pdf_canvas, convert_svg_to_pdf, convert_svg_to_png, font_to_use,
                                parse_color, pdf_to_svg_bytes, simple_svg_to_pdf, simple_svg_to_png)

SNFG_SVG = """<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
     width="200" height="110" viewBox="-150.0 -55.0 200 110">
<defs>
<path d="M-100,0 L0,0" stroke-width="4.0" stroke="#000000" id="d0" />
</defs>
<g transform="rotate(0 -50.0 0.0)">
<use xlink:href="#d0" />
<text font-size="20.0" text-anchor="middle" fill="#000000" valign="middle"><textPath xlink:href="#d0" startOffset="50%">
<tspan dy="-0.5em">b 3</tspan>
</textPath></text>
<rect x="-25.0" y="-25.0" width="50" height="50" fill="#FCC326" stroke-width="2.0" stroke="#000000" />
<circle cx="-100" cy="0" r="25.0" fill="#0090BC" stroke-width="2.0" stroke="#000000" />
</g>
</svg>"""


def _inflate(blob):
    """A PDF stream body, decompressed when it is FlateDecode and skipped when it is not."""
    try:
        return zlib.decompress(blob)
    except zlib.error:
        return b''


def _canvas(**effects):
    """A rendered display list for SNFG_SVG, with shadow/sticker set the way the public entry points set them."""
    c = _render_svg_to_pdf_canvas(SNFG_SVG, None)
    for k, v in effects.items():
        setattr(c, k, v)
    return c


def _pixels(c, scale = 3.0):
    """Rasterize a canvas the way to_png does, but keep the RGBA array instead of PNG bytes."""
    return raster.render(c.ops, c.width, c.height, scale, scale, None, *c._effects())


def test_parse_color_never_returns_pure_black():
    assert parse_color('#000000') == pytest.approx((0.110, 0.098, 0.090), abs = 1e-3)
    assert parse_color('#FCC326') == pytest.approx((252/255, 195/255, 38/255), abs = 1e-3)
    assert parse_color('none') is None


def test_parse_path_reads_commands():
    assert svgin.parse_path("M-100,0 L0,0") == [('m', -100.0, 0.0), ('l', 0.0, 0.0)]


def test_png_header_matches_requested_width():
    png = convert_svg_to_png(SNFG_SVG, None, output_width = 240, return_bytes = True)
    assert png[:8] == b'\x89PNG\r\n\x1a\n'
    assert int.from_bytes(png[16:20], 'big') == 240


def test_pdf_is_written_with_subset_font(tmp_path):
    out = tmp_path / "x.pdf"
    convert_svg_to_pdf(SNFG_SVG, str(out))
    data = out.read_bytes()
    assert data[:4] == b'%PDF' and b'/FontFile2' in data and data.rstrip().endswith(b'%%EOF')


def test_pdf_subset_font_is_tagged_by_its_glyph_set(tmp_path):
    tags = []
    for i, label in enumerate(('b 3', 'b 3', '3 b', 'a 6')):
        out = tmp_path / ("%d.pdf" % i)
        convert_svg_to_pdf(SNFG_SVG.replace('b 3', label), str(out))
        names = re.findall(rb'/(?:BaseFont|FontName) /(\S+)', out.read_bytes())
        # Type0 font, CIDFont and FontDescriptor all carry the same TAG+Font name (ISO 32000-1, 9.6.4)
        assert len(names) == 3 and len(set(names)) == 1 and re.fullmatch(rb'[A-Z]{6}\+\S+', names[0])
        tags.append(names[0])
    # Reproducible, the same for the same glyphs in any order, and different for a different subset
    assert tags[0] == tags[1] == tags[2] != tags[3]


def test_gpos_kerning_takes_the_first_subtable_and_adds_up_lookups():
    # A GPOS whose kern feature has two lookups for glyphs 1 and 2: -30 then +5 in the first, -20 in the second
    pair_pos = lambda adj: struct.pack('>6H2Hh3H', 1, 18, 4, 0, 1, 12, 1, 2, adj, 1, 1, 1)
    lookup = lambda *adjs: (struct.pack('>3H', 2, 0, len(adjs)) + struct.pack(
        '>%dH' % len(adjs), *(6 + 2 * len(adjs) + 24 * j for j in range(len(adjs)))) + b''.join(map(pair_pos, adjs)))
    first, second = lookup(-30, 5), lookup(-20)
    gpos = (struct.pack('>5H', 1, 0, 0, 10, 26) + struct.pack('>H4sH', 1, b'kern', 8) + struct.pack('>4H', 0, 2, 0, 1)
            + struct.pack('>3H', 2, 6, 6 + len(first)) + first + second)
    assert ttf._read_kerning(SimpleNamespace(data = gpos, tables = {'GPOS': (0, len(gpos))})) == {(1, 2): -50}


def test_the_house_family_is_registered_once_for_every_caller_with_its_own_italics(monkeypatch):
    # Century Gothic under a Mac's file names (the bundled faces stand in for its files), found by every caller alike
    root = os.path.join(os.path.dirname(pdfwrite.__file__), 'fonts')
    files = {'century gothic%s.ttf' % k: os.path.join(root, 'Pyranova-%s.ttf' % v)
             for k, v in (('', 'Regular'), (' bold', 'Bold'), (' italic', 'Italic'), (' bold italic', 'BoldItalic'))}
    found = lambda: files
    found.cache_clear = lambda: None
    monkeypatch.setattr(pdfwrite, '_installed_fonts', found)
    monkeypatch.setattr(pdfmetrics, 'fonts', {})
    assert pdfwrite.register_bundled_fonts() == 'CenturyGothic'
    assert sorted(pdfmetrics.fonts) == ['CenturyGothic', 'CenturyGothic-Bold', 'CenturyGothic-BoldItalic',
                                        'CenturyGothic-Italic']
    italic = pdfwrite.italic_of('CenturyGothic-Bold')
    assert italic == 'CenturyGothic-BoldItalic' == svgin.italic_of('CenturyGothic-Bold')
    # Asked again, it keeps what it registered, whatever the font search finds by then
    monkeypatch.setattr(pdfwrite, '_installed_fonts', lambda: {})
    assert pdfwrite.register_bundled_fonts() == 'CenturyGothic' and len(pdfmetrics.fonts) == 4
    # Installed without its italics, it has none, and italic leans its upright faces; with no Century Gothic at all,
    # the bundled Pyranova comes in all four styles
    monkeypatch.setattr(pdfmetrics, 'fonts', {})
    upright = {k: v for k, v in files.items() if 'italic' not in k}
    monkeypatch.setattr(pdfwrite, '_installed_fonts', lambda: upright)
    assert pdfwrite.register_bundled_fonts() == 'CenturyGothic' and pdfwrite.italic_of('CenturyGothic') is None
    monkeypatch.setattr(pdfmetrics, 'fonts', {})
    monkeypatch.setattr(pdfwrite, '_installed_fonts', lambda: {})
    assert pdfwrite.register_bundled_fonts() == 'Pyranova' and pdfwrite.italic_of('Pyranova') == 'Pyranova-Italic'
    assert pdfmetrics.fonts['Pyranova-BoldItalic'].ttf.mac_style == 3


def test_a_font_without_a_stated_cap_height_takes_the_top_of_h(tmp_path):
    path = os.path.join(os.path.dirname(ttf.__file__), 'fonts', 'Pyranova-Regular.ttf')
    font, data = ttf.TTF(path), bytearray(open(path, 'rb').read())
    # Cut the OS/2 table to version 1's 86 bytes, as Century Gothic's is, so that it states no cap height
    record = 12 + 16 * next(i for i in range(struct.unpack('>H', data[4:6])[0])
                            if data[12 + 16 * i:16 + 16 * i] == b'OS/2')
    data[record + 12:record + 16] = struct.pack('>I', 86)
    (tmp_path / 'old.ttf').write_bytes(bytes(data))
    old = ttf.TTF(str(tmp_path / 'old.ttf'))
    at = old.tables['glyf'][0] + old._loca()[old.gid('H')]
    assert old.cap_height == struct.unpack('>h', old.data[at + 8:at + 10])[0] == font.cap_height < old.ascent


def test_the_snfg_font_shapes_names_and_linkages_into_colored_symbols():
    font = ttf.TTF(os.path.join(os.path.dirname(ttf.__file__), 'fonts', 'PyranovaSNFG-Regular.ttf'))
    shaped = font.shape('Neu5Ac(a2-3)Gal(b1-4)GlcNAc')
    # Three symbols and two bonds: a symbol before a bond carries its stub, a bond before a symbol reaches it
    assert len(shaped) == 5 and shaped != font.shape('Neu5Ac Gal GlcNAc')
    ligatures = font.ligatures()
    spelled = lambda gid: ''.join(chr(next(c for c, g in font.cmap.items() if g == part)) for part in ligatures[gid])
    assert spelled(font.shape('Neu5Ac')[0]) == 'Neu5Ac' and font.shape('(a2-3)') == font.shape('(\u03b12-3)')
    assert spelled(font.shape('(a2-3)')[0]) in ('(a2-3)', '(\u03b12-3)')
    # A symbol by its private-use character: Fuc is the red triangle, dHex in red, with the text color for its outline
    fuc = font.shape('\ue089')
    assert fuc == font.shape('Fuc') and len(fuc) == 1
    paints = [rgb for _, rgb in font.layers(fuc[0])]
    assert None in paints and any(rgb and rgb[0] > 0.7 and rgb[1] < 0.3 for rgb in paints)
    assert font.layers(font.gid('A')) == [] and font.shape('Fuc x')[1:] == font.shape(' x')
    # A trailing bond keeps to its own advance, and text around symbols stays text
    assert font.shape('Gal(b1-4)') != font.shape('Gal(b1-4)Glc')[:2] and font.shape('ab') == [font.gid('a'),
                                                                                                font.gid('b')]


def test_alternative_linkages_compose_into_bonds_through_class_form_contexts():
    font = ttf.TTF(os.path.join(os.path.dirname(ttf.__file__), 'fonts', 'PyranovaSNFG-Regular.ttf'))
    # Any acceptors, in any number and order, become one bond between the symbols, as listed linkages do
    for linkage in ('b1-3/4', 'a2-3/6', '?1-3/4/6', 'a1-2/3/4/6', 'b1-4/3'):
        shaped = font.shape('Gal(%s)GlcNAc' % linkage)
        assert font.gid('(') not in shaped and font.gid('/') not in shaped and shaped[-1] == font.shape('GlcNAc')[0]
    assert font.shape('Gal(b1-3/4)GlcNAc') != font.shape('Gal(b1-4/3)GlcNAc')
    # Its advance is the listed bond's, and an unfinished one stays text
    width = lambda text: sum(font.width(g) for g in font.shape(text))
    assert width('Gal(b1-3/4)GlcNAc') == width('Gal(b1-3)GlcNAc')
    assert font.shape('Gal(b1-3/')[1:] == [font.gid(c) for c in '(b1-3/']


def test_modifications_are_labels_centered_over_their_symbol_through_gpos():
    font = ttf.TTF(os.path.join(os.path.dirname(ttf.__file__), 'fonts', 'PyranovaSNFG-Regular.ttf'))
    advance = lambda text: sum(a for _, _, a in font.place(text))
    # A label takes no room on the line: the glycan spaces as it does without its modifications
    for modified, plain in (('GlcNAc6S', 'GlcNAc'), ('Neu5Ac9Ac(a2-3)Gal3S(b1-4)GlcNAc6S', 'Neu5Ac(a2-3)Gal(b1-4)GlcNAc'),
                            ('Gal2Me3Me4Me6Me(b1-4)Glc', 'Gal(b1-4)Glc')):
        assert advance(modified) == advance(plain) and font.place(modified)[0][0] == font.place(plain)[0][0]
    # Centered by the label's own advances: its middle is the symbol's, within the half unit an odd width leaves
    (symbol, _, given), *label = font.place('GlcNAc6S')
    span = sum(font.advances[g] for g, _, _ in label)
    assert abs(given + span / 2 - font.advances[symbol] / 2) <= 0.5
    # What GlycoDraw leaves out, -ol and an O before a capital, the label leaves out
    assert font.shape('GalNAc-ol')[0] == font.shape('GalNAc')[0] and advance('GalNAc-ol') == advance('GalNAc')
    assert not any(font.outline(g) for g in font.shape('GalNAc-ol')[1:])
    assert len(font.shape('Glc6OMe')) == len(font.shape('Glc6Me')) + 1 and advance('Glc6OMe') == advance('Glc')
    # Text without a symbol before it stays text, unmoved
    assert font.place('6S') == [(font.gid(c), 0, font.advances[font.gid(c)]) for c in '6S']


def test_greek_linkages_split_into_runs_of_their_own_still_bond():
    font = ttf.TTF(os.path.join(os.path.dirname(ttf.__file__), 'fonts', 'PyranovaSNFG-Regular.ttf'))
    # Shapers that itemize by script set Gal(β1-4)GlcNAc as Gal( | β1-4 | )GlcNAc: the middle run gets its brackets
    # back through multiple substitutions, the ( before it is the bond's empty start, and the ) after it its end
    assert font.shape('β1-4') == font.shape('(b1-4)') and font.shape('α2-3/6') == font.shape('(a2-3/6)')
    start, end = font.shape('Gal(')[-1], font.shape(')GlcNAc')[0]
    assert font.shape('Gal(')[0] == font.shape('Gal(b1-4)')[0] and font.advances[start] == font.advances[end] == 0
    split = font.shape('Gal(') + font.shape('β1-4') + font.shape(')GlcNAc')
    assert sum(font.advances[g] for g in split) == sum(font.advances[g] for g in font.shape('Gal(b1-4)GlcNAc'))
    # Greek in a sentence stays text, and so does a ( after a space
    assert font.shape('the α1-3 bond') == [font.gid(c) for c in 'the α1-3 bond']
    assert font.shape('angle (')[-1] == font.gid('(')


def test_a_chained_context_resumes_after_what_its_nested_ligature_made():
    # A context over two glyphs whose nested ligature joins them: the next match starts at the glyph after the ligature
    lookups = {0: (6, [([], [{1}, {2}], [], [(0, 1)])]), 1: (4, {1: [((2,), 9)]})}
    gids, i = [1, 2, 1, 2], 0
    while i < len(gids):
        i = ttf._substitute(lookups, 0, gids, i)
    assert gids == [9, 9]


def test_a_web_subset_holds_only_its_characters_and_reads_as_the_font(tmp_path):
    path = os.path.join(os.path.dirname(ttf.__file__), 'fonts', 'Pyranova-Regular.ttf')
    font, text = ttf.TTF(path), 'Neu5Ac(\u03b12-3)Gal \u00c4'
    sfnt, woff = ttf.subset_web(font, text, woff = False), ttf.subset_web(font, text)
    assert woff[:4] == b'wOFF' and len(woff) < len(sfnt) < 10000
    # Every table's checksum, and the font's own, as a browser's sanitizer checks them
    total = lambda blob: sum(struct.unpack('>%dI' % -(-len(blob) // 4), blob + b'\x00' * (-len(blob) % 4))) & 0xFFFFFFFF
    count = struct.unpack('>H', sfnt[4:6])[0]
    for i in range(count):
        tag, checksum, at, length = struct.unpack('>4sIII', sfnt[12 + 16 * i:28 + 16 * i])
        table = bytearray(sfnt[at:at + length])
        if tag == b'head':
            table[8:12] = b'\x00' * 4
        assert total(bytes(table)) == checksum
    assert total(sfnt) == 0xB1B0AFBA
    # The WOFF's tables inflate to the TrueType font's
    for i in range(count):
        tag, at, packed, length, checksum = struct.unpack('>4sIIII', woff[44 + 20 * i:64 + 20 * i])
        table = woff[at:at + packed]
        table = zlib.decompress(table) if packed < length else table
        assert table == sfnt[struct.unpack('>I', sfnt[20 + 16 * i:24 + 16 * i])[0]:][:length]
    (tmp_path / 'small.ttf').write_bytes(sfnt)
    small = ttf.TTF(str(tmp_path / 'small.ttf'))
    assert sorted(small.cmap) == sorted({ord(ch) for ch in text})
    assert all(small.width(small.gid(ch)) == font.width(font.gid(ch)) for ch in text)


def test_symbols_and_bond_are_drawn():
    img = _pixels(_canvas())
    assert img[:, :, 3].max() == 255
    assert (img[:, :, 3] > 0).sum() > 1000  # symbols, bond and label all carry ink


def test_shadow_adds_ink_without_touching_the_symbols():
    plain, shady = _pixels(_canvas()), _pixels(_canvas(shadow = True))
    assert (shady[:, :, 3] > 0).sum() > (plain[:, :, 3] > 0).sum()
    ink = plain[:, :, 3] == 255
    assert np.array_equal(shady[:, :, :3][ink], plain[:, :, :3][ink])


def test_sticker_wraps_the_ink_in_a_white_border():
    cut = _pixels(_canvas(sticker = True))
    plain = _pixels(_canvas())
    grown = (cut[:, :, 3] > 250) & (plain[:, :, 3] == 0)
    assert grown.sum() > 500  # a band of new opaque pixels outside the original ink
    assert np.all(cut[:, :, :3][grown] > 230)  # and that band is white


def test_sticker_bridges_the_gap_between_the_symbols():
    col = int((-50.0 + 150.0) * 3.0)  # halfway along the bond, where only the 4-point line carries ink
    plain, cut = _pixels(_canvas())[:, col, 3], _pixels(_canvas(sticker = True))[:, col, 3]
    rows = np.nonzero(cut > 250)[0]
    assert np.all(np.diff(rows) == 1)  # one contiguous band: the cut follows the bond instead of leaving islands
    assert np.ptp(rows) > np.ptp(np.nonzero(plain > 250)[0]) + 2 * 0.18 * 50.0 * 3.0 * 0.9


def test_sticker_edge_adds_a_darker_keyline():
    white, keyed = _pixels(_canvas(sticker = True)), _pixels(_canvas(sticker = {'edge': 3.0}))
    dark = lambda img: ((img[:, :, 3] > 250) & (img[:, :, :3].max(axis = 2) < 80)).sum()
    assert (keyed[:, :, 3] > 250).sum() > (white[:, :, 3] > 250).sum() + 1000  # keyline sits outside the white band
    assert dark(keyed) > 2 * dark(white)


def test_sticker_params_scale_with_symbol_size_and_accept_overrides():
    ops = _canvas().ops
    spec = pdfwrite.sticker_params(ops, True)
    assert spec['width'] == pytest.approx(0.18 * 50.0)  # 50-unit symbols in the fixture
    assert spec['color'] == (1.0, 1.0, 1.0) and spec['edge'] == 0.0
    assert pdfwrite.sticker_params(ops, {'width': 3.0, 'color': (0.0, 0.0, 0.0)})['width'] == 3.0
    assert pdfwrite.sticker_params(ops, False) is None


def test_sticker_casts_the_shadow_unless_told_otherwise():
    shadow, sticker = _canvas(sticker = True)._effects()
    assert shadow is not None and sticker is not None
    assert _canvas(sticker = {'shadow': False})._effects()[0] is None
    lifted = _pixels(_canvas(sticker = True))
    flat = _pixels(_canvas(sticker = {'shadow': False}))
    assert (lifted[:, :, 3] > 0).sum() > (flat[:, :, 3] > 0).sum() + 1000  # the shadow falls outside the cut


def test_ink_mask_grows_by_exactly_the_requested_amount():
    c = _canvas()
    flip = (1.0, 0.0, 0.0, -1.0, 0.0, float(c.height))
    w, h = int(c.width), int(c.height)
    tight = raster._ink_mask(c.ops, w, h, flip, symbols_only = False)
    grown = raster._ink_mask(c.ops, w, h, flip, grow = 8.0, symbols_only = False)
    assert (grown > 0.5).sum() > (tight > 0.5).sum()
    row = int(tight.sum(axis = 1).argmax())
    span = lambda m: np.ptp(np.nonzero(m[row] > 0.5)[0])
    assert span(grown) == pytest.approx(span(tight) + 16.0, abs = 2.0)  # 8 points on either side


def test_box_blur_is_three_moving_averages_per_axis():
    a = np.random.RandomState(0).rand(23, 31)
    for radius in (1, 2, 6):
        ref, k = a, 2 * radius + 1
        for _ in range(3):
            for axis in (0, 1):
                ref = np.apply_along_axis(lambda r: np.convolve(r, np.ones(k) / k, 'same'), axis, ref)
        assert np.allclose(raster.box_blur(a, radius), ref, rtol = 0, atol = 1e-6)


def test_round_joins_fill_the_whole_stroke_outline():
    # Left and right turns, sharp and shallow: with round caps and joins the stroke is exactly the distance field
    pts, hw = [(10.0, 10.0), (40.0, 30.0), (15.0, 45.0), (50.0, 55.0), (52.0, 20.0), (58.0, 19.0)], 6.0
    a = raster.coverage(raster._edges(raster.stroke_polys([pts], 2 * hw, 1, 1), True), 0, 0, 72, 72)
    px, py = np.meshgrid(np.arange(72) + 0.5, np.arange(72) + 0.5)
    dist = np.full(px.shape, np.inf)
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
        t = np.clip(((px - ax) * (bx - ax) + (py - ay) * (by - ay)) / ((bx - ax) ** 2 + (by - ay) ** 2), 0, 1)
        dist = np.minimum(dist, np.hypot(px - ax - t * (bx - ax), py - ay - t * (by - ay)))
    assert np.all(a[dist < hw - 0.75] > 0.99) and np.all(a[dist > hw + 0.75] < 0.01)


def test_convex_outlines_cover_what_the_stroke_pieces_cover():
    t = np.linspace(0, 2 * np.pi, 257)
    circle = list(zip((60.3 + 40 * np.cos(t)).tolist(), (60.7 + 40 * np.sin(t)).tolist()))
    circle[-1] = circle[0]
    square = [(20.0, 20.0), (100.0, 20.0), (100.0, 100.0), (20.0, 100.0), (20.0, 20.0)]
    spike = [(60.0, 5.0), (64.0, 110.0), (56.0, 110.0), (60.0, 5.0)]  # an apex past the miter limit is beveled
    seg = [(20.2, 30.1), (95.3, 80.7)]

    def both(sub, hw, cap, join, filled = False):
        a = raster._outline([sub], hw, cap, join, filled)
        b = raster._edges(raster.stroke_polys([sub], 2 * hw, cap, join) + ([sub] if filled else []), True)
        return raster.coverage(a, 0, 0, 130, 130, simple = True), raster.coverage(b, 0, 0, 130, 130)
    # Straight sides: the same region, exactly
    for sub, hw, cap, join, filled in [(square, 4, 0, 0, False), (square[::-1], 4, 0, 1, False),
                                       (square, 9, 0, 1, True),
                                       (spike, 2, 0, 0, False), (spike, 2, 0, 2, False), (seg, 4, 0, 0, False),
                                       (seg, 4, 2, 0, False)]:
        a, b = both(sub, hw, cap, join, filled)
        assert np.abs(a - b).max() < 1e-9
    # Curves and round ends: the same ink, minus what the overlapping pieces double-counted along their edges
    for sub, cap, join in [(circle, 0, 1), (circle, 0, 0), (seg, 1, 1), (seg + seg[:1], 1, 1), (seg + seg[:1], 1, 0)]:
        a, b = both(sub, 4, cap, join)
        assert a.sum() == pytest.approx(b.sum(), rel = 0.05) and a.sum() <= b.sum() + 0.5
    star = [(60 + (40 if i % 2 else 15) * np.cos(i * np.pi / 5), 60 + (40 if i % 2 else 15) * np.sin(i * np.pi / 5))
            for i in range(11)]
    small = [(x / 8 + 50, y / 8 + 50) for x, y in circle]
    back = [(60.0, 10.0), (60.0, 40.0), (60.0, 90.0), (60.0, 10.0)]
    # Out and back on a diagonal, collinear only up to rounding, so that it turns by 4e-16 less than pi
    diag = [(13.025 + (97.3 - 13.025) * s, 21.7 + (113.9 - 21.7) * s) for s in np.linspace(0, 1, 33).tolist()]
    diag.append(diag[0])
    with np.errstate(divide = 'raise', invalid = 'raise'):
        for subs, hw in [([star], 2), ([square, square], 2), ([square[:3]], 2), ([small], 6), ([back], 1), ([diag], 1)]:
            # concave, two subpaths, open, eroded away, out and back along one line: stroke_polys
            assert raster._outline(subs, hw, 1, 1) is None
    assert raster._convex(star) is None and raster._convex(back) is None and raster._convex(square[::-1]) is not None
    a = raster.coverage(raster._edges(raster.stroke_polys([back], 2, 0, 1), True), 0, 0, 130, 130)
    assert np.isfinite(a).all() and a[20:80, 59:61].min() > 0.4


def test_coverage_in_row_chunks_with_both_fill_rules():
    # 20000 pixels wide, so the sub-scanlines come in several chunks; an inner square, the same way round, is a hole
    # only under even-odd
    outer = [(10.0, 5.0), (19990.0, 5.0), (19990.0, 55.0), (10.0, 55.0)]
    inner = [(100.0, 20.0), (200.0, 20.0), (200.0, 40.0), (100.0, 40.0)]
    edges = raster._edges([outer, inner], True)
    assert raster.coverage(edges, 0, 0, 20000, 60).sum() == pytest.approx(19980 * 50)
    assert raster.coverage(edges, 0, 0, 20000, 60, even_odd = True).sum() == pytest.approx(19980 * 50 - 2000)
    assert raster.coverage(raster._edges([outer], True), 0, 0, 20000, 60, simple = True).sum() == pytest.approx(
        19980 * 50)


def test_gradient_concave_and_dashed_shapes_reach_the_png():
    svg = SNFG_SVG.replace('<defs>', '<defs><radialGradient id="g" cx="0.5" cy="0.5" r="0.5"><stop offset="0" '
                           'stop-color="#FF0000" /><stop offset="1" stop-color="#0000FF" /></radialGradient>').replace(
        '</g>', '<circle cx="20" cy="30" r="15" fill="url(#g)" /><path d="M-140,-40 L-120,-50 L-130,-30 L-110,-35 Z" '
        'fill="#FCC326" stroke="#000000" stroke-width="2.0" /><path d="M-140,45 L40,45" stroke="#000000" '
        'stroke-width="2.0" stroke-dasharray="10,10" fill="none" /></g>')
    c = _render_svg_to_pdf_canvas(svg, None)
    img = raster.render(c.ops, c.width, c.height, 2.0, 2.0, (1.0, 1.0, 1.0))
    assert img[170, 340, 0] > 240 and img[170, 340, 2] < 15  # the gradient's center
    assert img[200, 22:280].min() < 100 and (img[200, 22:280].min(axis = 1) > 200).sum() > 60  # dashes and gaps
    sticker = raster._ink_mask(c.ops, 400, 220, (2.0, 0.0, 0.0, -2.0, 0.0, 220.0), grow = 6.0, symbols_only = False)
    assert sticker[16:24, 30].max() > 0.99  # the concave quadrilateral, grown


def test_svg_output_carries_the_cut_layer():
    plain, cut = _canvas().to_svg(), _canvas(sticker = True).to_svg()
    assert 'feDropShadow' not in plain and 'stroke="#FFFFFF"' not in plain
    assert cut.count('<g filter=') == 1  # one shadow for the whole cut, not one per piece
    assert 'stroke="#FFFFFF"' in cut and cut.index('#FFFFFF') < cut.index('#FCC326')  # cut sits behind the ink


def test_svg_output_writes_shared_transform_and_cut_paint_once():
    plain, cut = _canvas().to_svg(), _canvas(sticker = True).to_svg()
    edged = _canvas(sticker = {'edge': 2.0}).to_svg()
    assert cut.split('\n')[1] == edged.split('\n')[1] == plain.split('\n')[1]  # the <svg> element: same size either way
    # The drawing's group applies the transform the shapes share; only the label, turned upright, keeps one (cut and ink).
    # So the cut's shadow is cast in the shapes' own unflipped space and falls down the page, as in the PNG and PDF
    assert cut.count('transform="matrix(') == 3 and '<g transform="matrix(1 0 0 1 ' in cut
    # A cut layer's group carries its paint, so its pieces carry only geometry and width
    assert cut.count('stroke="#FFFFFF"') == 1 and cut.count('fill="none"') == 2
    assert edged.count('<g fill=') == 2 and edged.count('<g filter=') == 1  # keyline and cut share one shadow


def test_svg_image_is_pixelated_and_has_no_vote_on_the_shared_transform():
    c = pdfwrite.Canvas(BytesIO(), pagesize = (100, 100))
    op = dict(c.state)
    op.update(kind = 'image', w = 1, h = 1, rgb = bytes(3), alpha = None, ctm = (50.0, 0.0, 0.0, 50.0, 0.0, 0.0))
    c.ops.append(op)
    assert 'image-rendering:pixelated' in c.to_svg() and '<g transform="matrix(1 0 0 -1 0 100)">' in c.to_svg()
    p = c.beginPath()
    p.moveTo(1.0, 1.0)
    p.lineTo(9.0, 1.0)
    p.lineTo(9.0, 9.0)
    p.close()
    c.drawPath(p, fill = 1, stroke = 0)
    svg = c.to_svg()
    assert '<g transform="matrix(1 0 0 -1 0 100)">' in svg and '<path d="M1 1L9 1L9 9Z" fill=' in svg


def test_svg_clip_rect_keeps_its_own_transform(tmp_path):
    simple_svg_to_png('<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20"><defs><clipPath id="k">'
                      '<rect width="5" height="20" transform="matrix(1 0 0 1 10 0)"/></clipPath></defs>'
                      '<rect width="20" height="20" fill="#FF0000" clip-path="url(#k)"/></svg>', tmp_path / "clip.png")
    c = pdfwrite.Canvas(None, pagesize = (1, 1))
    c.drawImage((tmp_path / "clip.png").read_bytes())
    h, w = c.ops[0]['h'], c.ops[0]['w']
    alpha = np.frombuffer(c.ops[0]['alpha'], np.uint8).reshape(h, w)
    assert alpha[h // 2, w * 12 // 20] == 255 and alpha[h // 2, w * 2 // 20] == 0


def test_pdf_to_svg_bytes_passes_effects_through():
    assert 'feDropShadow' in pdf_to_svg_bytes(SNFG_SVG, sticker = True)
    assert 'feDropShadow' not in pdf_to_svg_bytes(SNFG_SVG)


def test_pdf_sticker_layer_stays_vector(tmp_path):
    plain, cut = tmp_path / "plain.pdf", tmp_path / "cut.pdf"
    convert_svg_to_pdf(SNFG_SVG, str(plain))
    convert_svg_to_pdf(SNFG_SVG, str(cut), sticker = True)
    streams = lambda p: b''.join(_inflate(part.split(b'\nendstream')[0]) for part in p.read_bytes().split(b'stream\n')[1:])
    plain_ops, cut_ops = streams(plain), streams(cut)
    assert b'1 1 1 rg' in cut_ops and b'1 J 1 j' in cut_ops  # white cut painted with round joins, as real path ops
    assert b'1 1 1 rg' not in plain_ops
    assert b'/Shadow' in cut.read_bytes()  # only the blurred shadow is rasterized


def test_png_records_its_resolution():
    png = convert_svg_to_png(SNFG_SVG, None, scale = 300 / 72, return_bytes = True)
    i = png.index(b'pHYs')
    assert round(int.from_bytes(png[i + 4:i + 8], 'big') * 0.0254) == 300 and png[i + 12] == 1  # pixels per metre


def test_draw_image_undoes_every_png_filter():
    rng = np.random.RandomState(0)
    chunk = lambda tag, body: struct.pack('>I', len(body)) + tag + body + struct.pack('>I', zlib.crc32(tag + body))
    png = lambda head, raw: (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', *head))
                             + chunk(b'IDAT', raw[:9]) + chunk(b'IDAT', raw[9:]) + chunk(b'IEND', b''))
    c = pdfwrite.Canvas(None, pagesize = (10, 10))
    for ctype, bpp in ((0, 1), (2, 3), (4, 2), (6, 4)):
        # Five rows of noise, then ten of few levels, where Paeth's tie-breaking order decides
        src = np.vstack([rng.randint(0, 256, (5, 3 * bpp)), rng.randint(0, 4, (10, 3 * bpp)) * 85])
        rows, prev = [], np.zeros(3 * bpp, dtype = int)
        # Row r uses filter r (None, Sub, Up, Average, Paeth, then Paeth), predicted from its unfiltered neighbors
        for r, row in enumerate(src):
            left = np.concatenate([np.zeros(bpp, dtype = int), row[:-bpp]])
            corner = np.concatenate([np.zeros(bpp, dtype = int), prev[:-bpp]])
            p = left + prev - corner
            paeth = np.where((abs(p - left) <= abs(p - prev)) & (abs(p - left) <= abs(p - corner)), left,
                             np.where(abs(p - prev) <= abs(p - corner), prev, corner))
            pred = (0, left, prev, (left + prev) // 2, paeth)[min(r, 4)]
            rows.append(bytes([min(r, 4)]) + ((row - pred) % 256).astype(np.uint8).tobytes())
            prev = row
        c.drawImage(png((3, 15, 8, ctype, 0, 0, 0), zlib.compress(b''.join(rows))))
        op, px = c.ops[-1], src.reshape(15, 3, bpp).astype(np.uint8)
        assert (op['kind'], op['w'], op['h']) == ('image', 3, 15)
        assert op['rgb'] == (px[:, :, :3] if bpp > 2 else px[:, :, :1].repeat(3, axis = 2)).tobytes()
        assert op['alpha'] == (px[:, :, -1].tobytes() if bpp in (2, 4) else None)
    # Paletted, interlaced and 16-bit PNGs, and anything that is no PNG, are skipped rather than drawn wrong
    for head in ((3, 5, 8, 3, 0, 0, 0), (3, 5, 8, 2, 0, 0, 1), (3, 5, 16, 2, 0, 0, 0)):
        c.drawImage(png(head, zlib.compress(bytes(100))))
    c.drawImage(b'GIF89a')
    assert len(c.ops) == 4


def test_embedded_png_images_reach_png_and_pdf(tmp_path):
    chunk = lambda tag, body: struct.pack('>I', len(body)) + tag + body + struct.pack('>I', zlib.crc32(tag + body))
    png = lambda px: base64.b64encode(
        b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', 2, 2, 8, 6, 0, 0, 0))
        + chunk(b'IDAT', zlib.compress(b''.join(b'\x00' + r.tobytes() for r in px))) + chunk(b'IEND', b'')).decode()
    rgba = np.array([[[230, 30, 40, 255], [20, 160, 60, 255]], [[30, 60, 200, 255], [250, 200, 0, 128]]], np.uint8)
    opaque = rgba.copy()
    opaque[:, :, 3] = 255
    # matplotlib wraps its base64 across lines; the second image is clipped away entirely, the JPEG is skipped
    b64 = png(rgba)
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="40" height="40">'
           '<defs><clipPath id="k"><rect x="0" y="0" width="5" height="5"/></clipPath></defs>'
           '<image x="10" y="10" width="20" height="20" xlink:href="data:image/png;base64,%s\n%s"/>'
           '<image x="10" y="10" width="20" height="20" clip-path="url(#k)" xlink:href="data:image/png;base64,%s"/>'
           '<image x="0" y="0" width="40" height="40" xlink:href="data:image/jpeg;base64,/9j/"/></svg>'
           % (b64[:20], b64[20:], png(opaque)))
    simple_svg_to_png(svg, tmp_path / "fig.png")
    c = pdfwrite.Canvas(None, pagesize = (1, 1))
    c.drawImage((tmp_path / "fig.png").read_bytes())
    out = np.frombuffer(c.ops[0]['rgb'], np.uint8).reshape(c.ops[0]['h'], c.ops[0]['w'], 3)
    alpha = np.frombuffer(c.ops[0]['alpha'], np.uint8).reshape(out.shape[:2])
    # Page units 15 and 25 are the centers of the four image pixels, at 300 dpi; the first image row is its top
    at = lambda u: int(u * 300 / 72)
    for (i, j), (y, x) in zip(np.ndindex(2, 2), ((15, 15), (15, 25), (25, 15), (25, 25))):
        assert out[at(y), at(x)] == pytest.approx(rgba[i, j, :3], abs = 1)
        assert alpha[at(y), at(x)] == pytest.approx(rgba[i, j, 3], abs = 1)
    assert alpha[at(5), at(5)] == 0
    simple_svg_to_pdf(svg, tmp_path / "fig.pdf")
    data = (tmp_path / "fig.pdf").read_bytes()
    streams = [_inflate(part.split(b'\nendstream')[0]) for part in data.split(b'stream\n')[1:]]
    assert b'/Im0 Do' in b''.join(streams) and b'/Im1 Do' in b''.join(streams)
    # Both images become XObjects, but only the translucent one needs a soft mask
    assert data.count(b'/Subtype /Image') == 3 and data.count(b'/SMask') == 1
    # Their rows come filtered as in a PNG, by None or Up
    assert data.count(b'/Predictor 15') == 3

    def rows(stream, stride):
        out, prev = [], np.zeros(stride, np.uint8)
        for r in range(len(stream) // (stride + 1)):
            line = np.frombuffer(stream[r * (stride + 1) + 1:(r + 1) * (stride + 1)], np.uint8)
            prev = line + prev if stream[r * (stride + 1)] == 2 else line.copy()
            out.append(prev.tobytes())
        return b''.join(out)
    assert rgba[:, :, :3].tobytes() in [rows(s, 6) for s in streams if len(s) == 14]
    assert rgba[:, :, 3].tobytes() in [rows(s, 2) for s in streams if len(s) == 6]


def test_labels_never_read_right_to_left():
    for turn in (0, 45, 90, 135, 180, 225, 270, 315):
        c = _render_svg_to_pdf_canvas(SNFG_SVG.replace('rotate(0 ', 'rotate(%d ' % turn), None)
        assert all(op['ctm'][0] > -1e-6 for op in c.ops if op['kind'] == 'text')


def test_ring_label_at_the_origin_is_drawn():
    carrier = '<path d="M-50,0 L50,0" stroke-width="0" id="d1" />\n</defs>'
    label = ('<text font-size="15.0" fill="#000000" text-anchor="middle"><textPath xlink:href="#d1" startOffset="50%">'
             '<tspan dy="0.5em">Lf</tspan></textPath></text>\n</g>')
    svg = SNFG_SVG.replace('</defs>', carrier).replace('</g>', label)
    texts = [op for op in _render_svg_to_pdf_canvas(svg, None).ops if op['kind'] == 'text']
    assert [op['text'] for op in texts] == ['b3', 'L', 'f']
    # The furanose f is set in the italic of the label's own family, upright in its frame
    assert texts[2]['font'] == svgin.italic_of(texts[1]['font']) == font_to_use + '-Italic'
    assert texts[2]['ttf'].mac_style & 2 and texts[2]['ctm'][2] == 0
    # A lone f's ink sits where the upright f's would, centered on its symbol; a family without an italic face leans
    # its upright f by Century Gothic Italic's angle instead
    lone = svg.replace('>Lf<', '>f<')
    f = next(op for op in _render_svg_to_pdf_canvas(lone, None).ops if op.get('text') == 'f')
    italic = pdfmetrics.fonts.pop(font_to_use + '-Italic')
    try:
        leaned = next(op for op in _render_svg_to_pdf_canvas(lone, None).ops if op.get('text') == 'f')
    finally:
        pdfmetrics.fonts[italic.name] = italic
    assert leaned['font'] == font_to_use and leaned['ctm'][2] == pytest.approx(math.tan(math.radians(7.6)))
    middle = lambda t: (lambda xs: (min(xs) + max(xs)) / 2 / t.units_per_em * 15.0)(
        [a[i] for _, a in t.outline(t.gid('f')) for i in range(0, len(a), 2)])
    upright = leaned['ctm'][4] + svgin.ITALIC * 15.0 / 2
    assert f['ctm'][4] + middle(f['ttf']) == pytest.approx(upright + middle(leaned['ttf']))


def test_svgdraw_writes_what_drawsvg_wrote():
    d = svgdraw.Drawing(200, 110, origin = (-150.0, -55.0))
    g = svgdraw.Group(transform = 'rotate(0 -50.0 0.0)')
    bond = svgdraw.Path(stroke_width = 4.0, stroke = '#000000').M(-100, 0).L(0, 0)
    g.append(bond)
    g.append(svgdraw.Text('b 3', 20.0, path = bond, text_anchor = 'middle', fill = '#000000', valign = 'middle',
                          line_offset = -0.5))
    g.append(svgdraw.Rectangle(-25.0, -25.0, 50, 50, fill = '#FCC326', stroke_width = 2.0, stroke = '#000000'))
    g.append(svgdraw.Circle(-100, 0, 25.0, fill = '#0090BC', stroke_width = 2.0, stroke = '#000000'))
    d.append(g)
    assert d.as_svg() == SNFG_SVG


def test_svgdraw_defs_duplicates_and_text_forms():
    # Expected output is what drawsvg 2.4 writes for the same calls
    d = svgdraw.Drawing(10, 10, id_prefix = 'g_')
    carrier = svgdraw.Path().M(0, 0).L(1, 1)
    glow = svgdraw.RadialGradient(1, 2, 3)
    glow.add_stop(0, 'red', opacity = 0.5)
    twice, own = svgdraw.Circle(0, 0, 1), svgdraw.Circle(0, 0, 2, id = 'own')
    shape = svgdraw.Lines(0, 0, 1, 1, 2, 0, close = True).C(1, 2, 3, 4, 5, 6)
    d.append(svgdraw.Group([svgdraw.Text('A&B', 5, path = carrier, text_anchor = 'end', line_offset = -3.15),
                            svgdraw.Text('f', 5, path = carrier, center = True), svgdraw.Text('', 5, path = carrier),
                            svgdraw.Text('a\nb', 5, 1, 2), svgdraw.Text('c', 5, 1, 2, center = True),
                            svgdraw.Circle(1, 2, 3, fill = glow), twice, twice, own, own, shape]))
    assert d.as_svg() == """<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
     width="10" height="10" viewBox="0 0 10 10">
<defs>
<path d="M0,0 L1,1" id="g_0" />
<radialGradient cx="1" cy="2" r="3" gradientUnits="userSpaceOnUse" id="g_1">
<stop offset="0" stop-color="red" stop-opacity="0.5" />
</radialGradient>
</defs>
<g>
<text font-size="5" text-anchor="end"><textPath xlink:href="#g_0" startOffset="100%">
<tspan dy="-3.15em" dx="-1">A&amp;B</tspan>
</textPath></text>
<text font-size="5" text-anchor="middle"><textPath xlink:href="#g_0" startOffset="50%">
<tspan dy="0.5em">f</tspan>
</textPath></text>
<text font-size="5"><textPath xlink:href="#g_0"></textPath></text>
<text x="1" y="2" font-size="5"><tspan x="1" dy="0em">a</tspan><tspan x="1" dy="1em">b</tspan></text>
<text x="1" y="2" font-size="5" text-anchor="middle" dominant-baseline="central">c</text>
<circle cx="1" cy="2" r="3" fill="url(#g_1)" />
<circle cx="0" cy="0" r="1" id="g_2" />
<use xlink:href="#g_2" />
<circle cx="0" cy="0" r="2" id="own" />
<use xlink:href="#own" />
<path d="M0,0 L1,1 L2,0 Z C1,2,3,4,5,6" />
</g>
</svg>"""
    assert d.all_elements() == d.elements and len(_render_svg_to_pdf_canvas(d.as_svg(), None).ops) > 0


def _image_op(w, h, ctm, alpha = None, fill_alpha = 1.0):
    # A page's display list holding one image, with a color per pixel from its position
    rgb = np.dstack([np.arange(w * h).reshape(h, w) % 251, np.arange(w * h).reshape(h, w) % 241,
                     np.arange(w * h).reshape(h, w) % 239]).astype(np.uint8)
    c = pdfwrite.Canvas(BytesIO(), pagesize = (100, 100))
    op = dict(c.state)
    op.update(kind = 'image', w = w, h = h, rgb = rgb.tobytes(), alpha = None if alpha is None else alpha.tobytes(),
              ctm = ctm, fill_alpha = fill_alpha)
    return op, rgb


def _rotated_route(op, scale):
    # A rotation too small to move a pixel takes the general route, which the upright one has to agree with
    tilted = dict(op)
    a, b, c, d, e, f = op['ctm']
    tilted['ctm'] = (a, 1e-11, 1e-11, d, e, f)
    return raster.render([tilted], 100, 100, scale, scale, (1.0, 1.0, 1.0))


@pytest.mark.parametrize('ctm, scale', [((50.0, 0.0, 0.0, 50.0, 10.0, 20.0), 1.0),  # on the output's grid
                                        ((37.31, 0.0, 0.0, 61.73, 10.1, 20.4), 2.0),  # stretched
                                        ((-40.0, 0.0, 0.0, 40.0, 60.0, 20.0), 1.0),  # mirrored
                                        ((40.0, 0.0, 0.0, -40.0, 20.0, 70.0), 1.0),
                                        ((300.0, 0.0, 0.0, 300.0, -100.0, -100.0), 1.0)])  # past the page
@pytest.mark.parametrize('kind', ['opaque', 'dense', 'sparse', 'clear', 'half'])
def test_upright_image_route_matches_general_route(ctm, scale, kind):
    w, h = 50, 50
    rng = np.random.default_rng(0)
    alpha = {'opaque': None, 'half': None, 'dense': rng.integers(0, 256, (h, w)).astype(np.uint8),
             'sparse': (rng.random((h, w)) < 0.05) * rng.integers(1, 256, (h, w)).astype(np.uint8),
             'clear': np.zeros((h, w), np.uint8)}[kind]
    op, _ = _image_op(w, h, ctm, alpha = alpha, fill_alpha = 0.5 if kind == 'half' else 1.0)
    fast = raster.render([op], 100, 100, scale, scale, (1.0, 1.0, 1.0))
    assert np.abs(fast.astype(int) - _rotated_route(op, scale).astype(int)).max() <= 1


def test_image_on_grid_copies_its_pixels():
    op, rgb = _image_op(30, 20, (30.0, 0.0, 0.0, 20.0, 5.0, 7.0))
    out = raster.render([op], 100, 100, 1.0, 1.0, (1.0, 1.0, 1.0))
    assert (out[100 - 27:100 - 7, 5:35] == rgb).all() and (out[:100 - 27] == 255).all()


def test_image_entirely_off_the_page_or_transparent():
    op, _ = _image_op(10, 10, (10.0, 0.0, 0.0, 10.0, 200.0, 200.0))
    assert (raster.render([op], 100, 100, 1.0, 1.0, (1.0, 1.0, 1.0)) == 255).all()
    op, _ = _image_op(10, 10, (10.0, 0.0, 0.0, 10.0, 5.0, 5.0), fill_alpha = 0.0)
    assert (raster.render([op], 100, 100, 1.0, 1.0, (1.0, 1.0, 1.0)) == 255).all()


@pytest.mark.parametrize('coords', [(0.0, 10.0, 0.0, 90.0), (10.0, 0.0, 90.0, 0.0), (10.0, 10.0, 90.0, 90.0),
                                    (50.0, 50.0, 50.0, 50.0)])
def test_linear_gradient_along_an_axis(coords):
    c = pdfwrite.Canvas(BytesIO(), pagesize = (100, 100))
    c.setFillGradient('linear', coords, [(0.0, (1.0, 0.0, 0.0, 1.0)), (1.0, (0.0, 0.0, 1.0, 1.0))])
    c.rect(10, 10, 80, 80, fill = 1, stroke = 0)
    upright = c.ops[0]
    tilted = dict(upright, ctm = (1.0, 1e-11, 1e-11, 1.0, 0.0, 0.0))
    fast = raster.render([upright], 100, 100, 2.0, 2.0, (1.0, 1.0, 1.0))
    assert np.abs(fast.astype(int) - raster.render([tilted], 100, 100, 2.0, 2.0, (1.0, 1.0, 1.0)).astype(int)).max() <= 1


def test_large_path_coverage_matches_by_band():
    # Enough rows to take several bands, computed in threads; each band's result must not depend on the others
    t = np.linspace(0.0, 40.0, 400)
    subs = [list(zip((t * 40.0).tolist(), (1000.0 + 900.0 * np.sin(t)).tolist()))]
    edges = raster._edges(raster.stroke_polys(subs, 8.0, 1, 1), True)
    whole = raster.coverage(edges, 0, 0, 1700, 2000)
    assert whole.shape == (2000, 1700)
    tops = [raster.coverage(edges, 0, y, 1700, 100) for y in (0, 1000, 1900)]
    for y, part in zip((0, 1000, 1900), tops):
        assert np.array_equal(whole[y:y + 100], part)


def _star(n, r):
    return [[(1000 + r * math.cos(k * n * math.pi / 5), 1000 + r * math.sin(k * n * math.pi / 5)) for k in range(6)]]


@pytest.mark.parametrize('shape', ['stroke', 'clipped', 'ring', 'star_nonzero', 'star_even_odd', 'two_rings', 'disc'])
def test_sparse_coverage_equals_the_whole_array(shape):
    # Thin ink over a large box comes back as its covered pixels, which must be exactly the array's nonzero ones
    t = np.linspace(0.0, 40.0, 400)
    line = [list(zip((50.0 + t * 45.0).tolist(), (1000.0 + 900.0 * np.sin(t)).tolist()))]
    ring = raster._arc(1000, 1000, 900)
    simple, even_odd, box = False, False, (0, 0, 1900, 2000)
    if shape in ('stroke', 'clipped'):
        edges = raster._edges(raster.stroke_polys(line, 6.0, 1, 1), True)
        # A box that ends before the ink does clips its crossings to its right side
        box = (0, 0, 1900, 2000) if shape == 'stroke' else (37, 13, 1500, 1900)
    elif shape == 'ring':
        edges, simple = raster._outline([ring + [ring[0]]], 4.0, 1, 1), True
    elif shape == 'disc':
        edges, simple = raster._edges([ring], True), True
    elif shape == 'two_rings':
        edges = raster._edges(raster.stroke_polys([ring + [ring[0]], raster._arc(1000, 1000, 500)[::-1]], 9.0, 0, 0),
                              True)
    else:
        edges, even_odd = raster._edges(_star(4, 950), True), shape == 'star_even_odd'
    whole = raster.coverage(edges, *box, even_odd, simple)
    found = raster.coverage(edges, *box, even_odd, simple, True)
    if shape == 'disc':
        # Mostly covered, so the whole array comes back
        assert isinstance(found, np.ndarray) and np.array_equal(found, whole)
        return
    ys, xs, v = found
    assert len(ys) == np.count_nonzero(whole) and len(set((ys * box[2] + xs).tolist())) == len(ys)
    assert np.array_equal(whole[ys, xs], v)


def test_sparse_coverage_paints_the_same_pixels():
    t = np.linspace(0.0, 40.0, 400)
    c = pdfwrite.Canvas(BytesIO(), pagesize = (500, 500))
    c.setStrokeColorRGB(0.1, 0.5, 0.6, alpha = 0.3)
    c.setLineWidth(3.0)
    p = c.beginPath()
    p.moveTo(10, 250)
    for x, y in zip(10 + t * 12, 250 + 220 * np.sin(t)):
        p.lineTo(x, y)
    c.drawPath(p, fill = 0, stroke = 1)
    sparse = raster.render(c.ops, 500, 500, 4.0, 4.0, (1.0, 1.0, 1.0))
    with patch.object(raster, 'SPARSE_MIN', 1 << 40):
        assert np.array_equal(sparse, raster.render(c.ops, 500, 500, 4.0, 4.0, (1.0, 1.0, 1.0)))


def test_a_layer_goes_under_the_drawing():
    c = pdfwrite.Canvas(BytesIO(), pagesize = (10, 10))
    c.setFillColorRGB(1.0, 0.0, 0.0)
    c.rect(0, 0, 5, 10, fill = 1, stroke = 0)
    # Half-transparent blue over the whole page, as premultiplied planes, from the third row and second column on
    planes = np.zeros((4, 10, 10), np.float32)
    planes[2], planes[3] = 0.5, 0.5
    got = raster.render(c.ops, 10, 10, 1.0, 1.0, (1.0, 1.0, 1.0), under = lambda: (2, 1, planes))
    assert tuple(got[5, 2]) == (255, 0, 0) and tuple(got[0, 7]) == (255, 255, 255)
    assert tuple(got[5, 7]) == (128, 128, 255) and tuple(got[1, 7]) == (255, 255, 255)
    # A layer reaching past the page is cut to it, and nothing at all is the same as no layer
    assert raster.render(c.ops, 10, 10, 1.0, 1.0, None, under = (-3, 8, planes)).shape == (10, 10, 4)
    assert np.array_equal(raster.render(c.ops, 10, 10, 1.0, 1.0, None, under = lambda: None),
                          raster.render(c.ops, 10, 10, 1.0, 1.0, None))


@pytest.mark.parametrize('size', [(40, 30), (1400, 900)])
def test_png_roundtrip_small_and_threaded(size):
    # A large image goes through zlib in pieces, which has to stay one valid stream
    w, h = size
    arr = (np.arange(w * h * 3).reshape(h, w, 3) % 251).astype(np.uint8)
    png = raster.encode_png(arr)
    pos, idat = 8, []
    while pos < len(png):
        n, tag = struct.unpack('>I4s', png[pos:pos + 8])
        if tag == b'IDAT':
            idat.append(png[pos + 8:pos + 8 + n])
        pos += 12 + n
    raw = zlib.decompress(b''.join(idat))
    assert len(raw) == h * (w * 3 + 1) and set(raw[::w * 3 + 1]) <= {0, 2}
    c = pdfwrite.Canvas(None, pagesize = (1, 1))
    c.drawImage(png)
    assert c.ops[0]['rgb'] == arr.tobytes()


def test_png_filters_each_band_by_what_packs_smaller():
    # A soft blur packs far smaller as differences to the row above, noise as it is
    y, x = np.mgrid[:600, :800]
    smooth = (128 + 100 * np.sin(x / 50.0) * np.cos(y / 70.0))[..., None].repeat(3, axis = 2).astype(np.uint8)
    noise = np.random.default_rng(0).integers(0, 256, (600, 800, 3), dtype = np.uint8)
    for arr, kind in ((smooth, 2), (noise, 0)):
        png = raster.encode_png(arr)
        raw = zlib.decompress(png[png.index(b'IDAT') + 4:png.index(b'IEND') - 8])
        assert set(raw[::800 * 3 + 1]) == {kind}
    assert len(raster.encode_png(smooth)) < 0.95 * len(zlib.compress(smooth.tobytes(), 6))


def _pdf_streams(data):
    return [zlib.decompress(m.group(1)) for m in re.finditer(rb'stream\n(.*?)\nendstream', data, re.S)
            if m.group(1)[:1] == b'\x78']


@pytest.mark.parametrize('fill, stroke, even_odd, paint', [(1, 0, False, b'f'), (1, 1, False, b'B'), (0, 1, False, b'S'),
                                                           (1, 1, True, b'B*'), (1, 0, True, b'f*')])
def test_markers_are_one_form_in_pdf(fill, stroke, even_odd, paint):
    target = BytesIO()
    c = pdfwrite.Canvas(target, pagesize = (100, 100))
    c.state['even_odd'] = even_odd
    c.setFillColorRGB(0.5, 0.25, 0.75, alpha = 0.5)
    c.setStrokeColorRGB(0.1, 0.2, 0.3)
    c.setLineWidth(2.0)
    p = c.beginPath()
    p.moveTo(-1.0, -1.0)
    p.lineTo(1.0, -1.0)
    p.lineTo(0.0, 1.0)
    p.close()
    c.drawMarkers(p, [10.0, 20.5], [30.0, 40.25], fill = fill, stroke = stroke)
    # A second batch of the same marker shares the form, an empty one draws nothing
    c.drawMarkers(p, [50.0], [60.0], fill = fill, stroke = stroke)
    c.drawMarkers(c.beginPath(), [50.0], [60.0])
    c.save()
    data = target.getvalue()
    assert data.count(b'/Subtype /Form') == 1
    streams = _pdf_streams(data)
    page = next(s for s in streams if b'Do Q' in s)
    assert page.count(b'/M0 Do') == 3 and b'q 1 0 0 1 20.5 40.25 cm /M0 Do Q' in page
    # The paint operator belongs to the form alone: on the page there is no path left for it to paint
    assert b'Do Q\n' + paint + b'\n' not in page
    form = next(s for s in streams if s.endswith(b'\n' + paint))
    assert form.startswith(b'-1 -1 m')
    margin = 10 if stroke else 0
    assert ('/BBox [%d %d %d %d]' % (-1 - margin, -1 - margin, 1 + margin, 1 + margin)).encode() in data


def test_shape_too_thin_to_cross_a_sub_scanline_draws_nothing():
    c = pdfwrite.Canvas(BytesIO(), pagesize = (10, 10))
    c.setFillColorRGB(0.0, 0.0, 0.0)
    p = c.beginPath()
    p.moveTo(1.0, 5.01)
    p.lineTo(9.0, 5.01)
    p.lineTo(9.0, 5.02)
    p.lineTo(1.0, 5.02)
    p.close()
    c.drawPath(p, fill = 1, stroke = 0)
    assert not raster.render(c.ops, 10, 10)[:, :, 3].any()


def test_image_alpha_only_gets_a_mask_when_it_has_transparency():
    for alpha, masks in ((bytes([255]) * 4, 0), (bytes([255, 255, 255, 3]), 1), (None, 0)):
        target = BytesIO()
        c = pdfwrite.Canvas(target, pagesize = (10, 10))
        op = dict(c.state)
        op.update(kind = 'image', w = 2, h = 2, rgb = bytes(12), alpha = alpha, ctm = (10.0, 0.0, 0.0, 10.0, 0.0, 0.0))
        c.ops.append(op)
        c.save()
        assert target.getvalue().count(b'/SMask') == masks


def test_very_large_page_compresses_at_a_lower_level():
    # Both levels give a valid stream; only the small page keeps level 9, so that GlycoDraw's PDFs stay byte-identical
    target = BytesIO()
    c = pdfwrite.Canvas(target, pagesize = (100, 100))
    p = c.beginPath()
    p.moveTo(0.0, 0.0)
    for i in range(120000):
        p.lineTo(i % 97 + 0.25, i % 89 + 0.5)
    c.drawPath(p, fill = 0, stroke = 1)
    c.save()
    assert len(_pdf_streams(target.getvalue())[0]) > 1 << 20


def test_a_page_of_millions_of_pixels_converts_in_parts_alike():
    c = pdfwrite.Canvas(BytesIO(), pagesize = (300, 300))
    c.setFillGradient('radial', (150, 150, 200), [(0.0, (0.9, 0.2, 0.1, 0.9)), (1.0, (0.1, 0.3, 0.8, 0.4))])
    c.rect(0, 0, 300, 300, fill = 1, stroke = 0)
    for background in ((1.0, 1.0, 1.0), None):
        parts = raster.render(c.ops, 300, 300, 4.0, 4.0, background)
        with patch.object(raster, 'THREADS', 1):
            assert np.array_equal(parts, raster.render(c.ops, 300, 300, 4.0, 4.0, background))


def _strokes_page(size, together, path, widths, alphas, dash = None, clip = None):
    """A path stroked at several widths, as one strokes op or as a stroke per width, rendered at 2x on white."""
    c = pdfwrite.Canvas(BytesIO(), pagesize = (size, size))
    c.setStrokeColorRGB(0.2, 0.5, 0.7)
    c.setLineCap(1)
    c.setLineJoin(1)
    c.setDash(dash)
    c.state['clip'] = clip
    p = c.beginPath()
    p.moveTo(*path[0])
    for x, y in path[1:]:
        p.lineTo(x, y)
    if together:
        c.drawStrokes(p, widths, alphas)
    else:
        for w, a in zip(widths, alphas):
            c.setLineWidth(w)
            c.setStrokeColorRGB(0.2, 0.5, 0.7, alpha = a)
            c.drawPath(p, fill = 0, stroke = 1)
    return c.ops, raster.render(c.ops, size, size, 2.0, 2.0, (1.0, 1.0, 1.0))


@pytest.mark.parametrize('size, dash', [(400, None), (400, (6, 3)), (40, None)])
def test_strokes_blend_once_as_strokes_painted_in_turn(size, dash):
    # A glow's strokes of one color over each other: over a large page as covered pixels, dashed through the stroke
    # pieces, and over a small box as a whole array
    wave = [(size * (0.05 + 0.9 * i / 39), size * (0.5 + 0.35 * math.sin(i / 4))) for i in range(40)]
    widths, alphas = [8.4, 5.4, 3.2, 2.0], [0.06, 0.1, 0.2, 1.0]
    ops, together = _strokes_page(size, True, wave, widths, alphas, dash = dash)
    assert [op['kind'] for op in ops] == ['strokes']
    _, apart = _strokes_page(size, False, wave, widths, alphas, dash = dash)
    assert np.abs(together.astype(int) - apart.astype(int)).max() <= 1 and (together < 250).sum() > 1000


def test_strokes_that_cover_most_of_their_box_or_nothing():
    # One thick segment fills most of its box, which blends as one slice; it strokes into a capsule
    seg = [(2.0, 10.0), (18.0, 10.0)]
    _, together = _strokes_page(20, True, seg, [16.0, 10.0], [0.3, 1.0])
    _, apart = _strokes_page(20, False, seg, [16.0, 10.0], [0.3, 1.0])
    assert np.abs(together.astype(int) - apart.astype(int)).max() <= 1 and (together < 250).mean() > 0.5
    blank = np.full((40, 40, 3), 255, np.uint8)
    # No alpha, a clip that leaves nothing, a hairline between sub-scanlines, and an empty path draw nothing
    away = [((30, 30, 5, 5), (1, 0, 0, 1, 0, 0))]
    for widths, alphas, clip in (([4.0], [0.0], None), ([4.0], [1.0], away), ([0.01], [1.0], None)):
        assert np.array_equal(_strokes_page(20, True, seg, widths, alphas, clip = clip)[1], blank)
    c = pdfwrite.Canvas(BytesIO(), pagesize = (20, 20))
    c.drawStrokes(c.beginPath(), [1.0], [1.0])
    assert c.ops == []


def test_coverage_in_bands_on_threads_is_coverage_in_one_band(monkeypatch):
    # Rings of a crowd field, nested squares under both rules, and a wavy stroke, over a box of 3 million running sums
    rings = [[(100 + 60 * k + 700 * math.cos(t / 9), 450 + 60 * k + 380 * math.sin(t / 9)) for t in range(57)]
             for k in range(4)]
    wave = raster._edges(raster.stroke_polys([[(5 + 3 * i, 450 + 400 * math.sin(i / 7)) for i in range(300)]], 6, 1, 1),
                         True)
    cases = [(raster._edges(rings, True), True, False), (raster._edges(rings, True), False, False),
             (raster._edges(rings[:1], True), False, True), (wave, False, False)]
    found = [raster.coverage(e, 0, 0, 966, 900, odd, simple) for e, odd, simple in cases]
    monkeypatch.setattr(raster, 'DENSE_SPLIT', 1 << 40)
    for f, (e, odd, simple) in zip(found, cases):
        assert np.array_equal(f, raster.coverage(e, 0, 0, 966, 900, odd, simple)) and f.max() > 0.99
    x = np.concatenate([np.arange(0, 9, 0.125), np.random.default_rng(0).random(1000) * 1e6, [5e-324, 1e300]])
    assert np.array_equal(raster._mod2(x), x % 2.0)


def test_rectangles_cover_and_fill_exactly_as_the_running_sums_would(monkeypatch):
    # Bars, heat cells, and lines past, across, and on the pixel grid, opaque and translucent, clipped and not, some
    # large enough for a block filled at once, some too thin for one
    rng = np.random.default_rng(0)
    rects = []
    for k in range(400):
        x, y = np.sort(rng.random(2) * 300 - 20), np.sort(rng.random(2) * 300 - 20)
        if k % 3 == 0:
            x, y = np.round(x * 4) / 4, np.round(y * 4) / 4
        if k % 5 == 0:
            y[1] = y[0] + rng.random()
        rects.append(raster._edges([[(x[0], y[0]), (x[1], y[0]), (x[1], y[1]), (x[0], y[1])]], True))

    def drawn():
        img = raster.Image(260, 260)
        img.buf[:] = 0.5
        for k, e in enumerate(rects):
            img.paint(e, tuple(rng.random(3)), 1.0 if k % 2 else 0.2 + 0.7 * rng.random(), False,
                      (10.0, 10.0, 250.0, 240.0) if k % 4 == 0 else None, True)
        return img.buf, [raster.coverage(e, 0, 0, 260, 260, False, True) for e in rects]
    rng = np.random.default_rng(1)
    fast = drawn()
    monkeypatch.setattr(raster, '_rect', lambda *a: None)
    rng = np.random.default_rng(1)
    slow = drawn()
    assert np.array_equal(fast[0], slow[0]) and all(np.array_equal(a, b) for a, b in zip(fast[1], slow[1]))
    assert (fast[0][3] > 0.99).mean() > 0.3


def test_large_shapes_blend_a_plane_per_thread_as_all_planes_at_once(monkeypatch):
    # A disc fills most of its box and a slanted line little of its own, both well past PLANES_MIN pixels at 4x
    c = pdfwrite.Canvas(None, pagesize = (200, 200))
    c.setFillColorRGB(0.8, 0.3, 0.1, alpha = 0.7)
    c.circle(100, 100, 90, fill = 1, stroke = 0)
    c.setStrokeColorRGB(0.1, 0.4, 0.6, alpha = 0.8)
    c.setLineWidth(3)
    p = c.beginPath()
    p.moveTo(5, 10)
    p.lineTo(195, 190)
    c.drawPath(p, fill = 0, stroke = 1)
    threaded = raster.render(c.ops, 200, 200, 4.0, 4.0, (1.0, 1.0, 1.0))
    monkeypatch.setattr(raster, 'PLANES_MIN', 1 << 40)
    assert np.array_equal(threaded, raster.render(c.ops, 200, 200, 4.0, 4.0, (1.0, 1.0, 1.0)))
    assert (threaded < 250).mean() > 0.5


def _doc(body, size = 100):
    return ('<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="%d" height="%d" '
            'viewBox="0 0 %d %d">%s</svg>' % (size, size, size, size, body))


def _built(body):
    return svgin.build(_doc(body), None, (font_to_use, font_to_use + '-Bold'))


def _segments(op):
    return [seg[0] for seg in op['path']]


def test_rdkit_paths_are_drawn_as_they_stand():
    style = ('fill:none;fill-rule:evenodd;stroke:#FF0000;stroke-width:2.0px;stroke-linecap:%s;stroke-linejoin:%s;'
             'stroke-opacity:1')
    # A ring joint is an open polyline, whose closing edge used to paint a lump onto the bond
    joint = "<path d='M 10,10 L 50,10 L 50,50' style='%s' />" % (style % ('butt', 'miter'))
    op = _render_svg_to_pdf_canvas(_doc(joint), None).ops[-1]
    assert _segments(op) == ['m', 'l', 'l'] and (op['cap'], op['join']) == (0, 0) and op['line_width'] == 2.0
    # A hatch of a wedge is one segment: butt, as RDKit says, not a retraced capsule
    hatch = "<path d='M 10,10 L 50,10' style='%s' />" % (style % ('butt', 'miter'))
    assert _segments(_render_svg_to_pdf_canvas(_doc(hatch), None).ops[-1]) == ['m', 'l']
    # Only the line style named counts, and the other falls back to SVG's default
    capped = "<path d='M 10,10 L 50,10' style='fill:none;stroke:#000000;stroke-linecap:round' />"
    op = _render_svg_to_pdf_canvas(_doc(capped), None).ops[-1]
    assert (op['cap'], op['join']) == (1, 0)
    # GlycoDraw's elements have no style attribute and keep the closing rule
    plain = '<path d="M 10,10 L 50,10 L 50,50" stroke="#000000" fill="none" />'
    assert _segments(_render_svg_to_pdf_canvas(_doc(plain), None).ops[-1])[-1] == 'h'


def test_pdf_text_maps_each_glyph_to_the_character_people_type():
    # Century Gothic draws the hyphen and the soft hyphen with one glyph, and a ligature under a private character too
    font = ttf.TTF(os.path.join(os.path.dirname(ttf.__file__), 'fonts', 'Pyranova-Regular.ttf'))
    hyphen, fi = font.cmap[ord('-')], font.cmap[ord('f')]
    font.cmap = {0xAD: hyphen, 0xF001: fi, **font.cmap}
    found = zlib.decompress(pdfwrite._font_streams(font, (fi, hyphen))[2]).decode()
    assert '<%04X> <002D>' % hyphen in found and '<%04X> <0066>' % fi in found and '2 beginbfchar' in found


@pytest.mark.parametrize('last', [2, 4])
@pytest.mark.parametrize('h, w', [(1, 9), (9, 1), (7, 40), (40, 7), (150, 200), (200, 150)])
def test_png_filters_mixed_from_row_to_row_decode_at_any_shape(h, w, last):
    rng = np.random.default_rng(h)
    px, kinds = rng.integers(0, 256, (h, w, 4), np.uint8), rng.integers(0, last + 1, h)
    kinds[-1] = last
    full, rows = np.zeros((h + 1, w + 1, 4), int), b''
    full[1:, 1:] = px
    for r in range(h):
        a, b, c = full[r + 1, :-1], full[r, 1:], full[r, :-1]
        pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
        guess = (0, a, b, (a + b) // 2, np.where((pa <= pb) & (pa <= pc), a, np.where(pb <= pc, b, c)))[kinds[r]]
        rows += bytes([kinds[r]]) + ((full[r + 1, 1:] - guess) % 256).astype(np.uint8).tobytes()
    c = pdfwrite.Canvas(None, (10, 10))
    c.drawImage(b'\x89PNG\r\n\x1a\n' + raster._chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 6, 0, 0, 0))
                + raster._chunk(b'IDAT', zlib.compress(rows)) + raster._chunk(b'IEND', b''))
    assert c.ops[0]['rgb'] == px[:, :, :3].tobytes() and c.ops[0]['alpha'] == px[:, :, 3].tobytes()


def test_arcs_implicit_lines_and_named_colors_are_drawn():
    ops = _render_svg_to_pdf_canvas(_doc('<path d="M20,50 A30,30 0 0 1 80,50 Z" fill="red" />'
                                         '<path d="M10,10 90,10 90,90 Z" fill="rgb(0,0,255)" />'
                                         '<path d="M0,0 L9,9 L0,9" fill="black" /><path d="" fill="red" />'), None).ops
    assert _segments(ops[0]) == ['m', 'c', 'c', 'l', 'h'] and ops[0]['fill_rgb'] == (1, 0, 0)
    assert _segments(ops[1]) == ['m', 'l', 'l', 'l', 'h'] and ops[1]['fill_rgb'] == (0, 0, 1)
    assert len(ops) == 3 and ops[2]['fill_rgb'] == parse_color('black') == parse_color('no such color')
    assert parse_color('transparent') is None


def test_the_opacity_of_an_element_multiplies_that_of_its_fill_and_stroke():
    op = _render_svg_to_pdf_canvas(_doc('<circle cx="50" cy="50" r="30" fill="#FF0000" fill-opacity="0.5" '
                                        'style="opacity:0.5" stroke="#0000FF" stroke-width="2px" />'), None).ops[0]
    assert (op['fill_alpha'], op['stroke_alpha'], op['line_width']) == (0.25, 0.5, 2.0)


def test_gradients_fill_the_box_of_any_shape():
    stops = '<stop offset="0%" stop-color="#FF0000" /><stop offset="1" style="stop-color:#0000FF;stop-opacity:0.5" />'
    defs = ('<defs><linearGradient id="l">%s</linearGradient><radialGradient id="r" cx="50%%" cy="0.5" r="0.5">%s'
            '</radialGradient><radialGradient id="bare" /><radialGradient>%s</radialGradient></defs>' % ((stops, ) * 3))
    ops = _render_svg_to_pdf_canvas(_doc(
        defs + '<rect x="10" y="20" width="40" height="20" fill="url(#l)" /><ellipse cx="50" cy="50" rx="20" ry="10" '
        'fill="url(#r)" /><path d="M0,0 L30,0 L30,60 Z" fill="url(#r)" /><rect width="9" height="9" fill="url(#bare)" />'
        '<rect width="9" height="9" fill="url(#gone)" />'), None).ops
    # A gradient without stops, or that is not there, leaves nothing to draw
    assert [op['fill_grad'][:2] for op in ops] == [('linear', (10, 20, 50, 20)), ('radial', (50, 50, 20)),
                                                   ('radial', (15, 30, 30))]
    assert ops[0]['fill_grad'][2] == ((0.0, (1, 0, 0, 1)), (1.0, (0, 0, 1, 0.5))) and ops[2]['fill_alpha'] == 1


def test_a_label_starts_where_its_offset_says_and_never_past_the_end():
    def at(offset, path = 'M10,50 L10,50 L40,50 L90,50'):
        body = ('<defs><path id="p" d="%s" /></defs><text font-size="10"><textPath href="#p" startOffset="%s">x</textPath>'
                '</text><text><textPath href="#gone">y</textPath></text>' % (path, offset))
        op, = _render_svg_to_pdf_canvas(_doc(body), None).ops
        return op['ctm'][4]
    assert [at(v) for v in ('0', '50%', '12.5', '100%', '150%')] == pytest.approx([10, 50, 22.5, 90, 90])
    assert at('50%', 'M30,50') == at('10', 'M30,50') == 30


RDKIT_SVG = ('<svg xmlns="http://www.w3.org/2000/svg" width="60px" height="30px" viewBox="0 0 60 30">'
             "<rect style='opacity:1.0;fill:#FFFFFF;stroke:none' width='60.0' height='30.0' x='0.0' y='0.0'> </rect>"
             "<path class='bond-0' d='M 5.0,5.0 L 50.0,20.0' style='fill:none;fill-rule:evenodd;stroke:#0385AE;"
             "stroke-width:2.0px;stroke-linecap:butt;stroke-linejoin:miter;stroke-opacity:1' /></svg>")


def test_an_rdkit_drawing_converts_to_files_and_bytes_at_300_dpi(tmp_path):
    png, pdf = tmp_path / 'c.png', tmp_path / 'c.pdf'
    data = convert_svg_to_png(RDKIT_SVG, return_bytes = True, chem = True)
    assert struct.unpack('>II', data[16:24]) == (250, 125)
    assert convert_svg_to_png(RDKIT_SVG.encode(), png, chem = True) is None and png.read_bytes() == data
    assert convert_svg_to_pdf(RDKIT_SVG, pdf, chem = True) is None
    assert pdf.read_bytes() == glycorender.convert_chem_to_file(RDKIT_SVG, 'c.pdf', return_bytes = True)
    with pytest.raises(ValueError, match = 'Unsupported extension: gif'):
        glycorender.convert_chem_to_file(RDKIT_SVG, 'c.gif')
    with pytest.raises(ValueError, match = 'file_path must be provided'):
        glycorender.convert_chem_to_file(RDKIT_SVG)


def test_a_drawing_converts_to_files_at_any_size(tmp_path):
    png, pdf = tmp_path / 'd.png', tmp_path / 'd.pdf'
    convert_svg_to_png(SNFG_SVG, png, output_height = 55)
    assert struct.unpack('>II', png.read_bytes()[16:24]) == (100, 55)
    size = lambda **kw: struct.unpack('>II', convert_svg_to_png(SNFG_SVG, return_bytes = True, **kw)[16:24])
    assert (size(), size(output_width = 400), size(output_width = 400, output_height = 110), size(scale = 2)) == (
        (200, 110), (400, 220), (400, 110), (400, 220))
    held = convert_svg_to_pdf(SNFG_SVG, pdf, return_canvas = True)
    assert not pdf.exists()
    held.save()
    assert pdf.read_bytes()[:5] == b'%PDF-'
    with pytest.raises(ValueError, match = 'png_file_path must be provided'):
        convert_svg_to_png(SNFG_SVG)


def test_text_at_a_point_keeps_its_lines_and_its_centering():
    d = svgdraw.Drawing(100, 100)
    d.append(svgdraw.Text('Two\nlines', 20, 50, 40, text_anchor = 'middle', fill = '#C23537'))
    d.append(svgdraw.Text('H', 20, 50, 40, center = True))
    d.append(svgdraw.Text('H', 20, 50, 40))
    two, lines, centered, plain = _render_svg_to_pdf_canvas(d.as_svg(), None).ops
    assert (two['text'], lines['text']) == ('Two', 'lines') and two['fill_rgb'] == parse_color('#C23537')
    assert two['ctm'][5] - lines['ctm'][5] == pytest.approx(20) and two['ctm'][5] == plain['ctm'][5]
    # The middle of the line between ascent and descent, below which its baseline lies, comes to the point
    face = pdfmetrics.fonts[font_to_use].ttf
    assert plain['ctm'][5] - centered['ctm'][5] == pytest.approx(10 * (face.ascent + face.descent) / face.units_per_em)
    assert centered['ctm'][4] == pytest.approx(50 - pdfmetrics.stringWidth('H', font_to_use, 20) / 2)


def test_a_path_nested_in_defs_is_not_drawn():
    nested = ('<defs><g><path d="M0,0 L9,0 L9,9 Z" fill="#FF0000" id="p" /></g></defs>'
              '<rect width="5" height="5" fill="#00FF00" />')
    ops = _render_svg_to_pdf_canvas(_doc(nested), None).ops
    assert len(ops) == 1 and ops[0]['fill_rgb'] == pytest.approx((0, 1, 0))


@pytest.mark.parametrize('path, circle, end', [('M0,50 L80,50', 'cx="80" cy="50"', 55),
                                               ('M0,50 L10,50', 'cx="10" cy="50"', 10),
                                               ('M0,50 L80,50', 'cx="40" cy="50"', 80),
                                               ('M0,50 H80', 'cx="80" cy="50"', 55)])
def test_a_linkage_trims_at_an_invisible_circle(path, circle, end):
    body = '<path d="%s" stroke-width="4.0" stroke="#000000" /><circle %s r="5" fill="none" />' % (path, circle)
    op = next(o for o in _render_svg_to_pdf_canvas(_doc(body), None).ops if o['line_width'] == 4.0)
    assert max(seg[1] for seg in op['path'] if len(seg) > 1) == pytest.approx(end)


def test_a_one_command_path_stands_with_an_invisible_circle_around():
    body = '<path d="M0,50" stroke-width="4.0" stroke="#000000" /><circle cx="0" cy="50" r="5" fill="none" />'
    assert _render_svg_to_pdf_canvas(_doc(body), None).ops is not None


def test_svgin_takes_the_style_of_the_outermost_element():
    box = ('<svg viewBox="0 0 10 10" %s><path stroke="red" d="M1 1h8v8h-8z"/>'
           '<g fill="blue"><rect width="2" height="2"/></g></svg>')
    for said in ('fill="none" opacity="0.5"', 'style="fill:none;opacity:0.5"'):
        outline, rect = svgin.build(box % said, BytesIO()).ops
        assert not outline['fill'] and outline['stroke_alpha'] == 0.5
        assert rect['fill'] and rect['fill_rgb'] == (0, 0, 1) and rect['fill_alpha'] == 0.5


def test_svgin_takes_matplotlibs_universal_rule():
    rule = '<defs><style type="text/css">*{stroke-linejoin: round; stroke-linecap: butt}</style></defs>'
    ops = _built(rule + '<path d="M0,0 L9,9 L0,9" fill="none" stroke="#000000" />'
                 '<path d="M0,0 L9,9" fill="none" style="stroke: #000000; stroke-linejoin: miter" />').ops
    assert ops[0]['join'] == 1 and ops[1]['join'] == 0


def test_svgin_multiplies_opacity_down_a_group():
    op = _built('<g opacity="0.5"><path d="M0,0 L9,9 L0,9 Z" opacity="0.5" /><path d="M0,0 L9,9 L0,9 Z" /></g>').ops
    assert op[0]['fill_alpha'] == pytest.approx(0.25) and op[1]['fill_alpha'] == pytest.approx(0.5)


def test_svgin_reads_the_font_shorthand():
    op = _built("""<text x="5" y="5" style="font: italic bold 14.5px 'DejaVu Sans'">a</text>"""
                """<text x="5" y="5" style="font: 8px 'DejaVu Sans'">a</text>"""
                """<text x="5" y="5" style="font: oblique 9px 'Bold Face'">a</text>""").ops
    # Italic and oblique take the family's italic faces, bold or not
    assert op[0]['size'] == 14.5 and op[0]['font'].endswith('-BoldItalic') and op[0]['ctm'][2] == 0
    assert op[1]['size'] == 8 and op[1]['font'] in ('Pyranova', font_to_use) and op[1]['ctm'][2] == 0
    assert op[2]['size'] == 9 and op[2]['font'] == svgin.italic_of(op[1]['font']) and op[2]['ctm'][2] == 0


def test_svgin_tspans_follow_the_text_before_them():
    w = lambda text, size = 10: pdfmetrics.stringWidth(text, font_to_use, size)
    # What as_standalone_svg writes for a furanose label: a tspan with no position continues the run, anchored as one
    op = _built('<text x="50" y="20" font-size="10" text-anchor="middle">D<tspan font-style="italic">f</tspan></text>'
                ).ops
    x0 = 50 - (w('D') + w('f')) / 2
    assert op[0]['ctm'][4] == pytest.approx(x0) and op[0]['ctm'][5] == pytest.approx(80) and op[0]['ctm'][2] == 0
    assert op[1]['ctm'][4] == pytest.approx(x0 + w('D')) and op[1]['ctm'][5] == pytest.approx(80)
    assert op[1]['font'] == svgin.italic_of(op[0]['font']) and op[1]['ctm'][2] == 0
    # A lone tspan takes its parent's position, and text after a tspan carries on from it
    op = _built('<text x="10" y="20" font-size="10"><tspan>a</tspan>b</text>').ops
    assert [o['text'] for o in op] == ['a', 'b']
    assert op[1]['ctm'][4] == pytest.approx(10 + w('a')) and op[1]['ctm'][5] == 80
    # An absolute x starts a new chunk, dx and dy shift in user units or em, and a line break between tspans is no space
    op = _built('<text font-size="10" text-anchor="end">\n<tspan x="50" y="10">a</tspan>\n'
                '<tspan x="90" dy="1em" dx="2">bc</tspan></text>').ops
    assert [o['text'] for o in op] == ['a', 'bc']
    assert op[0]['ctm'][4] == pytest.approx(50 - w('a')) and op[0]['ctm'][5] == pytest.approx(90)
    assert op[1]['ctm'][4] == pytest.approx(92 - w('bc')) and op[1]['ctm'][5] == pytest.approx(80)
    # A space between words on one line stays; the ends of the text do not count
    assert [o['text'] for o in _built('<text x="0" y="9">  a <tspan>b</tspan> </text>').ops] == ['a ', 'b']
    # Anything else within a text is drawn by its own rules
    mixed = _built('<text x="0" y="9">a<circle r="3" fill="#000000" /></text>').ops
    assert {o['kind'] for o in mixed} == {'path', 'text'}
    assert not _built('<text x="0" y="9"> </text>').ops


def test_svg_output_keeps_the_miter_limit_of_png_and_pdf():
    c = pdfwrite.Canvas(None, pagesize = (50, 50))
    c.setLineJoin(0)
    p = c.beginPath()
    p.moveTo(5, 5)
    p.lineTo(40, 10)
    p.lineTo(5, 15)
    c.drawPath(p, fill = 0, stroke = 1)
    assert 'stroke-miterlimit="10"' in c.to_svg().split('\n')[1]
    c.state['join'] = 1
    c.ops[0]['join'] = 1
    assert 'miterlimit' not in c.to_svg()


def test_svg_output_is_the_same_bytes_each_time():
    def doc(color):
        c = pdfwrite.Canvas(None, pagesize = (50, 50))
        c.setFillGradient('linear', (0, 0, 50, 0), [(0, color), (1, (0, 0, 1, 1))])
        c.rect(0, 0, 50, 50, fill = 1, stroke = 0)
        return c.to_svg()
    one, two = doc((1, 0, 0, 1)), doc((0, 1, 0, 1))
    assert one == doc((1, 0, 0, 1)) and '\0' not in one
    # Pasted into one figure, different documents still keep their ids apart
    assert re.search(r'id="(\w+)"', one).group(1) != re.search(r'id="(\w+)"', two).group(1)


def _pdf(c):
    c.target = BytesIO()
    c.save()
    return c.target.getvalue()


def test_a_gradients_alpha_goes_into_its_mask():
    c = pdfwrite.Canvas(None, pagesize = (50, 50))
    c.setFillGradient('radial', (25, 25, 20), [(0, (1, 1, 1, 1)), (1, (0, 0, 0, 0.5))])
    c.setFillColorRGB(0, 0, 0, alpha = 0.6)
    c.circle(25, 25, 20, fill = 1, stroke = 0)
    data = _pdf(c)
    assert b'/C0 [0.6] /C1 [0.3]' in data and b'/ca 1 /CA 1' in data and b'/ca 0.6' not in data


def test_transparent_pages_blend_in_their_own_color_space():
    group = b'/Group << /Type /Group /S /Transparency /CS /DeviceRGB >>'
    plain = pdfwrite.Canvas(None, pagesize = (20, 20))
    plain.rect(0, 0, 9, 9, fill = 1, stroke = 0)
    assert group not in _pdf(plain)
    see_through = pdfwrite.Canvas(None, pagesize = (20, 20))
    see_through.setFillColorRGB(0, 0, 0, alpha = 0.5)
    see_through.rect(0, 0, 9, 9, fill = 1, stroke = 0)
    assert group in _pdf(see_through)
    assert group in _pdf(_canvas(shadow = True))
    graded = pdfwrite.Canvas(None, pagesize = (20, 20))
    graded.setFillGradient('linear', (0, 0, 9, 0), [(0, (1, 0, 0, 1)), (1, (0, 0, 1, 1))])
    graded.rect(0, 0, 9, 9, fill = 1, stroke = 0)
    assert group in _pdf(graded)
    for alpha, expected in ((255, False), (128, True)):
        c = pdfwrite.Canvas(None, pagesize = (20, 20))
        c.ops.append(dict(c.state, kind = 'image', w = 1, h = 1, rgb = b'\xff\0\0', alpha = bytes([alpha])))
        assert (group in _pdf(c)) == expected


def test_a_sticker_cuts_around_shapes_and_text_only():
    c = _canvas(sticker = True)
    c.ops.append(dict(c.ops[0], kind = 'image', w = 1, h = 1, rgb = b'\xff\0\0', alpha = None))
    assert _pdf(c).startswith(b'%PDF')
    assert _pixels(c, scale = 1.0)[..., 3].any()
    c.ops.append(dict(c.ops[0], kind = 'markers', xs = [1.0], ys = [1.0]))
    assert _pdf(c).startswith(b'%PDF')


def test_fonts_are_found_in_every_font_directory_by_any_case(tmp_path):
    folder = tmp_path / 'deep' / 'er'
    folder.mkdir(parents = True)
    source = next(p for p in pdfwrite.pdfmetrics.fonts.values()).ttf.path
    shutil.copy(source, folder / 'SomeFont.TTF')
    pdfwrite._installed_fonts.cache_clear()
    try:
        with patch.object(pdfwrite, '_FONT_DIRS', [str(tmp_path / 'none'), str(tmp_path)]):
            assert pdfwrite.TTFont('Some', 'somefont.ttf').ttf.path == str(folder / 'SomeFont.TTF')
            with patch('os.walk', side_effect = AssertionError('walked twice')):
                with pytest.raises(FileNotFoundError):
                    pdfwrite.TTFont('Other', 'other.ttf')
    finally:
        pdfwrite._installed_fonts.cache_clear()
    assert 'Windows' in pdfwrite._FONT_DIRS[1] and any(d.endswith('.local/share/fonts') for d in pdfwrite._FONT_DIRS)


def test_a_glyph_set_is_subset_once():
    def page(text):
        c = pdfwrite.Canvas(None, pagesize = (50, 50))
        c.setFont(font_to_use, 10)
        c.drawString(5, 5, text)
        return _pdf(c)
    pdfwrite._font_streams.cache_clear()
    with patch.object(pdfwrite, 'subset', wraps = pdfwrite.subset) as cut:
        first = page('abc')
        assert page('abc') == first and cut.call_count == 1
        assert page('abd') != first and cut.call_count == 2


@pytest.mark.parametrize('cap, closed, expected', [(0, False, 0), (1, False, math.pi * 25), (2, False, 100),
                                                   (1, True, math.pi * 25), (2, True, 100), (0, True, 0)])
def test_a_subpath_of_one_point_gets_its_cap(cap, closed, expected):
    c = pdfwrite.Canvas(None, pagesize = (40, 40))
    c.setLineCap(cap)
    c.setLineWidth(10)
    p = c.beginPath()
    p.moveTo(20, 20)
    p.close() if closed else p.lineTo(20, 20)
    c.drawPath(p, fill = 0, stroke = 1)
    area = raster.render(c.ops, 40, 40)[..., 3].sum() / 255.0
    assert area == pytest.approx(expected, abs = 2.5)


@pytest.mark.parametrize('dash', [None, [6, 3]])
def test_a_stroke_scales_with_its_shape(dash):
    c = pdfwrite.Canvas(None, pagesize = (120, 120))
    c.scale(4, 1)
    c.setLineWidth(5)
    if dash: c.setDash(dash)
    p = c.beginPath()
    p.moveTo(15, 10)
    p.lineTo(15, 110)
    p.moveTo(5, 60)
    p.lineTo(25, 60)
    c.drawPath(p, fill = 0, stroke = 1)
    ink = raster.render(c.ops, 120, 120)[..., 3] > 127
    # 5 units across stretch to 20 pixels along x, and stay 5 along y; a dash may end before its full height
    assert ink[:40].sum(axis = 1).max() <= 21 and (dash or ink[:40].sum(axis = 1).max() >= 19)
    assert 4 <= ink[:, :40].sum(axis = 0).max() <= 6


def test_a_uniform_stroke_is_not_taken_for_a_stretched_one():
    c = pdfwrite.Canvas(None, pagesize = (60, 60))
    c.translate(30, 30)
    c.rotate(30)
    c.setLineWidth(4)
    p = c.beginPath()
    p.moveTo(-20, 0)
    p.lineTo(20, 0)
    c.drawPath(p, fill = 0, stroke = 1)
    subs = raster.flatten(c.ops[0]['path'], c.ops[0]['ctm'])
    assert raster._stroke(subs, c.ops[0], c.ops[0]['ctm'], 4)[1] is True


def _clipped_page(*clips):
    c = pdfwrite.Canvas(None, pagesize = (100, 100))
    c.setFillColorRGB(1, 0, 0)
    c.rect(0, 0, 100, 100, fill = 1, stroke = 0)
    c.saveState()
    c.setFillColorRGB(0, 0, 1)
    c.state['clip'] = list(clips)
    c.rect(0, 0, 100, 100, fill = 1, stroke = 0)
    c.restoreState()
    return raster.render(c.ops, 100, 100, background = (1, 1, 1))


def test_a_rotated_clip_cuts_along_its_own_sides():
    turn = math.radians(45)
    diamond = ((-20, -20, 40, 40), (math.cos(turn), math.sin(turn), -math.sin(turn), math.cos(turn), 50, 50))
    px = _clipped_page(diamond)
    assert tuple(px[50, 50]) == (0, 0, 255)
    # Inside the bounding box of the diamond but outside the diamond: what lay below stays
    assert tuple(px[50 - 26, 50 - 26]) == (255, 0, 0) and tuple(px[99, 99]) == (255, 0, 0)
    # Two of them: only their overlap
    other = ((-20, -20, 40, 40), (math.cos(turn), math.sin(turn), -math.sin(turn), math.cos(turn), 70, 50))
    px = _clipped_page(diamond, other)
    assert tuple(px[50, 60]) == (0, 0, 255) and tuple(px[50, 40]) == (255, 0, 0) and tuple(px[50, 80]) == (255, 0, 0)


def test_a_clip_survives_the_way_through_svg():
    clipped = ('<svg xmlns="http://www.w3.org/2000/svg" width="60" height="60" viewBox="0 0 60 60">'
               '<defs><clipPath id="c"><rect x="10" y="15" width="30" height="20" /></clipPath></defs>'
               '<g clip-path="url(#c)"><circle cx="30" cy="30" r="25" fill="#ff0000" /></g></svg>')
    drawn = svgin.build(clipped, None, (font_to_use, font_to_use))
    svg = drawn.to_svg()
    assert svg.count('<clipPath') == 1 and svg.count('clip-path="url(#') == 1
    again = svgin.build(svg, None, (font_to_use, font_to_use))
    first, second = (raster.render(c.ops, 60, 60, background = (1, 1, 1)) for c in (drawn, again))
    assert np.array_equal(first, second) and tuple(first[25, 25]) == (255, 0, 0) and tuple(first[10, 30]) == (255,) * 3


def test_an_axis_aligned_clip_needs_no_mask():
    flip = (1.0, 0.0, 0.0, -1.0, 0.0, 100.0)
    assert raster._clip_mask(None, flip, 100, 100) is None
    assert raster._clip_mask([((0, 0, 9, 9), (1, 0, 0, 1, 0, 0))], flip, 100, 100) is None
    assert raster._clip_mask([((0, 0, 9, 9), (0, 1, -1, 0, 50, 0))], flip, 100, 100) is None


def test_the_version_is_read_when_asked_for():
    with patch('importlib.metadata.version', return_value = '9.9.9'):
        assert glycorender.__version__ == '9.9.9'
    with patch('importlib.metadata.version', side_effect = importlib.metadata.PackageNotFoundError):
        assert glycorender.__version__ == '0.0.0+local'
    with pytest.raises(AttributeError):
        glycorender.no_such_name


def test_building_a_drawing_loads_no_renderer():
    # GlycoDraw builds every drawing with svgdraw, and renders only when saving one
    code = ("import sys; from glycorender import svgdraw; "
            "assert not {'glycorender.render', 'glycorender.svgin', 'xml.sax'} & set(sys.modules); "
            "import glycorender; assert glycorender.convert_svg_to_png.__module__ == 'glycorender.render'")
    subprocess.run([sys.executable, '-c', code], check = True)
    assert svgdraw.Text('a<b & c>d', 10, 0, 0).escaped_text == 'a&lt;b &amp; c&gt;d'


def _cmyk_canvas():
    c = pdfwrite.Canvas(BytesIO(), pagesize = (100, 100))
    c.cmyk = lambda rgb: np.column_stack([1 - rgb, np.zeros(len(rgb))])
    return c


def test_cmyk_output_paints_every_color_in_cmyk():
    c = _cmyk_canvas()
    c.setFillColorRGB(1.0, 0.5, 0.0, alpha = 0.5)
    c.setStrokeColorRGB(0.0, 0.0, 1.0)
    c.rect(10, 10, 30, 30, fill = 1, stroke = 1)
    c.setFillGradient('linear', (0, 0, 100, 0), [(0, (1.0, 0.0, 0.0, 1.0)), (1, (0.0, 0.0, 1.0, 0.5))])
    c.rect(50, 50, 30, 30, fill = 1, stroke = 0)
    c.ops.append(dict(c.state, kind = 'image', w = 2, h = 1, rgb = bytes([255, 0, 0, 0, 255, 0]), fill_grad = None,
                      alpha = bytes([255, 128]), ctm = (20, 0, 0, 20, 60, 10)))
    c.save()
    pdf = c.target.getvalue()
    content = zlib.decompress(re.search(rb'<< /Length \d+ /Filter /FlateDecode >>\nstream\n(.*?)\nendstream', pdf,
                                        re.S).group(1))
    assert b'0 0.5 1 0 k' in content and b'1 1 0 0 K' in content and b' rg' not in content
    assert b'/DeviceRGB' not in pdf and pdf.count(b'/ColorSpace /DeviceCMYK') == 2 and b'/Colors 4' in pdf
    assert b'/CS /DeviceCMYK' in pdf and pdf.startswith(b'%PDF-1.4')


def test_pdf_x_names_its_output_intent_and_keeps_info_and_xmp_alike():
    c = _cmyk_canvas()
    c.pdfx = dict(profile = b'icc profile bytes', condition = 'CGATS TR 001', info = 'SWOP', title = 'A (title)',
                  date = 1700000000)
    c.setFillColorRGB(0.2, 0.4, 0.6)
    c.rect(10, 10, 30, 30, fill = 1, stroke = 0)
    c.save()
    pdf = c.target.getvalue()
    assert pdf.startswith(b'%PDF-1.6') and b'/TrimBox [0 0 100 100]' in pdf and b'/ID [<' in pdf
    assert b'/OutputIntents [' in pdf and b'/S /GTS_PDFX /OutputConditionIdentifier (CGATS TR 001)' in pdf
    assert b'/DestOutputProfile' in pdf and b'/Metadata' in pdf and b'/Trapped /False' in pdf
    assert rb'/Title (A \(title\))' in pdf and b'<rdf:li xml:lang="x-default">A (title)</rdf:li>' in pdf
    assert b'/CreationDate (D:20231114221320Z)' in pdf and b'<xmp:CreateDate>2023-11-14T22:13:20Z' in pdf
    profile = re.search(rb'<< /N 4 /Filter /FlateDecode /Length \d+ >>\nstream\n(.*?)\nendstream', pdf, re.S).group(1)
    assert zlib.decompress(profile) == b'icc profile bytes'
    # The same page and date give the same file
    again = _cmyk_canvas()
    again.pdfx, again.ops = dict(c.pdfx), c.ops
    again.save()
    assert again.target.getvalue() == pdf


def test_alt_text_tags_the_pdf_and_names_the_svg_and_tiff():
    def page(alt = None, pdfx = None):
        c = pdfwrite.Canvas(BytesIO(), pagesize = (100, 80))
        c.setTitle('Sialylation')
        c.setFillColorRGB(0.2, 0.4, 0.6)
        c.rect(10, 10, 30, 30, fill = 1, stroke = 0)
        if alt:
            c.setAlt(alt, 'en-GB')
        c.pdfx = pdfx
        c.save()
        return c, c.target.getvalue()
    plain, tagged = page()[1], page('Bars of α2,6 sialylation <by> tissue & sex')[1]
    assert b'/StructTreeRoot' not in plain and b'/Lang' not in plain and b'BDC' not in zlib.decompress(
        re.search(rb'stream\n(.*?)\nendstream', plain, re.S).group(1))
    # A document element holding one figure, whose marked content wraps the whole page and whose /Alt describes it
    content = zlib.decompress(re.search(rb'<< /Length \d+ /Filter /FlateDecode >>\nstream\n(.*?)\nendstream', tagged,
                                        re.S).group(1))
    assert content.startswith(b'/Figure << /MCID 0 >> BDC\n') and content.endswith(b'\nEMC')
    figure = re.search(rb'<< /Type /StructElem /S /Figure /P (\d+) 0 R /Pg (\d+) 0 R /K 0 /Alt <FEFF([0-9A-F]+)> /A << '
                       rb'/O /Layout /BBox \[0 0 100 80\] >> >>', tagged)
    assert bytes.fromhex(figure.group(3).decode()).decode('utf-16-be') == 'Bars of α2,6 sialylation <by> tissue & sex'
    assert re.search(rb'%s 0 obj\n<< /Type /StructElem /S /Document /P (\d+) 0 R /K \[\d+ 0 R\] >>' % figure.group(1),
                     tagged)
    assert re.search(rb'%s 0 obj\n<< /Type /Page .* /StructParents 0 >>' % figure.group(2), tagged)
    assert re.search(rb'/Type /StructTreeRoot /K %s 0 R /ParentTree << /Nums \[0 \[\d+ 0 R\]\] >> /ParentTreeNextKey 1'
                     % figure.group(1), tagged)
    assert re.search(rb'/Type /Catalog /Pages \d+ 0 R /Lang \(en-GB\) /MarkInfo << /Marked true >> /StructTreeRoot \d+ '
                     rb'0 R /ViewerPreferences << /DisplayDocTitle true >> >>', tagged)
    # A PDF/X holds the same tags and the alt text as its XMP description
    pdfx = page('Bars & more', dict(profile = b'icc', condition = 'CGATS TR 001', info = 'SWOP', date = 1700000000))[1]
    assert b'<dc:description><rdf:Alt><rdf:li xml:lang="en-GB">Bars &amp; more</rdf:li>' in pdfx
    assert re.search(rb'/Metadata \d+ 0 R /Lang \(en-GB\) /MarkInfo << /Marked true >> /StructTreeRoot \d+ 0 R', pdfx)
    c = page('Bars <of> α2,6 & more')[0]
    svg = c.to_svg()
    root = re.search(r'<svg [^>]*>', svg).group(0)
    ids = re.search(r' role="img" aria-labelledby="(grad\w+title) (grad\w+desc)"', root)
    assert ids and '<title id="%s">Sialylation</title>\n<desc id="%s">Bars &lt;of&gt; α2,6 &amp; more</desc>\n' % (
        ids.group(1), ids.group(2)) in svg
    c.alt = None
    assert 'aria-labelledby' not in c.to_svg() and '<title' not in c.to_svg()
    px = np.zeros((4, 5, 3), np.uint8)
    # GlycoDraw's drawings take their aria-label as alt text
    drawn = convert_svg_to_pdf('<svg xmlns="http://www.w3.org/2000/svg" width="40" height="20" aria-label="SNFG '
                               'diagram of Gal drawn in x"><circle cx="10" cy="10" r="5" fill="#FFD400"/></svg>',
                               BytesIO(), return_canvas = True)
    assert drawn.alt == 'SNFG diagram of Gal drawn in x' and drawn.lang == 'en-US' and drawn.info['Title'] == 'Gal'
    tags = _untiff(raster.encode_tiff(px, description = 'Bars of α2,6'))[1]
    assert tags[270] == 'Bars of α2,6'.encode('utf-8') + b'\x00' and 270 not in _untiff(raster.encode_tiff(px))[1]


def _unapng(data):
    """The frames of an APNG that encode_apng wrote, by the specification alone: each frame's box inflated, its rows'
    filters (None and Up) undone, and laid over the frame before; with each frame's time, the loop count, and the
    number of frames acTL gives."""
    pos, frames, boxes, seqs, loop = 8, [], [], [], None
    w, h, kind = struct.unpack('>IIxB', data[16:26])
    n = 4 if kind == 6 else 3
    while pos < len(data):
        size, tag = struct.unpack('>I4s', data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + size]
        assert zlib.crc32(tag + body) & 0xFFFFFFFF == struct.unpack('>I', data[pos + 8 + size:pos + 12 + size])[0]
        pos += 12 + size
        if tag == b'acTL':
            count, loop = struct.unpack('>II', body)
        elif tag == b'fcTL':
            seq, fw, fh, x, y, num, den, dispose, blend = struct.unpack('>IIIIIHHBB', body)
            seqs.append(seq)
            boxes.append((fw, fh, x, y, num / den))
            assert (dispose, blend) == (0, 0)
        elif tag in (b'IDAT', b'fdAT'):
            if tag == b'fdAT':
                seqs.append(struct.unpack('>I', body[:4])[0])
                body = body[4:]
            fw, fh, x, y, t = boxes[-1]
            raw = np.frombuffer(zlib.decompress(body), np.uint8).reshape(fh, 1 + fw * n)
            rows = raw[:, 1:].copy()
            for r in range(fh):
                if raw[r, 0] == 2 and r:
                    rows[r] += rows[r - 1]
            frame = frames[-1][0].copy() if frames else np.zeros((h, w, n), np.uint8)
            frame[y:y + fh, x:x + fw] = rows.reshape(fh, fw, n)
            frames.append((frame, t))
    assert seqs == list(range(len(seqs))) and count == len(frames)
    return frames, loop


def test_animated_png_stores_each_frame_as_the_box_it_changes():
    page = np.full((300, 400, 4), 255, np.uint8)
    frames = []
    for k in range(5):
        f = page.copy()
        f[200 - 30 * k:250, 50:90, :3] = (230, 80, 40)
        f[200 - 20 * k:250, 150:190, :3] = (40, 120, 200)
        frames.append(f)
    # A frame equal to the one before adds its time to it, and a long one keeps hundredths of a second
    frames.insert(2, frames[1])
    data = raster.encode_apng(frames, [0.5, 0.25, 0.125, 1, 1, 100.0], loop = 3,
                              texts = (('Description', 'Bars'), ('Title', 'α2,6')), dpi = (300, 300))
    got, loop = _unapng(data)
    assert loop == 3 and [t for _, t in got] == [0.5, 0.375, 1, 1, 100]
    assert all(np.array_equal(g[..., :3], f[..., :3]) for (g, _), f in zip(got, frames[:2] + frames[3:]))
    # Opaque frames carry no alpha; the boxes hold only what moved, so five frames take about what one does
    assert data[25] == 2 and len(data) < 2 * len(raster.encode_png(frames[-1]))
    assert b'tEXtDescription\x00Bars' in data and b'iTXtTitle\x00' in data and b'pHYs' in data
    clear = [f.copy() for f in frames[:2]]
    clear[1][0, 0, 3] = 0
    got = _unapng(raster.encode_apng(clear, 0.1))[0]
    assert np.array_equal(got[1][0], clear[1]) and got[0][1] == 0.1
    try:
        from PIL import Image, ImageSequence
    except ImportError:
        return
    shown = [np.asarray(f.convert('RGB')) for f in ImageSequence.Iterator(Image.open(BytesIO(data)))]
    assert len(shown) == 5 and all(np.array_equal(s, f[..., :3]) for s, f in zip(shown, frames[:2] + frames[3:]))
    for bad, why in (([], 'one or more frames'), ([page, page[:10]], 'of one size'), ([page[..., 0]], 'of one size')):
        with pytest.raises(ValueError, match = why):
            raster.encode_apng(bad)
    with pytest.raises(ValueError, match = '2 delays for 1 frames'):
        raster.encode_apng([page], [1, 2])


def test_without_threads_every_pool_runs_its_jobs_in_turn_to_the_same_pixels(monkeypatch):
    # Large shapes, a long stroke, glow strokes, and an image, past every size that turns threads on, in every raster
    # format
    c = pdfwrite.Canvas(None, pagesize = (300, 300))
    c.setFillColorRGB(0.8, 0.3, 0.1, alpha = 0.7)
    c.circle(150, 150, 140, fill = 1, stroke = 0)
    c.setFillGradient('linear', (0, 0, 0, 300), [(0, (0.1, 0.2, 0.3, 1.0)), (1, (0.9, 0.8, 0.7, 0.5))])
    c.rect(20, 20, 260, 120, fill = 1, stroke = 0)
    c.setStrokeColorRGB(0.1, 0.4, 0.6, alpha = 0.8)
    p = c.beginPath()
    p.moveTo(5, 150)
    for i in range(1, 300):
        p.lineTo(5 + i, 150 + 100 * math.sin(i / 9))
    c.setLineWidth(3)
    c.drawPath(p, fill = 0, stroke = 1)
    c.drawStrokes(p, [12, 6, 3], [0.1, 0.2, 1.0])
    px = np.zeros((400, 400, 4), np.uint8)
    px[..., 0], px[..., 3] = np.arange(400)[:, None] % 256, 200
    c.translate(50, 50)
    c.scale(200, 200)
    c.drawImage(raster.encode_png(px))

    def made():
        page = raster.render(c.ops, 300, 300, 4.0, 4.0, (1.0, 1.0, 1.0))
        return page, raster.encode_png(page), raster.encode_tiff(page), raster.encode_apng([page, page[::-1]])
    threaded = made()
    monkeypatch.setattr(raster, 'THREADED', False)

    def refuse(self):
        raise RuntimeError("can't start new thread")
    monkeypatch.setattr(threading.Thread, 'start', refuse)
    in_turn = made()
    assert np.array_equal(threaded[0], in_turn[0]) and threaded[1:] == in_turn[1:]
    with raster.workers(4) as pool:
        assert pool.submit(sorted, [3, 1]).result() == [1, 3] and isinstance(pool.submit(int, 'x').exception(),
                                                                              ValueError)
    monkeypatch.setattr(raster, 'THREADED', True)
    with pytest.raises(RuntimeError, match = "can't start new thread"):
        made()


def test_attachments_travel_in_the_pdf_and_leave_the_page_alone():
    def page(attachments):
        c = pdfwrite.Canvas(BytesIO(), pagesize = (100, 100))
        c.setTitle('Plot é')
        c.setFillColorRGB(0.2, 0.4, 0.6)
        c.rect(10, 10, 30, 30, fill = 1, stroke = 0)
        c.attachments = attachments
        c.save()
        return c.target.getvalue()
    plain = page([])
    data = b'{"calls": []}' * 50
    pdf = page([dict(name = 'zeta.json', data = data, mime = 'application/vnd.viscose+json', description = 'Its source',
                     relationship = 'Source'), dict(name = 'alpha.csv', data = b'a,b\n1,2\n', packed = zlib.compress(
                         b'a,b\n1,2\n', 1))])
    assert b'/Title <FEFF' in plain and b'/EmbeddedFiles' not in plain and b'/AF' not in plain
    found = re.search(rb'/Subtype /application#2Fvnd\.viscose\+json /Params << /Size (\d+) >> /Filter /FlateDecode '
                      rb'/Length (\d+) >>\nstream\n', pdf)
    assert int(found.group(1)) == len(data)
    assert zlib.decompress(pdf[found.end():found.end() + int(found.group(2))]) == data
    assert b'/Subtype /application#2Foctet-stream' in pdf and b'/AFRelationship /Source' in pdf
    # The name tree in order of names, each pointing at its file specification, which the catalog lists as /AF
    names = re.search(rb'/EmbeddedFiles << /Names \[\(alpha\.csv\) (\d+) 0 R \(zeta\.json\) (\d+) 0 R\] >> >> '
                      rb'/AF \[(\d+) 0 R (\d+) 0 R\]', pdf)
    assert names and names.group(1, 2) == names.group(3, 4) and b'/Desc (Its source)' in pdf
    # The page itself is written as without them
    content = lambda b: re.search(rb'<< /Length \d+ /Filter /FlateDecode >>\nstream\n.*?endstream', b, re.S).group(0)
    assert content(pdf) == content(plain)
    c = _cmyk_canvas()
    c.pdfx = dict(profile = b'icc', condition = 'CGATS TR 001', info = 'SWOP')
    c.attachments = [dict(name = 'a', data = b'a')]
    with pytest.raises(ValueError, match = 'PDF/X carries no attachments'):
        c.save()


def test_cmyk_output_carries_shadows_and_stickers():
    c = _cmyk_canvas()
    c.shadow, c.sticker = True, True
    c.setFillColorRGB(0.2, 0.4, 0.6)
    c.setStrokeColorRGB(0.0, 0.0, 0.0)
    c.circle(50, 50, 20, fill = 1, stroke = 1)
    c.save()
    pdf = c.target.getvalue()
    # The test's conversion inks black as full cyan, magenta, and yellow
    assert b'/Indexed /DeviceCMYK 0 <FFFFFF00>' in pdf and b'/DeviceRGB' not in pdf


def test_box_blur_takes_windows_wider_than_the_array():
    rng = np.random.default_rng(4)
    small = rng.random((6, 9)).astype(np.float32)
    for radius in (2, 5, 12):
        k = 2 * radius + 1
        lo = max(1, (int(math.sqrt(k * k)) - 1) // 2 * 2 + 1)
        ks = min(([lo] * (3 - n) + [lo + 2] * n for n in range(4)),
                 key = lambda q: abs(sum(v * v - 1 for v in q) / 12 - (k * k - 1) / 4.0))
        # Each pass sums its window with zeros beyond either end, however wide the window
        b = small.astype(np.float64)
        for w in ks:
            for axis in (0, 1):
                p = np.pad(b, [(w // 2, w // 2) if i == axis else (0, 0) for i in range(2)])
                b = sum(np.take(p, np.arange(j, j + b.shape[axis]), axis = axis) for j in range(w)) / w
        assert np.allclose(raster.box_blur(small, radius), b, atol = 1e-5)


def _untiff(data):
    """Pixels, tags, and the ICC profile of a TIFF that encode_tiff wrote, read by the specification alone: its
    directory, its strips, LZW decoded with TIFF's early change, and the horizontal predictor undone."""
    at = struct.unpack('<I', data[4:8])[0]
    tags = {}
    for k in range(struct.unpack('<H', data[at:at + 2])[0]):
        tag, kind, n, value = struct.unpack('<HHII', data[at + 2 + 12 * k:at + 14 + 12 * k])
        size = {2: 1, 3: 2, 4: 4, 5: 8, 7: 1}[kind] * n
        raw = data[at + 10 + 12 * k:at + 10 + 12 * k + size] if size <= 4 else data[value:value + size]
        tags[tag] = (raw if kind in (2, 7) else
                     [struct.unpack('<II', raw[8 * j:8 * j + 8]) for j in range(n)] if kind == 5
                     else list(struct.unpack('<%d%s' % (n, 'H' if kind == 3 else 'I'), raw)))

    def unlzw(blob):
        bits = ''.join(format(b, '08b') for b in blob)
        out, table, width, pos, prev = bytearray(), [bytes([i]) for i in range(256)] + [b'', b''], 9, 0, None
        while True:
            code = int(bits[pos:pos + width], 2)
            pos += width
            if code == 257:
                return bytes(out)
            if code == 256:
                table, width, prev = table[:258], 9, None
                continue
            entry = table[code] if code < len(table) else prev + prev[:1]
            if prev is not None:
                table.append(prev + entry[:1])
            out += entry
            prev = entry
            if len(table) == (1 << width) - 1 and width < 12:
                width += 1
    w, h, n = tags[256][0], tags[257][0], tags[277][0]
    unpack = {5: unlzw, 8: zlib.decompress, 1: bytes}[tags[259][0]]
    body = b''.join(unpack(data[o:o + c]) for o, c in zip(tags[273], tags[279]))
    px = np.frombuffer(body, np.uint8).reshape(h, w, n)
    if tags.get(317) == [2]:
        px = np.cumsum(px, axis = 1, dtype = np.uint8)
    return px, tags


def test_tiff_holds_its_pixels_in_every_compression_and_color():
    rng = np.random.default_rng(5)
    flat = np.full((40, 60, 3), 255, np.uint8)
    flat[10:20, 5:50] = (30, 90, 160)
    cases = [(rng.integers(0, 256, (17, 23, 3), np.uint8), {}), (flat, {}),
             (rng.integers(0, 256, (9, 11, 4), np.uint8), {}),
             (rng.integers(0, 256, (12, 7, 4), np.uint8), dict(cmyk = True, icc = b'profile')),
             (np.zeros((1, 1, 3), np.uint8), {})]
    for arr, opts in cases:
        for compression in ('lzw', 'deflate', 'none'):
            data = raster.encode_tiff(arr, (300.0, 600.0), compression, extra = [(65000, b'private bytes')], **opts)
            px, tags = _untiff(data)
            assert (px == arr).all() and tags[282] == [(300000, 1000)] and tags[283] == [(600000, 1000)]
            assert tags[65000] == b'private bytes' and tags[262] == [5 if opts else 2]
            assert (tags[332] == [1] and tags[34675] == b'profile') if opts else 332 not in tags
            assert tags.get(338) == ([2] if arr.shape[2] == 4 and not opts else None)
    # Opaque RGBA is written as RGB; an unknown compression is refused
    rgba = np.dstack([flat, np.full(flat.shape[:2], 255, np.uint8)])
    assert _untiff(raster.encode_tiff(rgba))[1][277] == [3]
    with pytest.raises(ValueError, match = 'compression'):
        raster.encode_tiff(flat, compression = 'jpeg')


def test_lzw_jumps_along_runs_of_zeros_as_a_byte_at_a_time_would_code_them():
    # Runs around every width switch and the table's reset, after other strings and alone, decode to themselves
    row = lambda raw: np.frombuffer(raw + b'\0' * (-len(raw) % 3), np.uint8).reshape(1, -1, 3)
    px = lambda raw: _untiff(raster.encode_tiff(row(raw), compression = 'lzw'))[0].tobytes()
    for length in [0, 1, 2, 3, 61, 62, 254, 255, 509, 510, 511, 1021, 1022, 2045, 2046, 4092, 4093, 4094, 30000]:
        for lead in (b'', b'\x05', b'\x00\x07\x00'):
            raw = lead + b'\x00' * length + b'\x09\x01' + b'\x00' * (length // 3) + b'\x03'
            assert px(raw)[:len(raw)] == raw
    rng = np.random.default_rng(6)
    noise = rng.integers(0, 3, 50000).astype(np.uint8).tobytes()
    assert px(noise)[:len(noise)] == noise
    assert raster._lzw(b'') == bytes([0b10000000, 0b01000000, 0b01000000])[:3]


def test_tiff_reads_back_in_libtiff_where_pillow_is():
    image = pytest.importorskip('PIL.Image')
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 3, (120, 200, 3), np.uint8) * 100
    for compression in ('lzw', 'deflate', 'none'):
        found = image.open(BytesIO(raster.encode_tiff(arr, (300.0, 300.0), compression)))
        found.load()
        assert (np.asarray(found) == arr).all() and found.info['dpi'] == (300.0, 300.0)


def _eps_body(eps):
    """An EPS page's deflated runs as PostScript text, in order."""
    text = eps.decode('latin-1')
    runs = re.findall(r'cvx exec\n(.*?)~>', text, re.S)
    return '\n'.join(zlib.decompress(base64.a85decode(run.replace('\n', ''))).decode('latin-1') for run in runs)


def test_eps_draws_vector_and_flattens_only_what_is_translucent():
    c = pdfwrite.Canvas(BytesIO(), pagesize = (200, 120))
    font = pdfmetrics.fonts[font_to_use]
    c.setFillColorRGB(0.1, 0.3, 0.5)
    c.rect(10, 10, 40, 40, fill = 1, stroke = 0)
    c.saveState()
    c.setDash([3, 2])
    c.setStrokeColorRGB(0.6, 0.1, 0.1)
    c.setLineWidth(1.5)
    p = c.beginPath()
    p.moveTo(10, 100)
    p.curveTo(40, 120, 60, 80, 90, 100)
    c.drawPath(p, fill = 0, stroke = 1)
    c.restoreState()
    c.setFillGradient('linear', (100, 10, 140, 10), [(0, (1, 0, 0)), (0.5, (0, 1, 0)), (1, (0, 0, 1))])
    c.rect(100, 10, 40, 40, fill = 1, stroke = 0)
    c.state['fill_grad'] = None
    c.state['even_odd'] = True
    c.circle(170, 30, 15, fill = 1, stroke = 0)
    c.state['even_odd'] = False
    c.setFont(font.name, 9)
    c.drawString(10, 60, 'Fuc(a1-2)Gal', charSpace = 0.5)
    marker = pdfwrite.Path()
    marker.moveTo(-2, -2)
    marker.lineTo(2, -2)
    marker.lineTo(0, 2)
    marker.close()
    c.drawMarkers(marker, [60, 70, 80], [20, 25, 30])
    # A translucent disc over the square, then an invisible hit target and a clipped opaque square above both
    c.setFillColorRGB(0.9, 0.5, 0.1, alpha = 0.5)
    c.circle(45, 45, 12, fill = 1, stroke = 0)
    c.setFillColorRGB(0.0, 0.0, 0.0, alpha = 0.0)
    c.circle(150, 90, 10, fill = 1, stroke = 0)
    c.state['clip'] = (((150, 70, 30, 20), (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)), )
    c.setFillColorRGB(0.2, 0.2, 0.2, alpha = 1.0)
    c.rect(140, 60, 50, 50, fill = 1, stroke = 0)
    c.state['clip'] = None
    eps = c.to_eps(150, 'A (test)', 'tests')
    head = eps.split(b'%%EndComments')[0].decode('latin-1')
    assert head.startswith('%!PS-Adobe-3.0 EPSF-3.0') and '%%BoundingBox: 0 0 200 120' in head
    assert '%%Title: (A \\(test\\))' in head and '%%Creator: tests' in head and 'DocumentSuppliedResources' in head
    # A title outside Latin-1, as a Greek anomer is, keeps what the comment can say
    assert b'%%Title: (?2,6 \xe9)' in c.to_eps(150, 'α2,6 é')
    # What follows a line break in a comment would run as PostScript
    assert b'%%Title: (Two lines)' in c.to_eps(150, 'Two\nlines')
    body = _eps_body(eps)
    # One image, for the disc and what lies under it, between the run up to the disc and the clipped square after it;
    # the disc itself is in no run, and the invisible target nowhere
    runs, image = [m.start() for m in re.finditer(rb'cvx exec', eps)], eps.index(b' image\n')
    assert eps.count(b' image\n') == 1 and len(runs) == 2 and runs[0] < image < runs[1]
    assert '0.9 0.5 0.1 setrgbcolor' not in body and 'rectclip' in _eps_body(eps[runs[1] - 70:])
    assert body.count('fill') >= 4 and 'shfill' in body and 'eofill' in body
    assert '[3 2] 0 setdash' in body and 'curveto' not in body and (' c\n' in body or ' c ' in body)
    assert body.count('/VK0 {') == 1 and body.count(' VK0') == 3 and 'xshow' in body and 'selectfont' in body
    assert '0 0 0 setrgbcolor' not in body
    # The Type 42 font: sfnts strings that each end in the extra byte, and an encoding of its glyphs
    setup = eps.split(b'%%BeginSetup')[1].split(b'%%EndSetup')[0].decode('latin-1')
    strings = re.findall(r'<([0-9a-f\n]+)>', setup)
    assert '/FontType 42 def' in setup and all(s.replace('\n', '').endswith('00') for s in strings)
    # In CMYK every color is CMYK, the image's too
    c.cmyk = lambda rgb: np.column_stack([1 - rgb, np.zeros(len(rgb))])
    cmyk = c.to_eps(150)
    assert 'setrgbcolor' not in _eps_body(cmyk) and b'/DeviceCMYK setcolorspace' in cmyk and b'/DeviceRGB' not in cmyk


def test_eps_splits_large_fonts_and_flattens_a_page_with_effects():
    c = pdfwrite.Canvas(BytesIO(), pagesize = (400, 60))
    font = pdfmetrics.fonts[font_to_use]
    every = ''.join(chr(ch) for ch in sorted(font.ttf.cmap) if ch > 32)
    c.setFont(font.name, 4)
    for row in range(0, len(every), 150):
        c.drawString(5, 5 + row / 15, every[row:row + 150])
    eps = c.to_eps(72)
    setup = eps.split(b'%%BeginSetup')[1].split(b'%%EndSetup')[0].decode('latin-1')
    strings = [s.replace('\n', '') for s in re.findall(r'<([0-9a-f\n]+)>', setup)]
    # Over 255 glyphs take several encodings, and no string passes PostScript's limit
    assert len(set(every)) > 255 and setup.count('/FontType 42 def') > 1
    assert all(len(s) // 2 < 65535 for s in strings)
    effects = _canvas(shadow = True)
    assert effects.to_eps(72).count(b' image\n') == 1 and 'xshow' not in _eps_body(effects.to_eps(72))


def test_eps_renders_as_the_png_draws_where_ghostscript_is():
    gs = shutil.which('gswin64c') or shutil.which('gs')
    if not gs:
        pytest.skip('Ghostscript is not on this machine')
    import subprocess, tempfile
    c = _canvas(shadow = True)
    with tempfile.TemporaryDirectory() as tmp:
        eps, png = os.path.join(tmp, 'page.eps'), os.path.join(tmp, 'page.ppm')
        with open(eps, 'wb') as f:
            f.write(c.to_eps(144))
        subprocess.run([gs, '-q', '-dSAFER', '-dBATCH', '-dNOPAUSE', '-dEPSCrop', '-sDEVICE=ppmraw', '-r144',
                        '-dTextAlphaBits=4', '-dGraphicsAlphaBits=4', '-o', png, eps], check = True)
        with open(png, 'rb') as f:
            data = f.read()
    # The header's width and height, past any comment lines
    w, h = (int(v) for v in next(line for line in data.split(b'\n')[1:] if not line.startswith(b'#')).split())
    found = np.frombuffer(data[-w * h * 3:], np.uint8).reshape(h, w, 3).astype(int)
    shadow, sticker = c._effects()
    drawn = raster.render(c.ops, c.width, c.height, 2.0, 2.0, (1.0, 1.0, 1.0), shadow, sticker).astype(int)
    assert found.shape == drawn.shape and np.abs(found - drawn).mean() < 2.0


def test_lzw_ends_where_its_last_code_widens_or_fills_the_table():
    # Every pair of bytes once, so each byte costs a code and an entry: 254 bytes end on the entry that widens the
    # codes to 10 bits, and 3,836 on the one that fills the table
    k, seq, word = 256, [], [0, 0, 0]

    def walk(t, p):
        if t > 2:
            if 2 % p == 0:
                seq.extend(word[1:p + 1])
        else:
            word[t] = word[t - p]
            walk(t + 1, p)
            for j in range(word[t - p] + 1, k):
                word[t] = j
                walk(t + 1, t)
    walk(1, 1)
    pairs = bytes(seq + seq[:1])
    for length in (254, 255, 3836, 3837):
        raw = pairs[:length - length % 3]
        arr = np.frombuffer(raw, np.uint8).reshape(1, -1, 3)
        assert _untiff(raster.encode_tiff(arr, compression = 'lzw'))[0].tobytes() == raw
    for length in (254, 3836):
        assert len(raster._lzw(pairs[:length])) > 0


def test_eps_flattens_images_text_markers_and_clips_where_they_are_translucent():
    c = pdfwrite.Canvas(BytesIO(), pagesize = (300, 100))
    font = pdfmetrics.fonts[font_to_use]
    png = lambda a: raster.encode_png(np.asarray(a, np.uint8))
    # An opaque image stays an image of its own; one with alpha, and translucent text, flatten; invisible ones vanish
    c.saveState()
    c.translate(5, 5)
    c.scale(20, 20)
    c.drawImage(png(np.full((2, 2, 3), 90)))
    c.restoreState()
    c.saveState()
    c.translate(40, 5)
    c.scale(20, 20)
    c.drawImage(png(np.dstack([np.full((2, 2, 3), 200), np.full((2, 2), 128)])))
    c.restoreState()
    c.saveState()
    c.translate(260, 70)
    c.scale(10, 10)
    c.drawImage(png(np.zeros((2, 2, 4))))
    c.restoreState()
    c.setFont(font.name, 10)
    c.setFillColorRGB(0.2, 0.2, 0.6, alpha = 0.5)
    c.drawString(80, 10, 'see through')
    c.setFillColorRGB(0.2, 0.2, 0.6, alpha = 0.0)
    c.drawString(80, 50, 'never seen')
    # Translucent markers, two translucent discs that overlap and merge, a clipped one, and one off the page
    marker = pdfwrite.Path()
    marker.moveTo(0, 0)
    marker.lineTo(3, 0)
    marker.lineTo(0, 3)
    marker.close()
    c.setFillColorRGB(0.8, 0.1, 0.1, alpha = 0.4)
    c.drawMarkers(marker, [200, 205], [80, 82])
    c.circle(150, 50, 10, fill = 1, stroke = 0)
    c.circle(160, 50, 10, fill = 1, stroke = 0)
    c.state['clip'] = (((240, 10, 20, 20), (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)), )
    c.circle(250, 20, 15, fill = 1, stroke = 0)
    c.state['clip'] = None
    c.circle(-50, -50, 5, fill = 1, stroke = 0)
    # A long path, which wraps
    c.setFillColorRGB(0.1, 0.5, 0.2, alpha = 1.0)
    p = c.beginPath()
    p.moveTo(10, 90)
    for j in range(60):
        p.lineTo(10 + j * 4, 90 + (j % 2) * 3)
    c.drawPath(p, fill = 0, stroke = 1)
    eps = c.to_eps(72)
    body = _eps_body(eps)
    # The opaque image as itself, and five regions: the image with alpha, the text, the two discs as one, the
    # markers, and the clipped disc, while the disc off the page leaves none; nothing of the invisible text, and lines
    # kept short
    assert eps.count(b' image\n') == 6 and 'never' not in body and 'see through' not in body
    assert eps.count(b'/Width 2 /Height 2') == 1 and max(len(line) for line in body.split('\n')) <= 200
