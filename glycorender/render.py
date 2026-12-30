"""GlycoDraw's SVG and, with chem = True, RDKit's, to PDF, PNG, and SVG free of fonts: only what those two write,
painted by type of element rather than in document order, so that linkages stay behind the symbols they join."""
import math
from functools import lru_cache
from io import BytesIO
from pathlib import Path
import glycorender.pdfwrite as canvas
import glycorender.svgin as svgin
from glycorender.pdfwrite import pdfmetrics, register_bundled_fonts

_SVG = '{http://www.w3.org/2000/svg}'
_IDENTITY = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
# Stands in for black, as nothing in a GlycoDraw figure is ever pure black
CHARCOAL = (0.110, 0.098, 0.090)
# The house family: Century Gothic where installed, else the bundled Pyranova
font_to_use = register_bundled_fonts()


@lru_cache(1024)
def parse_color(text):
    """An SVG color as RGB in [0, 1], the id of a gradient for url(#id), or None for none; black, and any color that is
    not known, is charcoal."""
    if not text or text in ('none', 'transparent'):
        return None
    if text.startswith('url(#'):
        return text[5:-1]
    rgb = svgin._color(text)
    return rgb if rgb and any(rgb) else CHARCOAL


def path_length(points):
    """Calculate path length."""
    return sum(math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2) for (x1, y1), (x2, y2) in zip(points, points[1:]))


def point_at_length(points, target_length):
    """Find point and angle at given length along path."""
    if len(points) < 2:
        return (*(points[0] if points else (0, 0)), 0)
    current_length = 0
    for (x1, y1), (x2, y2) in zip(points, points[1:]):
        segment_length = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
        if segment_length and current_length + segment_length >= target_length:
            t = (target_length - current_length) / segment_length
            return (x1 + t * (x2 - x1), y1 + t * (y2 - y1), math.degrees(math.atan2(y2 - y1, x2 - x1)))
        current_length += segment_length
    # Past the end: the last point, in the direction of the last segment
    return (x2, y2, math.degrees(math.atan2(y2 - y1, x2 - x1)))


def _set_paint(c, stroke, fill, width):
    """A shape's stroke and fill, each RGB, RGB with alpha, or None, as the canvas's state; whether it has either."""
    if stroke:
        c.setStrokeColorRGB(*stroke)
        c.setLineWidth(width)
    if fill:
        c.setFillColorRGB(*fill)
    return bool(stroke or fill)


def draw_path(c, ops, stroke=None, fill=None, stroke_width=1, dash=None, line=None):
    """Draw a path, given as svgin.parse_path's ops. `line`, as (cap, join), draws it as it stands, without GlycoDraw's
    bracket and closing rules."""
    if not ops or not _set_paint(c, stroke, fill, stroke_width):
        return
    if stroke and dash:
        c.setDash(dash)
    kinds = [op[0] for op in ops]
    if line is not None:
        c.setLineCap(line[0])
        c.setLineJoin(line[1])
    elif kinds == ['m', 'l'] and (abs(ops[0][1] - ops[1][1]) < 0.1 or abs(ops[0][2] - ops[1][2]) < 0.1
                                  and abs(ops[0][1] - ops[1][1]) < 15):
        # A side of a bracket, or a short tick, ends square
        c.setLineJoin(0)
        c.setLineCap(0)
    else:
        c.setLineJoin(1)
        if stroke_width == 4.0 and not fill:
            c.setLineCap(1)
    path, start = c.beginPath(), None
    for op in ops:
        if op[0] == 'm':
            start = op[1:]
            path.moveTo(*start)
        elif op[0] == 'l':
            path.lineTo(*op[1:])
        elif op[0] == 'c':
            path.curveTo(*op[1:])
        else:
            # A diamond needs no segment back to its start
            if start and kinds != ['m', 'l', 'l', 'l', 'h']:
                path.lineTo(*start)
            path.close()
    # An open path is closed back to its start, but not a dashed one, whose return stroke would fill its own gaps
    if line is None and not dash and kinds[-1] != 'h' and kinds.count('m') == 1 and max(
            abs(ops[-1][-2] - start[0]), abs(ops[-1][-1] - start[1])) > 1e-3:
        path.lineTo(*start)
        path.close()
    c.drawPath(path, fill = bool(fill), stroke = bool(stroke))


def draw_text_on_path(c, text, path_points, offset_percent, font_name, font_size, fill_color=None, text_anchor='start',
                      offset_y=0, is_bold=False):
    """Draw text along path."""
    if not path_points or not text:
        return
    text = text.replace(' ', '')
    x, y, angle = point_at_length(path_points, path_length(path_points) * (offset_percent / 100.0))
    actual_font = font_name + '-Bold' if is_bold else font_name
    ttf = pdfmetrics.fonts[actual_font].ttf
    # Ring labels ('f', 'Df', 'Lf', ...) sit centered on the symbol, and their furanose f is set in the family's italic
    italic_f = text.endswith('f') and abs(offset_y - 0.5 * font_size) < 0.01
    # Tracking scales with the label, so a larger dim does not squeeze it
    char_space = 0 if italic_f else 0.05 * font_size
    c.saveState()
    c.translate(x, y)
    c.rotate(angle)
    # The carrier runs right-to-left on the page (vertical mode turns some bonds that way), so turn the label upright on
    # the same side of the line
    if c.state['ctm'][0] < -1e-6:
        c.rotate(180)
        offset_y = ttf.cap_height / ttf.units_per_em * font_size - offset_y
    if offset_y:
        c.translate(0, offset_y)
    if text_anchor in ('middle', 'end'):
        text_width = pdfmetrics.stringWidth(text, actual_font, font_size) + char_space * (len(text) - 1)
        c.translate(-text_width / (2 if text_anchor == 'middle' else 1), 0)
    if fill_color:
        c.setFillColorRGB(*fill_color)
    c.setFont(actual_font, font_size)
    c.scale(1, -1)
    if italic_f:
        c.drawString(0, 0, text[:-1])
        c.translate(pdfmetrics.stringWidth(text[:-1], actual_font, font_size), 0)
        face = svgin.italic_of(actual_font)
        if face:
            # The family's own italic f, whose advance is the upright's; a lone f's ink goes where the upright f's sits,
            # so it stays centered on its symbol, while after a letter it keeps its place in the label
            if text == 'f':
                middle = [(lambda xs: (min(xs) + max(xs)) / 2 / t.units_per_em)(
                    [a[i] for _, a in t.outline(t.gid('f')) for i in range(0, len(a), 2)])
                    for t in (ttf, pdfmetrics.fonts[face].ttf)]
                c.translate((middle[0] - middle[1]) * font_size, 0)
            c.setFont(face, font_size)
        else:
            # Without an italic face the upright f leans; only a lone f is pulled back to stay centered
            c.transform(1, 0, svgin.ITALIC, 1, -svgin.ITALIC * font_size / 2 if text == 'f' else 0, 0)
        c.drawString(0, 0, 'f')
    else:
        c.drawString(0, 0, text, charSpace = char_space)
    c.restoreState()


def calculate_points(ops):
    """A path's points, for laying a label along it and for its box."""
    points = []
    for op in ops:
        if op[0] != 'h':
            points.append(op[-2:])
        elif points and points[0] != points[-1]:
            points.append(points[0])
    return points


def _grad_num(el, key, default):
    raw = el.get(key)
    if raw is None:
        return default
    return float(raw.replace('%', '')) / 100 if '%' in raw else float(raw)


def _gradient_fill(c, fill, gradients, bbox):
    """Set the gradient that `fill` names on the canvas, over the shape's box, and return its first color, which stands
    in for the flat fill, or None where the gradient is missing or has no stops, which leaves the shape without one."""
    grad = gradients.get(fill)
    if not grad or not grad['stops']:
        return None
    coords, (x0, y0, x1, y1) = grad['coords'], bbox
    if not grad['user_space']:
        # Fractions of the shape's box
        w, h = x1 - x0, y1 - y0
        coords = ((x0 + w * coords[0], y0 + h * coords[1], coords[2] * max(w, h)) if grad['kind'] == 'radial' else
                  (x0 + w * coords[0], y0 + h * coords[1], x0 + w * coords[2], y0 + h * coords[3]))
    c.setFillGradient(grad['kind'], coords, grad['stops'])
    return grad['stops'][0][1][:3]


def parse_svg_dimensions(root):
    """Parse SVG dimensions and viewbox."""
    width, height = svgin._num(root.get('width'), 100.0), svgin._num(root.get('height'), 100.0)
    box = [float(v) for v in svgin._NUM.findall(root.get('viewBox', ''))]
    if len(box) != 4 or box[2] <= 0 or box[3] <= 0:
        box = [0.0, 0.0, width or 1.0, height or 1.0]
    return width, height, box[0], box[1], width / box[2], height / box[3]


def _parse_inline_style(style_str):
    """The declarations of an inline style attribute."""
    items = [item.split(':', 1) for item in (style_str or '').split(';') if ':' in item]
    return {k.strip(): v.strip() for k, v in items}


def _resolve_paint(elem, default_fill=None, default_width=1.0):
    """An element's fill (RGB with alpha, a gradient's id, or None), stroke (RGB with alpha or None), and stroke width,
    from its inline style and attributes, each alpha the channel's opacity times the element's. Without a fill, a
    stroked shape has none and any other is black, unless `default_fill` says otherwise."""
    get = {**elem.attrib, **_parse_inline_style(elem.get('style'))}.get
    opacity, stroke = svgin._num(get('opacity'), 1.0), get('stroke')
    fill = parse_color(get('fill') or default_fill or ('none' if stroke else 'black'))
    stroke = parse_color(stroke)
    if isinstance(fill, tuple):
        fill += (opacity * svgin._num(get('fill-opacity'), 1.0), )
    stroke = stroke + (opacity * svgin._num(get('stroke-opacity'), 1.0), ) if isinstance(stroke, tuple) else None
    return fill, stroke, svgin._num(get('stroke-width'), default_width)


def _resolve_dash(elem):
    """The dash pattern of an element's stroke-dasharray, or None."""
    raw = _parse_inline_style(elem.get('style')).get('stroke-dasharray', elem.get('stroke-dasharray'))
    return [float(v) for v in svgin._NUM.findall(raw or '')] or None


def extract_defs(root, in_defs, elem_ctm):
    """The paths of the drawing's <defs>, which linkages and labels refer to, and its inline linkages, each by its id,
    and its gradients by theirs."""
    all_paths, all_gradients = {}, {}
    def add(path_id, path, **linkage):
        fill, stroke, width = _resolve_paint(path, default_width = 4.0 if linkage else 1.0)
        ops = svgin.parse_path(path.get('d'))
        all_paths[path_id] = dict(ops = ops, points = calculate_points(ops), dash = _resolve_dash(path), fill = fill,
                                  stroke = stroke, stroke_width = width, **linkage)
    for defs in root.iter(_SVG + 'defs'):
        for path in defs.iter(_SVG + 'path'):
            if path.get('id'):
                add(path.get('id'), path)
        for grad in defs.iter():
            kind = {_SVG + 'radialGradient': 'radial', _SVG + 'linearGradient': 'linear'}.get(grad.tag)
            if not kind or not grad.get('id'):
                continue
            stops = []
            for stop in grad.iter(_SVG + 'stop'):
                style = {**stop.attrib, **_parse_inline_style(stop.get('style'))}
                color, alpha = parse_color(style.get('stop-color', 'white')), svgin._num(style.get('stop-opacity'), 1.0)
                if isinstance(color, tuple):
                    stops.append((_grad_num(stop, 'offset', 0.0), color + (alpha, )))
            keys = (dict(cx = 0.5, cy = 0.5, r = 0.5) if kind == 'radial' else
                    dict(x1 = 0.0, y1 = 0.0, x2 = 1.0, y2 = 0.0))
            all_gradients[grad.get('id')] = dict(
                kind = kind, coords = tuple(_grad_num(grad, k, v) for k, v in keys.items()), stops = stops,
                user_space = grad.get('gradientUnits') == 'userSpaceOnUse')
    for path in root.iter(_SVG + 'path'):
        # glycowork marks its linkages by class; before that, by their width, 0.08 of GlycoDraw's default dim
        if id(path) not in in_defs and ('snfg-linkage' in path.get('class', '') or path.get('stroke-width') == '4.0'):
            path_id = path.get('id') or f"connection_{len(all_paths)}"
            path.set('id', path_id)
            add(path_id, path, is_connection = True, ctm = elem_ctm[id(path)])
    return all_paths, all_gradients


def _apply_ctm(c, elem_ctm, el):
    """Push the element's accumulated ancestor transform; caller restores."""
    c.saveState()
    if elem_ctm[id(el)] != _IDENTITY:
        c.transform(*elem_ctm[id(el)])


def element_transforms(root):
    """Accumulated transform for every element, so nested <g transform=...> is honored.

    glycowork wraps brackets and Domon-Costello Z/Y markers in rotated groups.
    """
    out, stack = {}, [(root, _IDENTITY)]
    while stack:
        el, parent = stack.pop()
        own = el.get('transform')
        m = svgin._mul(svgin._transform(own), parent) if own else parent
        out[id(el)] = m
        stack.extend((child, m) for child in el)
    return out


def find_connection_paths(root, all_paths, elem_ctm):
    """The ids of the paths that are linkages: the inline ones, and those of <defs> that a <use> places with a stroke
    but no fill."""
    connections = {path_id for path_id, info in all_paths.items() if info.get('is_connection')}
    for use in root.iter(_SVG + 'use'):
        path_id = (svgin._href(use) or '').removeprefix('#')
        if path_id in all_paths:
            # A <use> places the def, so its transform is the one that counts
            all_paths[path_id]['ctm'] = elem_ctm[id(use)]
            if all_paths[path_id]['stroke'] and not all_paths[path_id]['fill']:
                connections.add(path_id)
    return connections


def draw_circles_with_gradients(c, root, all_gradients, elem_ctm):
    """Draw circles with gradient fills, which go under everything else."""
    for circle in root.iter(_SVG + 'circle') if all_gradients else ():
        fill = parse_color(circle.get('fill'))
        if isinstance(fill, str):
            _apply_ctm(c, elem_ctm, circle)
            cx, cy, r = (float(circle.get(k, '0')) for k in ('cx', 'cy', 'r'))
            if _gradient_fill(c, fill, all_gradients, (cx - r, cy - r, cx + r, cy + r)):
                c.circle(cx, cy, r, fill = 1, stroke = 0)
            c.restoreState()


def draw_connection_paths(c, connection_path_ids, all_paths, root):
    """Draw connection paths between elements."""
    # Invisible circles are rare, so each path looks through these few rather than through every circle of the drawing
    invisible = [(float(circle.get('cx', '0')), float(circle.get('cy', '0'))) for circle in root.iter(_SVG + 'circle')
                 if circle.get('fill', '') == 'none' and circle.get('stroke', '') in ('none', '')]
    for path_id in sorted(connection_path_ids):
        info = all_paths[path_id]
        c.saveState()
        # Round caps for all linkages
        c.setLineCap(1)
        c.transform(*info['ctm'])
        draw_path(c, shorten_if_invisible_endpoint(info['ops'], invisible), info['stroke'], None, info['stroke_width'],
                  info['dash'])
        c.restoreState()


def shorten_if_invisible_endpoint(ops, invisible):
    """A linkage's ops, 25 units shorter where it ends at an invisible circle, given as (cx, cy): a dangling linkage."""
    if len(ops) < 2 or ops[0][0] != 'm' or ops[-1][0] != 'l':
        return ops
    (x0, y0), (x1, y1) = ops[0][1:], ops[-1][1:]
    length = path_length([(x0, y0), (x1, y1)])
    if length <= 25 or not any(abs(cx - x1) < 1 and abs(cy - y1) < 1 for cx, cy in invisible):
        return ops
    factor = (length - 25) / length
    return ops[:-1] + [('l', x0 + (x1 - x0) * factor, y0 + (y1 - y0) * factor)]


def draw_direct_text(c, text, x, y, font_name, font_size, fill_color=None, text_anchor='start'):
    """Draw text at specified coordinates."""
    c.saveState()
    x -= pdfmetrics.stringWidth(text, font_name, font_size) * {'middle': 0.5, 'end': 1.0}.get(text_anchor, 0.0)
    if isinstance(fill_color, tuple):
        c.setFillColorRGB(*fill_color)
    # The canvas is flipped already (scale 1, -1), so flip back for the text to be right side up
    c.translate(x, y)
    c.scale(1, -1)
    c.setFont(font_name, font_size)
    c.drawString(0, 0, text)
    c.restoreState()


def process_text_elements(c, root, all_paths, elem_ctm):
    """Process and draw text elements including text on paths."""
    em = lambda el: svgin._num(el.get('dy')) if 'em' in el.get('dy', '') else 0.0
    for text in root.iter(_SVG + 'text'):
        _apply_ctm(c, elem_ctm, text)
        font_size = float(text.get('font-size', '12'))
        fill = parse_color(text.get('fill', '#000000'))
        anchor = text.get('text-anchor', 'start')
        if text.get('x') is not None and text.get('y') is not None:
            # Text at a point, on one line or, as svgdraw writes several, in a tspan each that moves down from the last
            y, single = float(text.get('y')), (text.text or '').strip()
            if single and text.get('dominant-baseline') == 'central':
                ttf = pdfmetrics.fonts[font_to_use].ttf
                y += (ttf.ascent + ttf.descent) / 2 / ttf.units_per_em * font_size
            for line in [text] if single else text.iterfind(_SVG + 'tspan'):
                y += em(line) * font_size
                draw_direct_text(c, (line.text or '').strip(), float(line.get('x', text.get('x'))), y, font_to_use,
                                 font_size, fill, anchor)
        for textpath in text.iter(_SVG + 'textPath'):
            path_id = (svgin._href(textpath) or '').removeprefix('#')
            if path_id not in all_paths:
                continue
            points, content, offset_y, is_bold = all_paths[path_id]['points'], '', 0, False
            for tspan in textpath.iter(_SVG + 'tspan'):
                if tspan.text:
                    content += tspan.text
                    if 'em' in tspan.get('dy', ''):
                        offset_y = em(tspan) * font_size
                        # Where glycowork's add_customization puts a modification, which is bold
                        is_bold = is_bold or abs(em(tspan) + 3.15) < 0.01
            start = textpath.get('startOffset', '50%')
            total = 100.0 if '%' in start else path_length(points)
            draw_text_on_path(c, content or textpath.text, points, svgin._num(start) / total * 100 if total else 0.0,
                              font_to_use, font_size, fill, anchor, offset_y = offset_y, is_bold = is_bold)
        c.restoreState()


def _render_svg_to_pdf_canvas(svg_data: str | bytes, pdf_target: str | Path | BytesIO | None,
                              shadow: bool | dict = False, sticker: bool | dict = False) -> canvas.Canvas:
    root = svgin.parse_xml(svg_data)
    width, height, vb_x, vb_y, scale_x, scale_y = parse_svg_dimensions(root)
    unit = 72.0 / 25.4 if width <= 20 and height <= 20 else 1.0
    c = canvas.Canvas(pdf_target, pagesize = (width * unit, height * unit))
    c.shadow, c.sticker = shadow, sticker
    alt_text = root.get('aria-label')
    if alt_text:
        c.setTitle(alt_text.replace("SNFG diagram of ", "").split(" drawn in")[0])
        c.setAuthor("GlycoDraw")
        c.setSubject("Glycan Visualization")
        c.setKeywords(f"glycan;carbohydrate;glycowork;Description: {alt_text}")
        c.setAlt(alt_text)
    elem_ctm = element_transforms(root)
    in_defs = {id(node) for defs in root.iter(_SVG + 'defs') for node in defs.iter()}
    all_paths, all_gradients = extract_defs(root, in_defs, elem_ctm)
    connection_path_ids = find_connection_paths(root, all_paths, elem_ctm)
    # A millimeter-sized page needs the drawing scaled with it, or it fills only the bottom-left 35% of the page
    c.translate(0, height * unit)
    c.scale(unit, -unit)
    c.translate(-vb_x * scale_x, -vb_y * scale_y)
    c.scale(scale_x, scale_y)
    draw_circles_with_gradients(c, root, all_gradients, elem_ctm)
    draw_connection_paths(c, connection_path_ids, all_paths, root)
    for tag, keys, default in (('circle', ('cx', 'cy', 'r', 'r'), None),
                               ('rect', ('x', 'y', 'width', 'height'), 'none'),
                               ('ellipse', ('cx', 'cy', 'rx', 'ry'), 'black')):
        for el in root.iter(_SVG + tag):
            fill, stroke, stroke_width = _resolve_paint(el, default)
            a, b, w, h = (float(el.get(k, '0')) for k in keys)
            _apply_ctm(c, elem_ctm, el)
            if tag == 'circle':
                # Its gradient is drawn already, under the linkages
                fill = None if isinstance(fill, str) else fill
            elif isinstance(fill, str):
                fill = _gradient_fill(c, fill, all_gradients, (a, b, a + w, b + h) if tag == 'rect' else
                                      (a - w, b - h, a + w, b + h))
            if _set_paint(c, stroke, fill, stroke_width):
                if tag == 'rect':
                    c.setLineJoin(1)
                    c.rect(a, b, w, h, fill = bool(fill), stroke = bool(stroke))
                else:
                    c.ellipse(a - w, b - h, a + w, b + h, fill = bool(fill), stroke = bool(stroke))
            c.restoreState()
    for el in root.iter(_SVG + 'path'):
        if id(el) in in_defs or el.get('id', '') in connection_path_ids:
            continue
        ops = svgin.parse_path(el.get('d'))
        if not ops:
            continue
        fill, stroke, stroke_width = _resolve_paint(el)
        # RDKit states its caps and joins on every bond, and its ring joints are open polylines, so its paths are drawn
        # as they stand; GlycoDraw's elements have no style attribute
        style = _parse_inline_style(el.get('style'))
        line = ((svgin._CAP.get(style.get('stroke-linecap'), 0), svgin._JOIN.get(style.get('stroke-linejoin'), 0))
                if 'stroke-linecap' in style or 'stroke-linejoin' in style else None)
        _apply_ctm(c, elem_ctm, el)
        if isinstance(fill, str):
            xs, ys = zip(*calculate_points(ops))
            fill = _gradient_fill(c, fill, all_gradients, (min(xs), min(ys), max(xs), max(ys)))
        draw_path(c, ops, stroke, fill, stroke_width, _resolve_dash(el), line)
        c.restoreState()
    process_text_elements(c, root, all_paths, elem_ctm)
    return c


def convert_chem_to_file(svg_data: str | bytes, file_path: str | Path | None = None, return_bytes: bool = False):
    ext = 'png' if file_path is None else str(file_path).lower().split('.')[-1]
    if ext not in ('png', 'pdf'):
        raise ValueError(f"Unsupported extension: {ext}")
    if file_path is None and not return_bytes:
        raise ValueError("file_path must be provided for PNG output if not returning bytes.")
    target = BytesIO() if return_bytes else file_path
    canvas_obj = _render_svg_to_pdf_canvas(svg_data, target)
    if ext == 'pdf':
        canvas_obj.save()
        return target.getvalue() if return_bytes else None
    # RDKit's drawings render at a fixed 300 dpi
    png = canvas_obj.to_png(300 / 72.0, 300 / 72.0)
    if return_bytes:
        return png
    Path(file_path).write_bytes(png)


def convert_svg_to_pdf(svg_data: str | bytes, pdf_file_path: str | Path, return_canvas: bool = False,
                       chem: bool = False, shadow: bool | dict = False, sticker: bool | dict = False):
    if chem:
        return convert_chem_to_file(svg_data, file_path = pdf_file_path)
    canvas_obj = _render_svg_to_pdf_canvas(svg_data, pdf_file_path, shadow, sticker)
    if return_canvas:
        return canvas_obj
    canvas_obj.save()


def convert_svg_to_png(svg_data: str | bytes, png_file_path: str | Path | None = None, output_width: int | None = None,
                       output_height: int | None = None, scale: float | None = None, return_bytes: bool = False,
                       chem: bool = False, background: tuple | None = None, shadow: bool | dict = False,
                       sticker: bool | dict = False):
    if chem:
        return convert_chem_to_file(svg_data, file_path = png_file_path, return_bytes = return_bytes)
    if not return_bytes and png_file_path is None:
        raise ValueError("png_file_path must be provided if return_bytes is False.")
    canvas_obj = _render_svg_to_pdf_canvas(svg_data, None, shadow, sticker)
    # Either size alone keeps the page's proportions
    zoom_x = zoom_y = scale
    if scale is None:
        zoom_x = output_width and output_width / (canvas_obj.width if canvas_obj.width > 1e-3 else 1.0)
        zoom_y = output_height and output_height / (canvas_obj.height if canvas_obj.height > 1e-3 else 1.0)
    png = canvas_obj.to_png(zoom_x or zoom_y or 1.0, zoom_y or zoom_x or 1.0, background,
                            texts = (('alt', canvas_obj.alt), ) if canvas_obj.alt else ())
    if return_bytes:
        return png
    Path(png_file_path).write_bytes(png)


def pdf_to_svg_bytes(svg_string: str | bytes, shadow: bool | dict = False, sticker: bool | dict = False):
    """Round-trip an SNFG SVG through the glycorender display list so the browser sees the PDF geometry."""
    return _render_svg_to_pdf_canvas(svg_string, None, shadow, sticker).to_svg()


def simple_svg_to_pdf(svg_data: str | bytes, pdf_path: str | Path) -> None:
    """Convert composite SVG to PDF without additional glycan-specific rendering."""
    svgin.build(svg_data, str(pdf_path), (font_to_use, font_to_use + '-Bold')).save()


def simple_svg_to_png(svg_data: str | bytes, png_path: str | Path) -> None:
    """Convert composite SVG to PNG without additional glycan-specific rendering."""
    Path(png_path).write_bytes(svgin.build(svg_data, None, (font_to_use, font_to_use + '-Bold')).to_png(
        300 / 72.0, 300 / 72.0))
