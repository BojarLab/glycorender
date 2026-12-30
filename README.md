<p align="center">
  <img src="glycorender_logo.png" alt="glycorender Logo" width="400"/>
</p>

# glycorender

A bespoke SVG to PDF/PNG renderer for the GlycoDraw platform, specialized in accurately rendering glycan structures with support for chemical notations and path-based text positioning.

[![PyPI version](https://img.shields.io/pypi/v/glycorender.svg)](https://pypi.org/project/glycorender/)
[![Python Version](https://img.shields.io/pypi/pyversions/glycorender.svg)](https://pypi.org/project/glycorender/)
[![License](https://img.shields.io/github/license/BojarLab/glycorender.svg)](LICENSE)

## Features

- Accurate SVG to PDF and PNG conversion for glycan structures
- Support for text on paths with proper positioning and orientation
- Special handling for monosaccharide properties like "Df" with proper styling
- Gradient fills for circles and shapes
- Precise connection path rendering between glycan elements
- Support for every SVG path command, named colors, and opacity
- Tagged PDFs that carry the drawing's alt text, with labels that can be searched and copied
- Text in Century Gothic wherever it is installed, and elsewhere in the bundled Pyranova, regular, bold, and italic, which takes exactly Century Gothic's room, so a drawing lays out alike on every machine
- Pyranova SNFG, a color font of the Symbol Nomenclature for Glycans: monosaccharide names and linkages typed in it, such as `Neu5Ac(a2-3)Gal(b1-4)GlcNAc`, become symbols joined by labeled bonds, as GlycoDraw draws them, in browsers, viscose labels, and Word

## Installation

```bash
pip install glycorender
```

## Quick Start

```python
from glycorender import convert_svg_to_pdf, convert_svg_to_png

# Convert SVG file to PDF
with open('glycan_structure.svg', 'r') as f:
    svg_data = f.read()
    
convert_svg_to_pdf(svg_data, 'output.pdf')

# Convert SVG file to PNG
convert_svg_to_png(svg_data, 'output.png')

# Or directly from SVG data
svg_data = """..."""
convert_svg_to_pdf(svg_data, 'output.pdf')
convert_svg_to_png(svg_data, 'output.png')
```

## Use Cases

GlycoRender is specifically designed for:

- Converting glycan structure diagrams from GlycoDraw to publication-quality PDFs or PNGs
- Preserving the exact layout and styling of complex carbohydrate representations
- Ensuring chemical notations are properly formatted in the output
- Maintaining the correct connections between monosaccharide units

## API Reference

### `convert_svg_to_pdf(svg_data, pdf_file_path, return_canvas=False, chem=False, shadow=False, sticker=False)`
Renders SVG data to a PDF with embedded, subset fonts.

### `convert_svg_to_png(svg_data, png_file_path=None, output_width=None, output_height=None, scale=None, return_bytes=False, chem=False, background=None, shadow=False, sticker=False)`
Renders SVG data to a PNG. `scale` multiplies the page size (1.0 is 72 dpi, `300 / 72` is 300 dpi), and the resolution is stored in the file, so the PNG is placed at the same physical size as the PDF. `background=None` keeps the background transparent.

Parameters shared by both:
- `svg_data` (str or bytes): SVG content
- `shadow` (bool or dict): soft drop shadow under the monosaccharide symbols; a dict overrides `dx`, `dy`, `blur`, `alpha`, `color`
- `sticker` (bool or dict): die-cut outline around the whole structure; a dict overrides `width`, `color`, `edge`, `edge_color`, `shadow`
- `chem` (bool): the input is an RDKit SVG

### `pdf_to_svg_bytes(svg_string, shadow=False, sticker=False)`
Returns an SVG that looks exactly like the PDF, with text as outlines.

### `simple_svg_to_pdf(svg_data, pdf_path)` / `simple_svg_to_png(svg_data, png_path)`
Render a general matplotlib-style SVG (e.g., a figure with embedded glycans) without glycan-specific handling, honoring matplotlib's stylesheet, runs of `<tspan>`, clip paths, and embedded PNGs.

## Supported SVG Elements

- `<path>`: Support for all path commands (M, L, H, V, C, S, Q, T, A, Z), absolute and relative; with `chem=True`, RDKit's bonds keep the caps and joins it states
- `<circle>` and `<ellipse>`: Support for plain and gradient-filled shapes
- `<rect>`: Support for rectangles with stroke and fill
- `<text>` and `<textPath>`: Support for text placement along paths with proper orientation, and for text at a point, on one or more lines
- `<defs>`: Support for path and gradient definitions
- `<radialGradient>` and `<linearGradient>`: Support for gradients with stops

## Dependencies

- `numpy`

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.