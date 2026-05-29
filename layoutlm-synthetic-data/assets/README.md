# assets/

Place your blank document template images here. This directory is intentionally empty — **no real government document templates are distributed with this project**.

## What goes here

- `your_document_template.png` — a blank (unfilled) version of the document you want to train on
- Optionally: `backgrounds/` — background images for document-in-scene augmentation

## How to create a template

A template is simply a blank version of the document with all static printed elements (logos, borders, field labels, watermarks) visible, but all fillable fields left empty.

**Option A — Design from scratch (recommended for open source use)**

Use any design tool (Figma, Inkscape, Illustrator, Canva) to create a card layout:

1. Set a fixed canvas size, e.g. 1000×650 px for a horizontal card
2. Add your headers, field labels, borders, and any decorative elements
3. Leave the fillable regions blank
4. Export as PNG (lossless is better for annotation accuracy)

**Option B — Scan / photograph a blank form**

If you hold a physical blank form and have permission to use it:

1. Scan at 300 DPI or higher
2. Straighten and crop to the document edges
3. Save as PNG

## Measuring field positions

Once you have a template, you need the pixel coordinates of each fillable field to populate `document_types.json`.

**Using GIMP (free)**:

1. Open the template in GIMP
2. Select `Windows → Dockable Dialogs → Pointer Information`
3. Hover over the start of a text field — note the X, Y pixel coordinates
4. Use the Rectangle Select Tool (`R`) to draw a box around the field — the tool options bar shows X, Y, Width, Height
5. Record the top-left corner position as `"pos": [x, y]` in `field_mappings`

**Measuring static anchors**:

For pre-printed text (headers, field key labels), record the bounding box as `[x, y, width, height]` in the `static_anchors` array.

## Template sizing tips

- Keep all templates for the same document type at **the same pixel dimensions**. The generator normalises bboxes to 0–1000, so sizes must be consistent within a document type.
- Horizontal cards (credit-card aspect ratio ≈ 3.37:2.13) tend to produce more discriminative spatial layouts for LayoutLM.
- 800–1200 px wide is a good range — large enough for accurate bbox measurement, small enough that generation stays fast.

## Face images

Add synthetic face images to `assets/faces/`. See [faces/README.md](faces/README.md).
