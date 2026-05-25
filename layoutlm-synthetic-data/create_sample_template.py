"""
Creates assets/sample_id_card.png — the blank template image for the
sample_id_card document type defined in document_types.json.

Layout:
  - Left panel  : x 0–205   (photo placeholder, specimen text)
  - Divider     : x 207
  - Label col   : x 220–360  (matches static_anchors in document_types.json)
  - Value col   : x 300–980  (field values rendered by generate_script.py)

The photo_box in document_types.json [40,180,220,360] is runtime metadata;
the template photo placeholder is drawn here to stay inside the left panel.

Run once before using generate_script.py:
  python3 create_sample_template.py
"""
import os
from PIL import Image, ImageDraw, ImageFont

W, H = 1000, 620

# Colour palette
BG           = (245, 243, 238)   # warm off-white card background
HEADER_BG    = (20, 60, 120)     # dark navy header
HEADER_TEXT  = (255, 255, 255)   # white header text
STRIPE_BG    = (180, 200, 230)   # light blue accent stripe
BORDER_COLOR = (20, 60, 120)
LABEL_COLOR  = (70, 70, 70)      # grey pre-printed field labels
LEFT_PANEL   = (228, 233, 242)   # tinted background for left photo column
PHOTO_BG     = (200, 207, 216)   # photo placeholder fill
PHOTO_BORDER = (110, 122, 140)
DIVIDER      = (180, 185, 195)   # thin horizontal row dividers
COL_DIVIDER  = (150, 160, 175)   # vertical column separator


def load_font(path, size):
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def draw_template():
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    # ── Fonts ──────────────────────────────────────────────────────────────
    font_header = load_font("Roboto-Bold.ttf",    22)
    font_bold   = load_font("Roboto-Bold.ttf",    16)
    font_tiny   = load_font("Roboto-Regular.ttf", 11)

    # ── Outer card border ──────────────────────────────────────────────────
    draw.rectangle([0, 0, W - 1, H - 1], outline=BORDER_COLOR, width=4)
    draw.rectangle([6, 6, W - 7, H - 7], outline=BORDER_COLOR, width=1)

    # ── Header bar (y 0–88) ────────────────────────────────────────────────
    draw.rectangle([0, 0, W, 88], fill=HEADER_BG)
    draw.rectangle([0, 88, W, 93], fill=STRIPE_BG)   # thin accent stripe

    # Header text — positions match static_anchors in document_types.json
    draw.text((220, 30), "SAMPLE",   font=font_header, fill=HEADER_TEXT)
    draw.text((360, 30), "IDENTITY", font=font_header, fill=HEADER_TEXT)
    draw.text((500, 30), "DOCUMENT", font=font_header, fill=HEADER_TEXT)
    draw.text((222, 60), "FEDERAL REPUBLIC OF NIGERIA", font=font_tiny,
              fill=(180, 200, 230))

    # ── Left panel background (x 0–205) ───────────────────────────────────
    draw.rectangle([0, 93, 205, H], fill=LEFT_PANEL)

    # Specimen notice above the photo
    draw.text((18, 100), "SPECIMEN",    font=font_tiny, fill=(120, 130, 155))
    draw.text((18, 115), "NOT FOR USE", font=font_tiny, fill=(120, 130, 155))

    # Photo placeholder — kept entirely within the left panel (x 18–187)
    draw.rectangle([18, 155, 187, 555], fill=PHOTO_BG, outline=PHOTO_BORDER, width=2)
    draw.text((55, 325), "[ PHOTO ]", font=font_bold,  fill=PHOTO_BORDER)
    draw.text((68, 348), "HOLDER",    font=font_tiny,  fill=PHOTO_BORDER)

    # ── Vertical column divider ────────────────────────────────────────────
    draw.line([(207, 93), (207, H - 40)], fill=COL_DIVIDER, width=2)

    # ── Field label column (x 220+) ────────────────────────────────────────
    # Positions exactly match static_anchors in document_types.json
    labels = [
        ("ID NO:",         220, 115),
        ("NAME:",          220, 195),
        ("DATE OF BIRTH:", 220, 260),
        ("SEX:",           220, 320),
        ("ADDRESS:",       220, 380),
        ("ISSUED:",        220, 475),
        ("EXPIRES:",       470, 475),
    ]
    for text, x, y in labels:
        draw.text((x, y), text, font=font_bold, fill=LABEL_COLOR)

    # ── Horizontal row dividers (right panel only) ─────────────────────────
    for dy in [107, 185, 248, 308, 368, 462, 565]:
        draw.line([(210, dy), (W - 20, dy)], fill=DIVIDER, width=1)

    # ── Bottom bar ─────────────────────────────────────────────────────────
    draw.rectangle([0, H - 40, W, H], fill=HEADER_BG)
    draw.text((20, H - 27),
              "FEDERAL ROAD SAFETY COMMISSION  —  SPECIMEN DOCUMENT  —  NOT VALID",
              font=font_tiny, fill=(160, 185, 220))

    # ── Diagonal "SAMPLE" watermark (right panel only) ────────────────────
    wm = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    wm_draw = ImageDraw.Draw(wm)
    wm_font = load_font("Roboto-Bold.ttf", 70)
    wm_draw.text((380, 250), "SAMPLE", font=wm_font, fill=(215, 215, 215, 55))
    wm_rotated = wm.rotate(20, expand=False)
    img = Image.alpha_composite(img.convert("RGBA"), wm_rotated).convert("RGB")

    return img


if __name__ == "__main__":
    os.makedirs("assets", exist_ok=True)
    out_path = "assets/sample_id_card.png"
    template = draw_template()
    template.save(out_path, "PNG")
    print(f"Template saved to {out_path}  ({template.width}×{template.height} px)")
