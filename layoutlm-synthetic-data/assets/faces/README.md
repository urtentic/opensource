# assets/faces/

Place face images here for documents that include a photo field (e.g. ID cards, licences).

This directory is intentionally empty — **do not commit real photographs of people**.

## Recommended: synthetic faces

Use AI-generated faces that have no real counterpart:

- **[This Person Does Not Exist](https://thispersondoesnotexist.com)** — single-image generator
- **[Generated.photos](https://generated.photos)** — dataset of synthetic faces (free tier available)
- **[DALL-E / Stable Diffusion](https://stability.ai)** — generate portrait-style face images

Download a set (50–200 images is enough — the generator rotates through them randomly) and save as `.jpg` or `.png`.

## Format requirements

- Any common image format: `.jpg`, `.jpeg`, `.png`
- Recommended size: at least 200×250 px (the generator resizes to fit the `photo_box` region)
- Front-facing portraits work best

## Enabling photo placement

Photo placement is currently disabled in `generate_script.py` to keep the default setup dependency-free. To enable it, uncomment the block in `generate_synthetic_document()`:

```python
# --- 1. PLACE PHOTO ASSETS ---
if 'photo_box' in template_config and os.path.exists(template_config.get('faces_dir', '')):
    faces_dir = template_config['faces_dir']
    faces = [f for f in os.listdir(faces_dir) if f.endswith(('png','jpg','jpeg'))]
    if faces:
        place_image(img, os.path.join(faces_dir, random.choice(faces)), template_config['photo_box'])
```

Then set `photo_box` in your template config to `[x, y, width, height]` in pixels.
