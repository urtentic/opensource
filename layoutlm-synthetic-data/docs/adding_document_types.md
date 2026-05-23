# Adding a New Document Type

This walkthrough adds a fictional "Staff Access Card" as a second document type alongside the demo `sample_id_card`.

---

## Step 1: Create your template image

Design a blank template and save it as `assets/staff_access_card.png`. For this example the canvas is **800×500 px**.

---

## Step 2: Measure field positions

Open the template in GIMP (or any pixel-ruler tool):

1. Hover over the **top-left corner** of each fillable text region → note `X, Y`
2. For **static printed text** (headers, field labels), also note `Width, Height` for the bounding box

The `pos` in `field_mappings` is the **baseline anchor** for text rendering (roughly the bottom-left of the first character). The `static_anchors` bbox is `[x, y, width, height]`.

---

## Step 3: Add to `document_types.json`

```json
{
  "document_types": {
    "sample_id_card": { "...": "existing entry" },

    "staff_access_card": {
      "name": "Staff Access Card",
      "description": "Internal staff access card with employee ID and department.",
      "labels": ["EMP_ID", "NAME", "DEPT", "VALID_FROM", "VALID_TO", "O"],
      "templates": [
        {
          "template_id": "staff_access_card_v1",
          "template_name": "Staff Access Card v1",
          "template_path": "assets/staff_access_card.png",
          "faces_dir": "assets/faces/",
          "colors": {
            "red_text": [200, 20, 20],
            "white_text": [240, 240, 240]
          },
          "fonts": {
            "bold": "Roboto-Bold.ttf",
            "normal": "Roboto-Regular.ttf"
          },
          "photo_box": [30, 150, 180, 280],
          "field_mappings": {
            "txt_emp_id": {
              "pos": [250, 130],
              "scale": 1.5,
              "thick": 0,
              "label": "EMP_ID",
              "color": "black",
              "is_bold": true,
              "generator": "employee_id"
            },
            "txt_name": {
              "pos": [250, 210],
              "scale": 1.3,
              "thick": 0,
              "label": "NAME",
              "color": "black",
              "is_bold": true,
              "generator": "full_name"
            },
            "txt_dept": {
              "pos": [250, 275],
              "scale": 1.2,
              "thick": 0,
              "label": "DEPT",
              "color": "black",
              "is_bold": false,
              "generator": "department"
            },
            "txt_valid_from": {
              "pos": [250, 380],
              "scale": 1.1,
              "thick": 0,
              "label": "VALID_FROM",
              "color": "black",
              "is_bold": false,
              "generator": "issue_date"
            },
            "txt_valid_to": {
              "pos": [500, 380],
              "scale": 1.1,
              "thick": 0,
              "label": "VALID_TO",
              "color": "black",
              "is_bold": false,
              "generator": "expiry_date"
            }
          },
          "static_anchors": [
            {"text": "STAFF", "bbox": [30, 25, 100, 40]},
            {"text": "ACCESS", "bbox": [140, 25, 110, 40]},
            {"text": "CARD", "bbox": [260, 25, 85, 40]},
            {"text": "EMP ID:", "bbox": [160, 115, 80, 30]},
            {"text": "NAME:", "bbox": [160, 195, 65, 30]},
            {"text": "DEPARTMENT:", "bbox": [160, 260, 120, 30]},
            {"text": "VALID FROM:", "bbox": [160, 365, 115, 30]},
            {"text": "VALID TO:", "bbox": [430, 365, 95, 30]}
          ]
        }
      ]
    }
  }
}
```

---

## Step 4: Add custom generators (if needed)

The `issue_date` and `expiry_date` generators are built-in. `full_name` is also built-in. You only need custom generators for fields not covered by the defaults.

Add methods to the `DataGenerator` class in **both** `generate_script.py` and `generate_layoutlm.py`:

```python
def generate_employee_id(self, config):
    """Generate a random employee ID: EMP-YYYYNNNNN"""
    import random, string
    year = random.randint(2018, 2025)
    seq = random.randint(10000, 99999)
    return f"EMP-{year}{seq}"

def generate_department(self, config):
    """Generate a random department name"""
    departments = [
        "ENGINEERING", "PRODUCT", "DESIGN", "FINANCE",
        "OPERATIONS", "LEGAL", "SECURITY", "DATA SCIENCE",
        "HUMAN RESOURCES", "MARKETING", "SALES",
    ]
    return random.choice(departments)
```

---

## Step 5: Generate and verify

```bash
# List to confirm the new type appears
python generate_script.py --list

# Generate 5 samples in debug mode to check field placement
python generate_script.py staff_access_card --num-samples 5 --debug --output-dir debug_check

# Open output/images/debug/ to inspect bounding box overlays
open debug_check/images/debug/
```

The debug images show coloured bounding boxes for each entity type with a legend. If any box is misaligned, adjust the `pos` coordinates in `document_types.json` and re-run.

---

## Step 6: Scale up

Once placement looks correct, generate your full dataset:

```bash
python generate_script.py staff_access_card --num-samples 5000 --workers 8
python generate_layoutlm.py staff_access_card --num-samples 5000
```

---

## Multiple template variants

If you have two visual variants of the same card (e.g. blue and green), add both under `"templates"`. The generator distributes samples evenly unless you override:

```json
"templates": [
  {
    "template_id": "staff_access_card_blue",
    "template_path": "assets/staff_access_card_blue.png",
    "...": "..."
  },
  {
    "template_id": "staff_access_card_green",
    "template_path": "assets/staff_access_card_green.png",
    "...": "..."
  }
]
```

```bash
# Generate 600 blue, 400 green
python generate_script.py staff_access_card --num-samples 1000 \
  --template staff_access_card_blue:600 \
  --template staff_access_card_green:400
```

---

## Tips

- **Start with 5–10 samples** and `--debug` before generating thousands. A single misconfigured `pos` coordinate silently misannotates every sample.
- **Consistent label names** across document types improve multi-doc training. `NAME` in one type and `FULL_NAME` in another will split the embedding space unnecessarily.
- **Scale matters**: the `scale` parameter multiplies the global font size (`GLOBAL_FONT_SCALE = 40.5` in `generate_script.py`). `scale: 1.0` → 40 px font. Adjust until the rendered text fits the template region visually.
- **Optional fields**: set `"optional": true` on fields that are sometimes blank. The generator will randomly omit them — this teaches the model not to expect every field on every document.
- **Cross-field dependencies**: `expiry_date` is automatically generated after `issue_date` using the `DataGenerator` context dict. Order matters in `field_mappings` — place `issue_date` before `expiry_date`.
