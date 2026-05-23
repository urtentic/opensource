# layoutlm-synthetic-data

A production-tested pipeline for generating synthetic document images with LayoutLMv1-compatible annotations. No real documents required.

Built to finetune [microsoft/layoutlm-base-uncased](https://huggingface.co/microsoft/layoutlm-base-uncased) for token-level field extraction from identity and structured documents.

> **Deep dive:** [Finetuning LayoutLMv1 Without a Single Real Document](https://medium.com/urtentic/finetuning-layoutlmv1-without-a-single-real-document) — the full technical writeup on Medium covering the design decisions, augmentation strategy, and OCR simulation behind this pipeline.

---

## Why synthetic data?

Training LayoutLM for document field extraction requires annotated documents at scale. For regulated document types (ID cards, licences, permits), collecting and annotating real documents is:

- **Legally constrained** — privacy regulations prohibit storing real identity documents
- **Expensive** — token-level annotation costs thousands of dollars per document type
- **Hard to scale** — rare document variants and edge cases are difficult to collect

This pipeline generates thousands of fully annotated training samples from a blank template image and a JSON configuration file. No real PII is ever used.

---

## What it produces

For each generated sample, the pipeline outputs:

**Image** (`output/images/sample_0000.jpg`): A rendered document with realistic augmentations applied.

**Annotation** (`output/json/sample_0000.json`): LayoutLMv1-ready JSON with normalised bounding boxes (0–1000 range), per-token BIO NER tags, and reading-order sorted tokens.

```json
{
  "id": "sample_id_card_sample_0000",
  "image_path": "sample_id_card_sample_0000.jpg",
  "tokens": ["SAMPLE", "IDENTITY", "DOCUMENT", "ID", "NO:", "ABC123456DE78", "NAME:", "SMITH", ",", "JOHN", "PAUL"],
  "bboxes": [
    [220, 30, 350, 75],
    [360, 30, 490, 75],
    [500, 30, 640, 75],
    [220, 115, 290, 145],
    [220, 115, 290, 145],
    [300, 115, 560, 145],
    [220, 195, 285, 225],
    [300, 195, 420, 225],
    [425, 195, 445, 225],
    [450, 195, 530, 225],
    [535, 195, 620, 225]
  ],
  "ner_tags": ["O", "O", "O", "O", "O", "B-ID_NO", "O", "B-NAME", "I-NAME", "I-NAME", "I-NAME"]
}
```

`generate_layoutlm.py` also produces JSON-only annotations (no image rendering) with OCR error simulation applied — this is what you feed directly to LayoutLM training.

---

## Installation

```bash
pip install -r requirements.txt
```

Dependencies: `opencv-python`, `numpy`, `Pillow`, `faker`, `tqdm`

---

## Quick start

### 1. Add your template

Place a blank document template image (PNG or JPG) in `assets/`. See [assets/README.md](assets/README.md) for how to create and measure a template.

### 2. Configure your document type

Edit `document_types.json` to define field positions, labels, and data generators. The included `sample_id_card` type is a working demo — replace it or add entries alongside it.

### 3. Generate

```bash
# List available document types
python generate_script.py --list

# Generate 100 samples (images + annotations)
python generate_script.py sample_id_card

# Generate 5000 samples using all CPU cores
python generate_script.py sample_id_card --num-samples 5000 --workers 8

# Generate with debug overlay (draws bounding boxes on images)
python generate_script.py sample_id_card --num-samples 10 --debug

# Generate JSON-only annotations with OCR error simulation
python generate_layoutlm.py sample_id_card --num-samples 5000
```

Output goes to `output/images/` and `output/json/` by default. Override with `--output-dir`.

---

## Two generation modes

### `generate_script.py` — Image + annotation

Renders synthetic field values onto the template image, applies augmentations, and saves both the image and a ground-truth JSON annotation.

**Use this when** you need the image as input to a vision model (LayoutLMv2/v3) or want to verify output visually.

### `generate_layoutlm.py` — JSON-only annotation

Generates annotations without image rendering. Simulates OCR errors (character confusions, word mutations) and coordinate jitter to match what a real OCR engine would return.

**Use this when** finetuning LayoutLMv1, which takes text + layout as input (no visual features). Much faster — generates ~3× more samples per minute.

---

## Configuration reference

### `document_types.json` schema

```json
{
  "document_types": {
    "your_doc_type": {
      "name": "Human-readable name",
      "description": "Description",
      "labels": ["FIELD_A", "FIELD_B", "O"],
      "templates": [
        {
          "template_id": "unique_id",
          "template_name": "Descriptive name",
          "template_path": "assets/your_template.png",
          "faces_dir": "assets/faces/",
          "colors": {
            "red_text": [180, 30, 30],
            "white_text": [245, 245, 245]
          },
          "fonts": {
            "bold": "Roboto-Bold.ttf",
            "normal": "Roboto-Regular.ttf"
          },
          "photo_box": [x, y, width, height],
          "field_mappings": { ... },
          "static_anchors": [ ... ]
        }
      ]
    }
  }
}
```

### Field mapping options

| Key | Type | Description |
|---|---|---|
| `pos` | `[x, y]` | Pixel position on template |
| `scale` | float | Font scale multiplier (1.0 = base size) |
| `label` | string | NER label (e.g. `"NAME"`) or `"O"` for static text |
| `color` | string | `"black"`, `"red"`, or `"white"` |
| `is_bold` | bool | Use bold font variant |
| `generator` | string | Data generator method name (see below) |
| `optional` | bool | Field may be omitted at random (default `false`) |
| `nullable` | bool | Field may render a dash instead of a value |
| `null_probability` | float | Probability of null when `nullable: true` (default `0.2`) |

### Built-in data generators

| Generator | Output example |
|---|---|
| `static` | Fixed value from `"value"` key |
| `license_number` | `ABC12345DE67` |
| `date_of_birth` | `14-03-1987` |
| `issue_date` | `01-06-2022` |
| `expiry_date` | `01-06-2027` (based on `issue_date`) |
| `full_name` | `OKAFOR , JAMES EMEKA` |
| `address_line1` | `42 BLESSING ESTATE` |
| `address_line2` | `SURULERE` |
| `state_country` | `IKEJA , LAGOS` |
| `sex` | `M` or `F` |
| `height` | `1.75M` |
| `blood_group` | `O +` |
| `eu_surname` | `MÜLLER` |
| `eu_given_names` | `HANS-PETER` |
| `eu_license_number` | `PL 123456 78` |
| `eu_authority` | `LANDRATSAMT MÜNCHEN` |
| `eu_birth_place` | `KRAKÓW` |
| `eu_issue_date` | `01.06.2022` |
| `eu_expiry_date` | `01.06.2032` |
| `eu_address_line1` | `HAUPTSTRASSE 42/7` |
| `eu_address_line2` | `80331 MÜNCHEN` |

### Static anchors

Static anchors are pre-printed text on the template (headers, field labels). They are measured in GIMP format `[x, y, width, height]` in pixels and always labelled `O`:

```json
"static_anchors": [
  {"text": "DATE OF BIRTH:", "bbox": [220, 260, 130, 30]}
]
```

Field keys matching EU Directive 2006/126/EC (e.g. `"1."`, `"4a."`) are automatically assigned `_KEY` labels so the model learns to use them as positional anchors.

---

## Augmentation pipeline

Both geometric and photometric augmentations are applied to simulate real-world document capture conditions. All are calibrated to stay within the range a typical OCR pre-processing pipeline leaves behind.

| Augmentation | Range | Probability |
|---|---|---|
| Rotation | ±2° | 60% |
| Translation | ±30 px | 70% |
| Edge crop / border | 5–20 px crop or 10–30 px border | 90% / 10% |
| Gaussian blur | kernel 3–5 | 50% |
| Gaussian noise | σ 2–8 | 40% |
| Brightness/contrast | ±15–20% | 60% |
| Glare spots | 1–2 spots, α 0.15–0.35 | 30% |
| Vignette shadow | corner / edge / radial | 30% |
| Color temperature | warm or cool tint | 40% |
| Motion blur | direction varies, size 3–7 | 15% |
| Saturation shift | ×0.7–1.3 | 40% |
| Sharpening | strength 0.1–0.3 | 15% |
| Document damage | stain / fade / scratch / fold | 25% |

Bounding boxes are updated after every geometric transform (rotation, translation, crop).

---

## OCR error simulation (`generate_layoutlm.py`)

The JSON-only generator applies systematic OCR errors before writing training data, matching what a real OCR engine returns rather than ground-truth text.

**Character confusions** (O↔0, I↔1↔L, S↔5, B↔8, Z↔2, ...):
```
"OKAFOR" → "0KAF0R"
"1994"   → "l994"
```

**Word mutations** (swap, delete, double adjacent characters):
```
"STREET" → "STRSET"
"AVENUE" → "AVNUE"
```

**Word-level abbreviations**:
```
"STREET" → "ST."
"AVENUE" → "AVE"
```

**Coordinate jitter** (±1–5 px, 80% of tokens): simulates the natural imprecision of OCR bounding box detectors.

Configure the error rate at generation time:
```bash
python generate_layoutlm.py sample_id_card --num-samples 5000 --error-rate 0.03
```

---

## Multiple templates

When a document type has multiple templates, samples are distributed evenly by default. Override per-template counts:

```bash
# 300 from template A, 700 from template B
python generate_script.py my_doc_type --num-samples 1000 \
  --template template_a:300 \
  --template template_b:700
```

---

## Finetuning LayoutLMv1

After generating your dataset, load it with Hugging Face:

```python
from transformers import LayoutLMTokenizer, LayoutLMForTokenClassification, Trainer, TrainingArguments
from datasets import Dataset
import json

samples = [json.loads(l) for l in open("output/json/annotations.jsonl")]

label_list = ["O", "B-ID_NO", "I-ID_NO", "B-NAME", "I-NAME",
              "B-DOB", "I-DOB", "B-ADDRESS", "I-ADDRESS",
              "B-ISS_DATE", "I-ISS_DATE", "B-EXP_DATE", "I-EXP_DATE", "B-SEX", "I-SEX"]
label2id = {l: i for i, l in enumerate(label_list)}

tokenizer = LayoutLMTokenizer.from_pretrained("microsoft/layoutlm-base-uncased")

def tokenize(example):
    return tokenizer(
        example["tokens"],
        boxes=example["bboxes"],
        word_labels=[label2id[t] for t in example["ner_tags"]],
        truncation=True, padding="max_length", max_length=512,
        is_split_into_words=True, return_tensors="pt",
    )

dataset = Dataset.from_list(samples).map(tokenize, remove_columns=["tokens","bboxes","ner_tags","id","image_path"])

model = LayoutLMForTokenClassification.from_pretrained(
    "microsoft/layoutlm-base-uncased", num_labels=len(label_list)
)

Trainer(
    model=model,
    args=TrainingArguments(output_dir="./layoutlm-finetuned", num_train_epochs=5,
                           per_device_train_batch_size=8, learning_rate=5e-5, fp16=True),
    train_dataset=dataset,
).train()
```

---

## Adding a custom generator

Add a method to the `DataGenerator` class in `generate_script.py` (and `generate_layoutlm.py` if using the JSON-only path):

```python
def generate_national_id_number(self, config):
    prefix = random.choice(["NIN", "NID", "ID"])
    digits = ''.join(random.choices(string.digits, k=11))
    return f"{prefix}{digits}"
```

Then reference it in `document_types.json`:
```json
"txt_id_no": {
  "generator": "national_id_number",
  "label": "ID_NO",
  ...
}
```

See [docs/adding_document_types.md](docs/adding_document_types.md) for a full walkthrough.

---

## Project structure

```
layoutlm-synthetic-data/
├── generate_script.py        # Image + annotation generation
├── generate_layoutlm.py      # JSON-only generation with OCR simulation
├── document_types.json       # Document type configurations
├── requirements.txt
├── Roboto-Regular.ttf        # Default font (Apache 2.0)
├── Roboto-Bold.ttf
├── assets/
│   ├── README.md             # How to prepare template images
│   └── faces/
│       └── README.md         # How to add face images
├── docs/
│   └── adding_document_types.md
└── output/                   # Generated samples (git-ignored)
    ├── images/
    └── json/
```

---

## Ethical use

This tool is intended for generating training data for machine learning models only. Do not use it to create fraudulent documents or impersonate any real identity. The pipeline generates entirely fictitious data — no real personal information is used or stored.

---

## License

Apache 2.0 — see [LICENSE](LICENSE).

Roboto font files are licensed under the Apache License 2.0 by Google.
