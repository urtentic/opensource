#!/usr/bin/env python3
"""
LayoutLMv1 Synthetic Data Generator

Generates JSON annotations for LayoutLMv1 training without image generation.
Output format: tokens, bounding boxes (normalized 0-1000), and NER tags.

Features:
- Coordinate jitter for position variety
- OCR error simulation for robustness
- Text length variations
- Debug mode for visual bbox verification
"""

import string
import os
import random
import json
import argparse
from faker import Faker
from multiprocessing import Pool, cpu_count

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False

# Optional imports for debug visualization
try:
    from PIL import Image, ImageDraw, ImageFont
    import cv2
    import numpy as np
    DEBUG_AVAILABLE = True
except ImportError:
    DEBUG_AVAILABLE = False

# Global list to store annotations for the current document
current_annotations = []


# ================= DEBUG VISUALIZATION =================

def draw_debug_image(annotations, template_path, output_path, doc_width=1000, doc_height=1000, script_dir=None):
    """
    Draw bounding boxes on template image for visual debugging.
    Merges consecutive B-/I- spans, skips O labels, adds a side legend panel.
    """
    if not DEBUG_AVAILABLE:
        print("Warning: Debug visualization requires PIL, cv2, numpy. Install with: pip install pillow opencv-python numpy")
        return False

    img = None

    # Resolve template path (may be relative to script directory)
    if template_path:
        if os.path.exists(template_path):
            img = cv2.imread(template_path)
        elif script_dir:
            full_path = os.path.join(script_dir, template_path)
            if os.path.exists(full_path):
                img = cv2.imread(full_path)

    if img is None:
        if template_path:
            print(f"Warning: Could not load template {template_path}, creating blank canvas")
        img = np.ones((doc_height, doc_width, 3), dtype=np.uint8) * 240

    debug_img = img.copy()
    h, w = debug_img.shape[:2]

    label_colors = {
        'LIC_NO':        (0, 255, 0),
        'NAME':          (255, 80, 80),
        'SURNAME':       (255, 80, 80),
        'GIVEN_NAMES':   (200, 80, 255),
        'DOB':           (0, 255, 255),
        'BIRTH_PLACE':   (0, 0, 220),
        'ISS_DATE':      (255, 0, 255),
        'EXP_DATE':      (128, 0, 220),
        'AUTHORITY':     (255, 180, 0),
        'ADMIN_NO':      (0, 255, 128),
        'ADDRESS':       (255, 165, 0),
        'SEX':           (0, 128, 255),
        'HEIGHT':        (180, 255, 60),
        'BLOOD_GROUP':   (60, 60, 255),
        'BG':            (60, 60, 255),
        'F_MARKS':       (180, 105, 255),
        'LOC':           (100, 200, 100),
        'LOCATION':      (100, 200, 100),
        'SURNAME_KEY':   (180, 180, 0),
        'GIVEN_NAMES_KEY': (180, 180, 0),
        'DOB_KEY':       (180, 180, 0),
        'ISS_DATE_KEY':  (180, 180, 0),
        'EXP_DATE_KEY':  (180, 180, 0),
        'AUTHORITY_KEY': (180, 180, 0),
        'ADMIN_NO_KEY':  (180, 180, 0),
        'LIC_NO_KEY':    (180, 180, 0),
        'ADDRESS_KEY':   (180, 180, 0),
        'FIELD_MARKER':  (100, 100, 100),
    }
    default_color = (255, 255, 255)

    for annotation in annotations:
        label = annotation['label']
        if label == 'O':
            continue
        base_label = label.split('-')[-1] if '-' in label else label
        bbox = annotation['bbox']
        color = label_colors.get(base_label, default_color)
        x1 = int((bbox[0] / 1000.0) * w)
        y1 = int((bbox[1] / 1000.0) * h)
        x2 = int((bbox[2] / 1000.0) * w)
        y2 = int((bbox[3] / 1000.0) * h)
        cv2.rectangle(debug_img, (x1, y1), (x2, y2), color, 1)

    # Legend panel — only labels that appear in this image
    seen_labels = []
    seen_set = set()
    for annotation in annotations:
        label = annotation['label']
        base_label = label.split('-')[-1] if '-' in label else label
        if base_label != 'O' and base_label not in seen_set:
            seen_labels.append(base_label)
            seen_set.add(base_label)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.45
    font_thickness = 1
    row_h = 22
    swatch_size = 14
    padding = 10

    max_text_w = max(
        cv2.getTextSize(lbl, font, font_scale, font_thickness)[0][0]
        for lbl in seen_labels
    ) if seen_labels else 60
    panel_w = swatch_size + 8 + max_text_w + padding * 2
    panel_h = max(h, len(seen_labels) * row_h + padding * 2)

    panel = np.zeros((panel_h, panel_w, 3), dtype=np.uint8)
    panel[:] = (30, 30, 30)

    for i, lbl in enumerate(seen_labels):
        color = label_colors.get(lbl, default_color)
        y_top = padding + i * row_h
        cy = y_top + swatch_size // 2
        cv2.rectangle(panel, (padding, y_top), (padding + swatch_size, y_top + swatch_size), color, -1)
        cv2.putText(panel, lbl, (padding + swatch_size + 6, cy + 5), font, font_scale, color, font_thickness)

    if h < panel_h:
        pad = np.zeros((panel_h - h, w, 3), dtype=np.uint8)
        debug_img = np.vstack([debug_img, pad])

    composite = np.hstack([panel, debug_img])

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    cv2.imwrite(output_path, composite)
    return True


def create_summary_legend(output_dir):
    """Create a legend image explaining the color coding"""
    if not DEBUG_AVAILABLE:
        return

    # Create legend image
    legend_height = 380
    legend_width = 400
    img = np.ones((legend_height, legend_width, 3), dtype=np.uint8) * 255

    label_colors = {
        'LIC_NO': ((0, 255, 0), 'License/VIN Number'),
        'NAME': ((255, 0, 0), 'Name'),
        'DOB': ((0, 255, 255), 'Date of Birth'),
        'ISS_DATE': ((255, 0, 255), 'Issue Date'),
        'EXP_DATE': ((128, 0, 128), 'Expiry Date'),
        'ADDRESS': ((255, 165, 0), 'Address'),
        'SEX': ((0, 128, 255), 'Sex/Gender'),
        'HEIGHT': ((0, 200, 200), 'Height'),
        'BG': ((200, 100, 100), 'Blood Group'),
        'F_MARKS': ((180, 105, 255), 'Facial Marks'),
        'LOC': ((100, 200, 100), 'Location'),
        'O': ((128, 128, 128), 'Other (static text)'),
    }

    y_offset = 30
    cv2.putText(img, "Label Color Legend", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    y_offset += 35

    for label, (color, description) in label_colors.items():
        # Draw color box
        cv2.rectangle(img, (10, y_offset - 15), (30, y_offset + 5), color, -1)
        cv2.rectangle(img, (10, y_offset - 15), (30, y_offset + 5), (0, 0, 0), 1)

        # Draw label text
        cv2.putText(img, f"{label}: {description}", (40, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        y_offset += 25

    legend_path = os.path.join(output_dir, 'debug', 'legend.png')
    os.makedirs(os.path.dirname(legend_path), exist_ok=True)
    cv2.imwrite(legend_path, img)


# ================= OCR ERROR SIMULATOR =================

class OCRErrorSimulator:
    """
    Simulates common OCR errors to make the model robust to real-world noise.
    """

    # Common OCR character confusions
    CHAR_CONFUSIONS = {
        'O': ['0', 'Q', 'D'],
        '0': ['O', 'Q', 'D'],
        'I': ['1', 'L', '|', 'l'],
        '1': ['I', 'L', '|', 'l'],
        'L': ['1', 'I', '|'],
        'S': ['5', '$'],
        '5': ['S', '$'],
        'B': ['8', '3'],
        '8': ['B', '3'],
        'G': ['6', 'C'],
        '6': ['G', 'b'],
        'Z': ['2', '7'],
        '2': ['Z', '7'],
        'E': ['3', 'F'],
        'A': ['4', 'R'],
        'T': ['7', '+'],
        'D': ['O', '0'],
        'Q': ['O', '0', '9'],
        'U': ['V', 'W'],
        'V': ['U', 'W', 'Y'],
        'M': ['N', 'W'],
        'N': ['M', 'H'],
        'C': ['G', '(', '['],
        'P': ['R', 'F'],
        'H': ['N', 'K'],
        '-': ['_', '—', '–'],
        '.': [',', '·'],
        ',': ['.', '\''],
    }

    # Common OCR word-level errors
    WORD_ERRORS = {
        'STREET': ['STRFET', 'ST.', 'STR', 'STRE ET'],
        'AVENUE': ['AVE', 'AVE.', 'AVFNUE', 'AV'],
        'ROAD': ['RD', 'RD.', 'ROAO'],
        'ESTATE': ['EST', 'EST.', 'FSTATE'],
        'CLOSE': ['CL', 'CL.', 'CLOSF'],
        'DRIVE': ['DR', 'DR.', 'DRIVF'],
        'LANE': ['LN', 'LN.', 'LANF'],
        'MALE': ['MALF', 'M', 'MAL E'],
        'FEMALE': ['FEMALF', 'F', 'FEM ALE'],
        'LAGOS': ['LAG0S', 'LAGDS'],
        'ABUJA': ['A8UJA', 'ARUJA'],
    }

    def __init__(self, error_rate=0.05):
        """
        Initialize OCR error simulator.
        error_rate: probability of introducing an error (0.0 to 1.0)
        """
        self.error_rate = error_rate

    def maybe_add_char_error(self, char):
        """Potentially replace a character with an OCR confusion"""
        if random.random() < self.error_rate and char.upper() in self.CHAR_CONFUSIONS:
            confused = random.choice(self.CHAR_CONFUSIONS[char.upper()])
            return confused if char.isupper() else confused.lower()
        return char

    def simulate_errors(self, text):
        """
        Apply OCR-like errors to text.
        Returns modified text with potential errors.
        """
        if random.random() > self.error_rate * 3:  # Most text is clean
            return text

        # Check for whole word replacements first
        text_upper = text.upper()
        if text_upper in self.WORD_ERRORS and random.random() < self.error_rate:
            replacement = random.choice(self.WORD_ERRORS[text_upper])
            return replacement if text.isupper() else replacement.lower()

        # Character-level errors
        error_type = random.choice(['char_swap', 'char_delete', 'char_double', 'char_confuse', 'none', 'none', 'none'])

        if error_type == 'none' or len(text) < 2:
            return text

        text_list = list(text)

        if error_type == 'char_swap' and len(text) >= 2:
            # Swap two adjacent characters
            idx = random.randint(0, len(text) - 2)
            text_list[idx], text_list[idx + 1] = text_list[idx + 1], text_list[idx]

        elif error_type == 'char_delete' and len(text) >= 3:
            # Delete a character (not first or last)
            idx = random.randint(1, len(text) - 2)
            text_list.pop(idx)

        elif error_type == 'char_double' and len(text) >= 2:
            # Double a character
            idx = random.randint(0, len(text) - 1)
            text_list.insert(idx, text_list[idx])

        elif error_type == 'char_confuse':
            # Replace with confused character
            idx = random.randint(0, len(text) - 1)
            text_list[idx] = self.maybe_add_char_error(text_list[idx])

        return ''.join(text_list)

    def add_space_errors(self, text):
        """Simulate spacing errors (merged or split words)"""
        if random.random() > self.error_rate * 2:
            return text

        words = text.split()
        if len(words) < 2:
            return text

        error_type = random.choice(['merge', 'split', 'none', 'none'])

        if error_type == 'merge' and len(words) >= 2:
            # Merge two adjacent words
            idx = random.randint(0, len(words) - 2)
            words[idx] = words[idx] + words[idx + 1]
            words.pop(idx + 1)

        elif error_type == 'split' and any(len(w) > 4 for w in words):
            # Split a long word
            long_words = [(i, w) for i, w in enumerate(words) if len(w) > 4]
            if long_words:
                idx, word = random.choice(long_words)
                split_point = len(word) // 2
                words[idx] = word[:split_point]
                words.insert(idx + 1, word[split_point:])

        return ' '.join(words)

# ================= CONFIGURATION LOADER =================

def load_document_types(config_path='document_types.json'):
    """Load document types configuration from JSON file"""
    with open(config_path, 'r') as f:
        return json.load(f)

def get_document_type_config(doc_type_name, config_path='document_types.json'):
    """Get configuration for a specific document type"""
    config = load_document_types(config_path)
    if doc_type_name not in config['document_types']:
        available = ', '.join(config['document_types'].keys())
        raise ValueError(f"Document type '{doc_type_name}' not found. Available types: {available}")
    return config['document_types'][doc_type_name]

def list_document_types(config_path='document_types.json'):
    """List all available document types"""
    config = load_document_types(config_path)
    return list(config['document_types'].keys())

# ================= DATA GENERATORS =================

class DataGenerator:
    """Handles generation of synthetic data for different field types with variations"""

    def __init__(self, doc_type_name=None):
        self.fake = Faker('en_NG')
        self.context = {}
        self.doc_type_name = doc_type_name

    def generate(self, field_name, field_config):
        """Generate data based on field generator type"""
        generator_type = field_config.get('generator', 'static')

        if generator_type == 'static':
            return field_config.get('value', '')

        method_name = f"generate_{generator_type}"
        if hasattr(self, method_name):
            return getattr(self, method_name)(field_config)
        else:
            raise ValueError(f"Unknown generator type: {generator_type}")

    def generate_license_number(self, config):
        """Generate a random license number with format variations"""
        if self.doc_type_name == 'voters_card':
            # Multiple format variations for voters card VIN
            formats = [
                # Standard format
                lambda: f"{''.join(random.choices(string.ascii_uppercase + string.digits, k=4))} {random.randint(1000, 9999)} {random.randint(1, 9999):04d} {random.randint(1000, 9999)} {random.randint(100, 999)}",
                # Compact (no spaces)
                lambda: f"{''.join(random.choices(string.ascii_uppercase + string.digits, k=4))}{random.randint(1000, 9999)}{random.randint(1, 9999):04d}{random.randint(1000, 9999)}{random.randint(100, 999)}",
                # Partial spaces
                lambda: f"{''.join(random.choices(string.ascii_uppercase + string.digits, k=4))}{random.randint(1000, 9999)} {random.randint(1, 9999):04d} {random.randint(1000, 9999)}{random.randint(100, 999)}",
            ]
            return random.choice(formats)()
        else:
            # Driver's license format variations
            prefix_len = random.choice([2, 3, 4])  # Vary prefix length
            prefix = ''.join(random.choices(string.ascii_uppercase, k=prefix_len))
            middle_len = random.choice([1, 2, 3])
            middle = ''.join(random.choices(string.ascii_uppercase, k=middle_len))
            num_digits = random.randint(4, 6)
            suffix_digits = random.randint(1, 3)
            return f"{prefix}{random.randint(10**(num_digits-1), 10**num_digits-1)}{middle}{random.randint(10**(suffix_digits-1), 10**suffix_digits-1)}"

    def generate_date_of_birth(self, config):
        """Generate a random date of birth with format variations"""
        dob = self.fake.date_of_birth(minimum_age=18, maximum_age=65)
        self.context['dob'] = dob

        # Date format variations
        formats = [
            "%d-%m-%Y",      # 01-12-1990
            "%d/%m/%Y",      # 01/12/1990
            "%d.%m.%Y",      # 01.12.1990
            "%d %m %Y",      # 01 12 1990
            "%d-%m-%y",      # 01-12-90
        ]
        return dob.strftime(random.choice(formats))

    def generate_issue_date(self, config):
        """Generate issue date with format variations"""
        iss_date = self.fake.date_between(start_date='-4y', end_date='today')
        self.context['issue_date'] = iss_date

        formats = ["%d-%m-%Y", "%d/%m/%Y", "%d.%m.%Y", "%d-%m-%y"]
        return iss_date.strftime(random.choice(formats))

    def generate_expiry_date(self, config):
        """Generate expiry date with format variations"""
        if 'issue_date' not in self.context:
            iss_date = self.fake.date_between(start_date='-4y', end_date='today')
            self.context['issue_date'] = iss_date

        iss_date = self.context['issue_date']
        # Vary validity period (3-10 years)
        validity_years = random.choice([3, 4, 5, 5, 5, 6, 7, 10])
        try:
            exp_date = iss_date.replace(year=iss_date.year + validity_years)
        except ValueError:
            exp_date = iss_date.replace(year=iss_date.year + validity_years, day=28)

        formats = ["%d-%m-%Y", "%d/%m/%Y", "%d.%m.%Y", "%d-%m-%y"]
        return exp_date.strftime(random.choice(formats))

    def generate_full_name(self, config):
        """Generate a full name with many variations in format and length"""
        first = self.fake.first_name().upper()
        last = self.fake.last_name().upper()

        # Vary middle name presence and format
        mid_choice = random.random()
        if mid_choice < 0.25:
            # No middle name
            mid = ""
        elif mid_choice < 0.45:
            # Middle initial only
            mid = f"{self.fake.first_name()[0].upper()}."
        elif mid_choice < 0.65:
            # Middle initial with spaces
            mid = f" {self.fake.first_name()[0].upper()} "
        else:
            # Full middle name
            mid = self.fake.first_name().upper()

        # Suffix variations
        suffix = ""
        if random.random() < 0.12:
            suffixes = ["JR", "JR.", "(JR)", "SR", "SR.", "(SR)", "II", "III", "IV", "(II)", "(III)"]
            suffix = " " + random.choice(suffixes)

        # Name order and separator variations
        name_formats = [
            f"{last} , {first} {mid}{suffix}".strip(),          # LAST , FIRST MID
            f"{last}, {first} {mid}{suffix}".strip(),           # LAST, FIRST MID
            f"{last} {first} {mid}{suffix}".strip(),            # LAST FIRST MID (no comma)
            f"{first} {mid} {last}{suffix}".strip(),            # FIRST MID LAST
            f"{first} {last}{suffix}".strip() if not mid else f"{first} {mid} {last}{suffix}".strip(),
        ]

        full_name = random.choice(name_formats)
        # Clean up extra spaces
        full_name = ' '.join(full_name.split())
        self.context['name'] = full_name
        return full_name

    def generate_address_line1(self, config):
        """Generate first line of address with occasional human name streets"""
        nigerian_names = [
            "GODSTIME", "GODS TIME", "BLESSING", "CHUKWUEMEKA", "OLUWASEUN", "ADAEZE",
            "CHIDINMA", "EMEKA", "NGOZI", "OBINNA", "CHIOMA", "IKENNA",
            "UCHENNA", "NNAMDI", "OLUMIDE", "FOLAKE", "KAYODE", "FUNKE",
            "ADEBAYO", "YETUNDE", "TUNDE", "BISI", "SEGUN", "FEMI",
            "AKINWALE", "CHINEDU", "IFEOMA", "CHIAMAKA", "OKONKWO",
            "AZUBUIKE", "NKECHI", "EBUBE", "KELECHI", "ONYEKA", "EKPENA",
            "OBIORA", "CHIDI", "AMAKA", "UCHE", "KACHI", "SOMTO"
        ]
        location_types = ["ESTATE", "CLOSE", "STREET", "AVENUE", "CRESCENT", "LANE", "DRIVE", "ROAD"]

        if random.random() < 0.5:
            name = random.choice(nigerian_names)
            loc_type = random.choice(location_types)
            house_num = random.randint(1, 150)

            formats = [
                f"{house_num} {name} {loc_type}",
                f"NO {house_num} {name} {loc_type}",
                f"NO. {house_num} {name} {loc_type}",
                f"{house_num}, {name} {loc_type}",
                f"BLK {random.randint(1,20)} {name} {loc_type}",
                f"FLAT {random.randint(1,50)}, {name} {loc_type}",
                f"{name} {loc_type}",
                f"{name} {loc_type}",
                f"{name} {loc_type}",
            ]
            addr1 = random.choice(formats).upper()[:30]
        else:
            full_addr = self.fake.address().upper().split('\n')
            addr1 = full_addr[0][:30]
            self.context['full_addr'] = full_addr

        self.context['addr1'] = addr1
        return addr1

    def generate_address_line2(self, config):
        """Generate second line of address with occasional human name areas"""
        nigerian_names = [
            "GODSTIME", "GODS TIME", "BLESSING", "CHUKWUEMEKA", "OLUWASEUN", "ADAEZE",
            "CHIDINMA", "EMEKA", "NGOZI", "OBINNA", "CHIOMA", "IKENNA",
            "UCHENNA", "NNAMDI", "OLUMIDE", "FOLAKE", "KAYODE", "FUNKE",
            "ADEBAYO", "YETUNDE", "TUNDE", "BISI", "SEGUN", "FEMI",
            "EKPENA", "OBIORA", "CHIDI", "AMAKA", "UCHE", "KACHI"
        ]
        location_types = ["ROAD", "STREET", "AVENUE", "WAY", "DRIVE"]
        area_types = ["LAYOUT", "EXTENSION", "PHASE", "QUARTERS", "VILLAGE", "TOWN", "AREA"]
        areas = [
            "IKEJA", "SURULERE", "YABA", "LEKKI", "AJAH", "FESTAC",
            "OSHODI", "ISOLO", "APAPA", "IKOYI", "VICTORIA ISLAND",
            "OGBA", "AGEGE", "OJOTA", "KETU", "OGUDU", "AHOADA",
            "GBAGADA", "MAGODO", "OJODU", "BERGER", "OMOLE",
            "WARRI", "ASABA", "BENIN", "CALABAR", "UYO", "ENUGU"
        ]

        if random.random() < 0.5:
            choice = random.random()
            if choice < 0.3:
                name = random.choice(nigerian_names)
                area_type = random.choice(area_types)
                addr2 = f"{name} {area_type}"
            elif choice < 0.6:
                name = random.choice(nigerian_names)
                loc_type = random.choice(location_types)
                addr2 = f"{name} {loc_type}"
            else:
                addr2 = random.choice(areas)

            return addr2.upper()[:30]

        if 'full_addr' not in self.context:
            full_addr = self.fake.address().upper().split('\n')
            self.context['full_addr'] = full_addr

        full_addr = self.context['full_addr']
        addr2 = full_addr[1][:30] if len(full_addr) > 1 else ""
        return addr2

    def generate_state_country(self, config):
        """Generate Nigerian LGA and State"""
        lga_state_mapping = {
            "ALIMOSHO": "LAGOS", "IKEJA": "LAGOS", "SURULERE": "LAGOS", "OSHODI-ISOLO": "LAGOS",
            "KOSOFE": "LAGOS", "MUSHIN": "LAGOS", "ETTI-OSA": "LAGOS", "IKORODU": "LAGOS",
            "KANO MUNICIPAL": "KANO", "FAGGE": "KANO", "DALA": "KANO", "GWALE": "KANO",
            "KADUNA NORTH": "KADUNA", "KADUNA SOUTH": "KADUNA", "ZARIA": "KADUNA", "IGABI": "KADUNA",
            "PORT HARCOURT": "RIVERS", "OBIO-AKPOR": "RIVERS", "ELEME": "RIVERS",
            "WARRI SOUTH": "DELTA", "SAPELE": "DELTA", "UVWIE": "DELTA", "OSHIMILI NORTH": "DELTA",
            "IBADAN NORTH": "OYO", "IBADAN SOUTH-WEST": "OYO", "OGBOMOSHO NORTH": "OYO",
            "ENUGU EAST": "ENUGU", "ENUGU NORTH": "ENUGU", "ENUGU SOUTH": "ENUGU",
            "ONITSHA NORTH": "ANAMBRA", "ONITSHA SOUTH": "ANAMBRA", "AWKA SOUTH": "ANAMBRA",
            "ABUJA MUNICIPAL": "FCT", "GWAGWALADA": "FCT", "BWARI": "FCT", "KUJE": "FCT",
            "ABA NORTH": "ABIA", "ABA SOUTH": "ABIA", "UMUAHIA NORTH": "ABIA",
            "CALABAR MUNICIPAL": "CROSS RIVER", "CALABAR SOUTH": "CROSS RIVER",
            "UYO": "AKWA IBOM", "IKOT EKPENE": "AKWA IBOM", "EKET": "AKWA IBOM",
            "OREDO": "EDO", "EGOR": "EDO", "IKPOBA-OKHA": "EDO",
            "AKURE SOUTH": "ONDO", "ONDO WEST": "ONDO", "OWO": "ONDO",
            "JOS NORTH": "PLATEAU", "JOS SOUTH": "PLATEAU", "BARKIN LADI": "PLATEAU",
            "MAIDUGURI": "BORNO", "JERE": "BORNO", "BAMA": "BORNO",
            "ILORIN SOUTH": "KWARA", "ILORIN WEST": "KWARA", "ILORIN EAST": "KWARA",
        }

        lga = random.choice(list(lga_state_mapping.keys()))
        state = lga_state_mapping[lga]
        return f"{lga} , {state}"

    def generate_sex(self, config):
        """Generate random sex based on document type"""
        if self.doc_type_name == 'voters_card':
            return random.choice(["MALE", "FEMALE"])
        else:
            return random.choice(["M", "F"])

    def generate_height(self, config):
        """Generate random height in meters"""
        height_cm = random.randint(150, 195)
        height_m = height_cm / 100.0
        return f"{height_m:.2f}M"

    def generate_blood_group(self, config):
        """Generate random blood group"""
        blood_groups = [
            "O +", "O +", "O +",
            "A +", "A +", "A +",
            "B +", "AB +", "O -", "A -", "B -", "AB -"
        ]
        return random.choice(blood_groups)

    def generate_facial_marks(self, config):
        """Generate facial marks indicator"""
        return random.choice(["N", "N", "N", "N", "N", "Y"])

    def generate_location(self, config):
        """Generate location information for voters card"""
        nigerian_states = [
            "ABIA", "ADAMAWA", "AKWA IBOM", "ANAMBRA", "BAUCHI", "BAYELSA",
            "BENUE", "BORNO", "CROSS RIVER", "DELTA", "EBONYI", "EDO",
            "EKITI", "ENUGU", "GOMBE", "IMO", "JIGAWA", "KADUNA",
            "KANO", "KATSINA", "KEBBI", "KOGI", "KWARA", "LAGOS",
            "NASARAWA", "NIGER", "OGUN", "ONDO", "OSUN", "OYO",
            "PLATEAU", "RIVERS", "SOKOTO", "TARABA", "YOBE", "ZAMFARA", "FCT"
        ]

        lgas = [
            "DUTSE", "ANIOCHA-SOUTH", "IKA SOUTH", "ETHIOPE EAST", "WARRI SOUTH",
            "OSHIMILI NORTH", "SAPELE", "UVWIE", "OKPE", "UDUOKOBONG",
            "IKOT EKPENE", "OBOT AKARA", "ABAK", "ESSIEN UDIM", "ITU",
            "KUJE", "ABAJI", "GWAGWALADA", "BWARI", "ABUJA MUNICIPAL",
            "ALIMOSHO", "IKEJA", "SURULERE", "OSHODI-ISOLO", "KOSOFE",
            "MUSHIN", "ETTI-OSA", "IKORODU", "BADAGRY", "EPE",
        ]

        villages = [
            "OGWASHI-UKU", "KASHI", "AGBOR", "OWERRI-NORTH",
            "ASABA", "WARRI-SOUTH", "SAPELE VILLAGE", "UYO",
            "CALABAR", "ENUGU-EAST", "NSUKKA", "ONITSHA VILLAGE",
            "ABA", "PORT HARCOURT-CITY", "YENAGOA",
            "BENIN CITY", "AUCHI-CENTRAL", "EKPOMA VILLAGE",
        ]

        if 'location_state' not in self.context:
            state = random.choice(nigerian_states)
            lga = random.choice(lgas)
            self.context['location_state'] = state
            self.context['location_lga'] = lga
            return f"{state} | {lga}"
        else:
            village = random.choice(villages)
            self.context['location_village'] = village
            return village

    # ================= EU GENERATORS =================

    def _eu_name_part(self, fake_eu):
        """Return a name, with 20% chance of a hyphenated double name."""
        def _clean(n):
            n = n.strip().upper()
            return n if len(n) > 1 else Faker('en_GB').first_name().upper()

        name = _clean(fake_eu.first_name())
        if random.random() < 0.20:
            name = name + '-' + _clean(fake_eu.first_name())
        return name

    def generate_eu_surname(self, config):
        locales = ['de_DE', 'pl_PL', 'es_ES', 'fi_FI', 'en_GB', 'fr_FR', 'it_IT', 'nl_NL']
        fake_eu = Faker(random.choice(locales))
        surname = self._eu_name_part(fake_eu)
        self.context['eu_surname'] = surname
        return surname

    def generate_eu_surname_line2(self, config):
        locales = ['es_ES', 'en_GB', 'fr_FR', 'it_IT']
        fake_eu = Faker(random.choice(locales))
        return self._eu_name_part(fake_eu)

    def generate_eu_given_names(self, config):
        locales = ['de_DE', 'pl_PL', 'es_ES', 'fi_FI', 'en_GB', 'fr_FR', 'it_IT', 'nl_NL']
        fake_eu = Faker(random.choice(locales))
        first = self._eu_name_part(fake_eu)
        if random.random() < 0.30:
            second = self._eu_name_part(fake_eu)
            name = f"{first} {second}"
        else:
            name = first
        if random.random() < 0.15:
            titles = ["PhDr.", "Mgr.", "Ing.", "JUDr.", "MUDr.", "RNDr.", "Bc.", "MBA", "PhD."]
            name = f"{name}, {random.choice(titles)}"
        return name

    def _eu_date_delim(self):
        """Return a consistent delimiter for the current document, chosen once."""
        if 'eu_date_delim' not in self.context:
            self.context['eu_date_delim'] = random.choice(['.', '-', '/'])
        return self.context['eu_date_delim']

    def _eu_date_year_fmt(self):
        """Return a consistent year format (%Y or %y) for the current document, chosen once."""
        if 'eu_date_year_fmt' not in self.context:
            self.context['eu_date_year_fmt'] = random.choices(['%Y', '%y'], weights=[80, 20])[0]
        return self.context['eu_date_year_fmt']

    def _fmt_eu_date(self, date):
        d = self._eu_date_delim()
        y = self._eu_date_year_fmt()
        return date.strftime(f"%d{d}%m{d}{y}")

    def generate_eu_date_of_birth(self, config):
        dob = self.fake.date_of_birth(minimum_age=18, maximum_age=70)
        self.context['eu_dob'] = dob
        return self._fmt_eu_date(dob)

    def generate_eu_issue_date(self, config):
        iss_date = self.fake.date_between(start_date='-9y', end_date='today')
        self.context['eu_issue_date'] = iss_date
        return self._fmt_eu_date(iss_date)

    def generate_eu_expiry_date(self, config):
        if 'eu_issue_date' not in self.context:
            iss_date = self.fake.date_between(start_date='-9y', end_date='today')
            self.context['eu_issue_date'] = iss_date
        iss_date = self.context['eu_issue_date']
        try:
            exp_date = iss_date.replace(year=iss_date.year + 10)
        except ValueError:
            exp_date = iss_date.replace(year=iss_date.year + 10, day=28)
        return self._fmt_eu_date(exp_date)

    def generate_eu_date_of_birth_esp(self, config):
        dob = self.fake.date_of_birth(minimum_age=18, maximum_age=70)
        self.context['eu_dob'] = dob
        return self._fmt_eu_date(dob)

    def generate_eu_issue_date_esp(self, config):
        iss_date = self.fake.date_between(start_date='-9y', end_date='today')
        self.context['eu_issue_date_esp'] = iss_date
        return self._fmt_eu_date(iss_date)

    def generate_eu_expiry_date_esp(self, config):
        if 'eu_issue_date_esp' not in self.context:
            iss_date = self.fake.date_between(start_date='-9y', end_date='today')
            self.context['eu_issue_date_esp'] = iss_date
        iss_date = self.context['eu_issue_date_esp']
        try:
            exp_date = iss_date.replace(year=iss_date.year + 10)
        except ValueError:
            exp_date = iss_date.replace(year=iss_date.year + 10, day=28)
        return self._fmt_eu_date(exp_date)

    def generate_eu_birth_place(self, config):
        eu_cities = [
            "WIEN", "GRAZ", "LINZ", "SALZBURG", "INNSBRUCK",
            "BERLIN", "HAMBURG", "MÜNCHEN", "KÖLN", "FRANKFURT", "STUTTGART", "DÜSSELDORF",
            "WARSAW", "KRAKÓW", "GDAŃSK", "WROCŁAW", "POZNAŃ", "ŁÓDŹ",
            "MADRID", "BARCELONA", "VALENCIA", "SEVILLA", "BILBAO", "ZARAGOZA",
            "HELSINKI", "TAMPERE", "TURKU", "OULU", "ESPOO",
            "PARIS", "LYON", "MARSEILLE", "TOULOUSE", "BORDEAUX", "NANTES",
            "ROME", "MILAN", "NAPLES", "TURIN", "FLORENCE", "BOLOGNA",
            "AMSTERDAM", "ROTTERDAM", "THE HAGUE", "UTRECHT", "EINDHOVEN",
            "BRUSSELS", "ANTWERP", "GHENT", "LIÈGE",
            "PRAGUE", "BRNO", "BRATISLAVA", "BUDAPEST", "BUCHAREST",
            "STOCKHOLM", "GOTHENBURG", "MALMÖ", "OSLO", "COPENHAGEN",
            "LISBON", "PORTO", "ATHENS", "THESSALONIKI", "SOFIA", "ZAGREB",
        ]
        return random.choice(eu_cities)

    def generate_eu_authority(self, config):
        if random.random() < 0.35:
            code_formats = [
                lambda: f"{random.randint(10,99)}-{random.randint(0,99):02d}",
                lambda: f"{random.choice(['AT','DE','PL','ES','FI','IT','NL','CZ','SK','RO'])}-{random.randint(1,99):02d}",
                lambda: f"{random.choice('ABCDEFGHKLMNOPRSTW')}-{random.randint(1,99):02d}",
                lambda: str(random.randint(10, 9999)).zfill(random.choice([2, 3, 4])),
            ]
            return random.choice(code_formats)()

        eu_authorities = [
            "MAGISTRAT WIEN", "BH GRAZ-UMGEBUNG", "MAGISTRAT GRAZ", "BH SALZBURG-UMGEBUNG",
            "BEZIRKSHAUPTMANNSCHAFT INNSBRUCK",
            "STRASSENVERKEHRSAMT BERLIN", "LANDRATSAMT MÜNCHEN", "STRASSENVERKEHRSAMT HAMBURG",
            "LANDRATSAMT STUTTGART", "KRAFTFAHRZEUGZULASSUNGSSTELLE KÖLN",
            "STRASSENVERKEHRSAMT FRANKFURT",
            "PREZYDENT MIASTA WARSZAWA", "STAROSTA KRAKOWSKI", "PREZYDENT MIASTA GDAŃSK",
            "STAROSTA POZNAŃSKI", "PREZYDENT MIASTA WROCŁAW", "STAROSTA ŁÓDŹ",
            "JEFATURA PROVINCIAL DE TRÁFICO MADRID", "JEFATURA DE TRÁFICO BARCELONA",
            "JEFATURA PROVINCIAL DE TRÁFICO SEVILLA", "JEFATURA DE TRÁFICO VALENCIA",
            "TRAFICOM HELSINKI", "TRAFICOM TAMPERE", "TRAFICOM TURKU", "TRAFICOM OULU",
            "PREFETTURA DI ROMA", "PREFETTURA DI MILANO", "MOTORIZZAZIONE CIVILE TORINO",
            "PRÉFECTURE DE PARIS", "PRÉFECTURE DU RHÔNE", "PRÉFECTURE DES BOUCHES-DU-RHÔNE",
            "GEMEENTE AMSTERDAM", "GEMEENTE ROTTERDAM", "STAD ANTWERPEN",
            "MAGISTRÁT MĚSTA PRAHY", "KRAJSKÝ ÚŘAD BRNO", "OBVODNÝ ÚRAD BRATISLAVA",
            "SERVICIUL PUBLIC COMUNITAR REGIM PERMISE BUCUREȘTI",
            "SERVICIUL PUBLIC CLUJ", "SERVICIUL PUBLIC TIMIȘOARA",
        ]
        return random.choice(eu_authorities)

    def generate_eu_admin_number(self, config):
        D = '0123456789'
        choice = random.random()
        if choice < 0.35:
            year = random.randint(50, 99)
            month = random.randint(1, 12)
            day = random.randint(1, 28)
            serial = random.randint(10000, 99999)
            check = random.randint(0, 9)
            if random.random() < 0.5:
                return f"{year:02d}{month:02d}{day:02d}{serial}{check}"
            else:
                return f"{year:02d}{month:02d}{day:02d}-{serial}{check}"
        elif choice < 0.55:
            year = random.randint(50, 99)
            month = random.randint(1, 12)
            day = random.randint(1, 28)
            suffix = random.randint(1000, 9999)
            return f"{year:02d}{month:02d}{day:02d}/{suffix}"
        elif choice < 0.70:
            return (f"{''.join(random.choices(D, k=3))}-"
                    f"{''.join(random.choices(D, k=2))}-"
                    f"{''.join(random.choices(D, k=4))}")
        elif choice < 0.82:
            return (f"{''.join(random.choices(D, k=3))} "
                    f"{''.join(random.choices(D, k=3))} "
                    f"{''.join(random.choices(D, k=3))}")
        else:
            letters = ''.join(random.choices('ABCDEFGHIJKLMNOPQRSTUVWXYZ', k=2))
            digits = ''.join(random.choices(D, k=9))
            return f"{letters}-{digits}"

    def generate_eu_license_number(self, config):
        L = string.ascii_uppercase
        D = string.digits

        def d(n): return ''.join(random.choices(D, k=n))
        def l(n): return ''.join(random.choices(L, k=n))

        formats = [
            lambda: l(2) + d(8),
            lambda: l(2) + ' ' + d(6) + ' ' + d(2),
            lambda: random.choice(L) + d(3) + l(2) + 'V' + d(2),
            lambda: random.choice(L) + ' ' + d(3) + ' ' + l(2) + random.choice(L) + ' ' + d(2),
            lambda: d(8),
            lambda: d(2) + ' ' + d(2) + ' ' + d(6) + ' ' + d(1),
            lambda: l(2) + d(6),
            lambda: l(2) + ' ' + d(2) + ' ' + d(4),
            lambda: d(2) + l(2) + d(5) + ' ' + d(2),
            lambda: d(2) + ' ' + l(2) + ' ' + d(6) + ' ' + d(1),
            lambda: l(2) + ' ' + d(6) + random.choice(L),
            lambda: d(10),
            lambda: d(12),
            lambda: d(6) + ' ' + l(2),
            lambda: d(5) + '-' + random.choice(L),
            lambda: d(6) + '-' + l(2),
            lambda: random.choice(L) + '-' + d(5),
            lambda: l(5) + d(6) + l(2) + d(1) + l(2) + d(2),
            lambda: l(6) + d(6) + l(2) + d(2),
            # OCR-split variants: dash and suffix land as separate tokens
            # (matches real OCR behaviour where spacing splits "00000007-G" → "00000007", "-", "G")
            # Only digit-starting splits are safe — letter-starting ones teach the model
            # that any N-letter word like "CON" can be B-LIC_NO, causing false positives.
            lambda: d(8) + ' - ' + random.choice(L),
            lambda: d(7) + ' - ' + random.choice(L),
            lambda: d(6) + ' - ' + random.choice(L),
            lambda: d(6) + ' - ' + l(2),
            lambda: d(2) + ' - ' + d(2) + ' - ' + d(4),
        ]
        return random.choice(formats)()

    def generate_eu_address_line1(self, config):
        eu_street_names = [
            "HAUPTSTRASSE", "BAHNHOFSTRASSE", "KIRCHGASSE", "MOZARTSTRASSE",
            "WIENER", "PRAGER", "WARSCHAUER", "BERLINER", "MÜNCHNER",
            "JANA PAWŁA", "MICKIEWICZA", "SŁOWACKIEGO", "KOŚCIUSZKI",
            "GRAN VÍA", "PASEO DE GRACIA", "CALLE MAYOR", "RAMBLA",
            "BOULEVARD HAUSSMANN", "RUE DE RIVOLI", "CHAMPS-ÉLYSÉES",
            "VIA VENETO", "CORSO VITTORIO", "PIAZZA NAVONA",
            "KALVERSTRAAT", "HERENGRACHT", "KEIZERSGRACHT",
            "ALEKSANDRA", "PUŁAWSKA", "MARSZAŁKOWSKA", "NOWY ŚWIAT",
        ]
        eu_postcodes_cities = [
            ("00-001", "WARSZAWA"), ("30-001", "KRAKÓW"), ("80-001", "GDAŃSK"),
            ("50-001", "WROCŁAW"), ("60-001", "POZNAŃ"), ("90-001", "ŁÓDŹ"),
            # Polish postal codes — digit-dash-digit pattern critical for ADDRESS training
            ("02-812", "KATOWICE"), ("40-001", "KATOWICE"), ("41-800", "ZABRZE"),
            ("44-100", "GLIWICE"), ("43-300", "BIELSKO-BIAŁA"), ("32-500", "CHRZANÓW"),
            ("15-001", "BIAŁYSTOK"), ("35-001", "RZESZÓW"), ("20-001", "LUBLIN"),
            ("10-001", "OLSZTYN"), ("25-001", "KIELCE"), ("45-001", "OPOLE"),
            ("65-001", "ZIELONA GÓRA"), ("70-001", "SZCZECIN"), ("87-100", "TORUŃ"),
            ("85-001", "BYDGOSZCZ"), ("26-600", "RADOM"), ("97-200", "TOMASZÓW MAZOWIECKI"),
            ("05-500", "PIASECZNO"), ("03-982", "WARSZAWA"), ("31-154", "KRAKÓW"),
            ("1010", "WIEN"), ("8010", "GRAZ"), ("4020", "LINZ"),
            ("10115", "BERLIN"), ("20095", "HAMBURG"), ("80331", "MÜNCHEN"),
            ("28001", "MADRID"), ("08001", "BARCELONA"), ("41001", "SEVILLA"),
            ("00100", "HELSINKI"), ("33100", "TAMPERE"), ("20100", "TURKU"),
            ("75001", "PARIS"), ("69001", "LYON"), ("13001", "MARSEILLE"),
            ("00100", "ROMA"), ("20121", "MILANO"), ("10121", "TORINO"),
            ("1011", "AMSTERDAM"), ("3011", "ROTTERDAM"), ("2500", "DEN HAAG"),
        ]
        layout = random.random()

        if layout < 0.25:
            # Postcode + city on line 1 (common on Polish/EU docs where city comes first)
            postcode, city = random.choice(eu_postcodes_cities)
            # 50%: two tokens ("02-812", "KATOWICE"); 50%: one token ("02-812 KATOWICE")
            sep = '\x1f' if random.random() < 0.5 else ' '
            line1 = f"{postcode}{sep}{city}"
            self.context['eu_addr_oneline'] = False
            self.context['eu_postcodes_cities'] = eu_postcodes_cities
            self.context['eu_addr_line1_is_postcode'] = True
        else:
            self.context['eu_addr_line1_is_postcode'] = False
            name = random.choice(eu_street_names)
            number = random.randint(1, 150)
            sep = '\x1f' if random.random() < 0.3 else ' '
            if random.random() < 0.5:
                apt = random.randint(1, 50)
                street = f"{name}{sep}{number}/{apt}"
            else:
                street = f"{name}{sep}{number}"

            if layout < 0.50:
                # Street + postcode city all on one line
                postcode, city = random.choice(eu_postcodes_cities)
                line1 = f"{street}, {postcode} {city}"
                self.context['eu_addr_oneline'] = True
            else:
                # Street only on line 1, postcode+city on line 2
                line1 = street
                self.context['eu_addr_oneline'] = False
                self.context['eu_postcodes_cities'] = eu_postcodes_cities

        self.context['eu_addr1'] = line1
        return line1

    def generate_eu_address_line2(self, config):
        if self.context.get('eu_addr_oneline'):
            return ""
        if self.context.get('eu_addr_line1_is_postcode'):
            # Line 1 was postcode+city, so line 2 should be the street
            eu_street_names = [
                "HAUPTSTRASSE", "BAHNHOFSTRASSE", "JANA PAWŁA", "MICKIEWICZA",
                "SŁOWACKIEGO", "KOŚCIUSZKI", "PUŁAWSKA", "MARSZAŁKOWSKA",
                "GRAN VÍA", "CALLE MAYOR", "VIA VENETO", "CORSO VITTORIO",
                "KALVERSTRAAT", "HERENGRACHT", "ALEKSANDRA", "NOWY ŚWIAT",
            ]
            name = random.choice(eu_street_names)
            number = random.randint(1, 150)
            if random.random() < 0.4:
                apt = random.randint(1, 50)
                return f"{name} {number}/{apt}"
            return f"{name} {number}"
        eu_postcodes_cities = self.context.get('eu_postcodes_cities', [
            ("00-001", "WARSZAWA"), ("30-001", "KRAKÓW"), ("80-001", "GDAŃSK"),
            ("50-001", "WROCŁAW"), ("60-001", "POZNAŃ"), ("90-001", "ŁÓDŹ"),
            # Polish postal codes — digit-dash-digit pattern critical for ADDRESS training
            ("02-812", "KATOWICE"), ("40-001", "KATOWICE"), ("41-800", "ZABRZE"),
            ("44-100", "GLIWICE"), ("43-300", "BIELSKO-BIAŁA"), ("32-500", "CHRZANÓW"),
            ("15-001", "BIAŁYSTOK"), ("35-001", "RZESZÓW"), ("20-001", "LUBLIN"),
            ("10-001", "OLSZTYN"), ("25-001", "KIELCE"), ("45-001", "OPOLE"),
            ("65-001", "ZIELONA GÓRA"), ("70-001", "SZCZECIN"), ("87-100", "TORUŃ"),
            ("85-001", "BYDGOSZCZ"), ("26-600", "RADOM"), ("97-200", "TOMASZÓW MAZOWIECKI"),
            ("05-500", "PIASECZNO"), ("03-982", "WARSZAWA"), ("31-154", "KRAKÓW"),
            ("1010", "WIEN"), ("8010", "GRAZ"), ("4020", "LINZ"),
            ("10115", "BERLIN"), ("20095", "HAMBURG"), ("80331", "MÜNCHEN"),
            ("28001", "MADRID"), ("08001", "BARCELONA"), ("41001", "SEVILLA"),
            ("00100", "HELSINKI"), ("33100", "TAMPERE"), ("20100", "TURKU"),
            ("75001", "PARIS"), ("69001", "LYON"), ("13001", "MARSEILLE"),
            ("00100", "ROMA"), ("20121", "MILANO"), ("10121", "TORINO"),
            ("1011", "AMSTERDAM"), ("3011", "ROTTERDAM"), ("2500", "DEN HAAG"),
        ])
        postcode, city = random.choice(eu_postcodes_cities)
        choice = random.random()
        if choice < 0.55:
            # postcode + city — 50%: two tokens, 50%: one token
            sep = '\x1f' if random.random() < 0.5 else ' '
            return f"{postcode}{sep}{city}"
        elif choice < 0.80:
            # city only — no postcode
            return city
        else:
            # district/neighbourhood only
            eu_districts = [
                "PRAGA-POŁUDNIE", "MOKOTÓW", "WOLA", "ŻOLIBORZ", "URSYNÓW",
                "KROWODRZA", "PODGÓRZE", "NOWA HUTA", "ŚRÓDMIEŚCIE",
                "MITTE", "PRENZLAUER BERG", "SCHÖNEBERG", "KREUZBERG", "FRIEDRICHSHAIN",
                "ALTSTADT", "SCHWABING", "MAXVORSTADT", "BOGENHAUSEN",
                "1. BEZIRK", "3. BEZIRK", "7. BEZIRK", "13. BEZIRK",
                "EIXAMPLE", "GRÀCIA", "SANTS", "SARRIÀ",
                "RETIRO", "SALAMANCA", "CARABANCHEL", "VALLECAS",
                "MONTPARNASSE", "MARAIS", "BASTILLE", "BELLEVILLE",
                "PRATI", "TRASTEVERE", "TESTACCIO", "PARIOLI",
                "CENTRUM", "OOST", "WEST", "NOORD", "ZUID",
            ]
            return random.choice(eu_districts)


# ================= BOUNDING BOX CALCULATOR =================

class BoundingBoxCalculator:
    """
    Calculates synthetic bounding boxes for text tokens with realistic variations.
    Works in pixel coordinates and normalizes to 0-1000 for LayoutLM output.
    """

    def __init__(self, template_width, template_height):
        """
        Initialize with actual template dimensions in pixels.
        template_width: actual width of template image in pixels
        template_height: actual height of template image in pixels
        """
        self.template_width = template_width
        self.template_height = template_height

        # Base character dimensions in pixels (typical for ID documents)
        # These will be varied per-document to simulate different fonts/scans
        self.base_char_width = 18   # ~18 pixels per character
        self.base_char_height = 35  # ~25 pixels height
        self._randomize_font_metrics()

    def _randomize_font_metrics(self):
        """Randomize font metrics to simulate different documents/fonts"""
        # Vary character width by ±15%
        width_variation = random.uniform(0.85, 1.15)
        self.char_width = self.base_char_width * width_variation

        # Vary character height by ±10%
        height_variation = random.uniform(0.90, 1.10)
        self.char_height = self.base_char_height * height_variation

        # Kerning variation (space between characters)
        self.kerning_factor = random.uniform(0.9, 1.1)

        # Baseline variation (vertical alignment noise)
        self.baseline_noise = random.uniform(-3, 3)

    def calculate_bbox(self, text, base_x, base_y, scale=1.0):
        """
        Calculate bounding box for a text token with realistic noise.
        Input: base_x, base_y in pixel coordinates from template config.
        Output: [x1, y1, x2, y2] normalized to 0-1000 for LayoutLM.
        """
        # Calculate text dimensions in pixels
        char_w = self.char_width * scale
        char_h = self.char_height * scale

        # Add per-token width variation (some chars are wider/narrower)
        width_noise = random.uniform(0.95, 1.05)
        text_width = len(text) * char_w * width_noise

        # Add slight height variation
        height_noise = random.uniform(0.97, 1.03)
        text_height = char_h * height_noise

        # Padding variation — simulates OCR boxes that are slightly loose or tight.
        # This is the realistic per-token variation; position jitter is handled at
        # the field level in process_text_field.
        pad_left = random.randint(0, 3)
        pad_right = random.randint(0, 5)
        pad_top = random.randint(0, 3)
        pad_bottom = random.randint(0, 3)

        # Calculate pixel coordinates
        # pos represents baseline (bottom of text), so shift box up by text height
        px1 = base_x - pad_left
        py1 = base_y - text_height + self.baseline_noise - pad_top
        px2 = base_x + text_width + pad_right
        py2 = base_y + self.baseline_noise + pad_bottom

        # Clamp to template bounds
        px1 = max(0, min(self.template_width, px1))
        py1 = max(0, min(self.template_height, py1))
        px2 = max(0, min(self.template_width, px2))
        py2 = max(0, min(self.template_height, py2))

        # Normalize to 0-1000 range for LayoutLM
        x1 = int(1000 * px1 / self.template_width)
        y1 = int(1000 * py1 / self.template_height)
        x2 = int(1000 * px2 / self.template_width)
        y2 = int(1000 * py2 / self.template_height)

        # Clamp normalized values
        x1 = max(0, min(1000, x1))
        y1 = max(0, min(1000, y1))
        x2 = max(0, min(1000, x2))
        y2 = max(0, min(1000, y2))

        # Enforce a minimum width so clamping near the template edge never
        # produces a degenerate box (e.g. when the cursor overruns template_width).
        min_w = max(2, int(1000 * len(text) * self.char_width * scale * 0.5 / self.template_width))
        x2 = max(x2, min(1000, x1 + min_w))

        return [x1, y1, x2, y2]

    def get_token_advance(self, text, scale=1.0):
        """Get horizontal advance in pixels after rendering a token"""
        char_w = self.char_width * scale
        # Variable space width (some fonts have tighter/looser spacing)
        space_width = char_w * random.uniform(0.8, 1.2)
        return len(text) * char_w * self.kerning_factor + space_width


# ================= ANNOTATION GENERATOR =================

def process_text_field(text, field_config, bbox_calc, ocr_simulator=None):
    """
    Process a text field and generate token annotations.
    Returns list of annotation dicts with token, bbox, and label.
    """
    annotations = []
    label = field_config['label']
    pos = field_config['pos']
    scale = field_config.get('scale', 1.0)

    # Apply random jitter to position (80% chance, ±4 pixels — matches generate_script.py)
    jitter_x = random.randint(-1, 1) if random.random() < 0.8 else 0
    jitter_y = random.randint(-1, 1) if random.random() < 0.8 else 0
    base_x = pos[0] + jitter_x
    base_y = pos[1] + jitter_y

    # Optionally apply OCR spacing errors to the whole text first
    if ocr_simulator and random.random() < 0.1:  # 10% chance
        text = ocr_simulator.add_space_errors(text)

    # Split on spaces only — \x1f is the no-split sentinel and must NOT be treated as a
    # word boundary (Python's str.split() considers \x1f whitespace, so we split explicitly).
    words = [w for w in text.split(' ') if w]
    current_x = base_x

    for i, word in enumerate(words):
        if not word.strip():
            continue

        # Stop emitting tokens once the cursor has overrun the template width —
        # a collapsed box at x=1000 is worse for training than a truncated value.
        if current_x >= bbox_calc.template_width:
            break

        # Apply OCR character errors
        word_processed = word
        if ocr_simulator:
            word_processed = ocr_simulator.simulate_errors(word)

        # Calculate bounding box for this token
        bbox = bbox_calc.calculate_bbox(word_processed, current_x, base_y, scale)

        # Determine BIO tag
        if label == 'O':
            final_label = 'O'
        else:
            if i == 0:
                final_label = f"B-{label}"
            else:
                final_label = f"I-{label}"

        # Replace special characters for cleaner tokenization.
        # \x1f is the no-split sentinel (unit separator): generators use it to keep
        # a multi-word value as one token (e.g. "02-812\x1fKATOWICE" → "02-812 KATOWICE").
        word_clean = word_processed.replace('\x1f', ' ').replace('–', '-').replace('—', '-')

        annotations.append({
            "token": word_clean,
            "bbox": bbox,
            "label": final_label
        })

        # Advance cursor to just past this token's actual right edge, plus an
        # inter-word space.  Deriving from bbox[2] guarantees the next token
        # never starts inside the current one regardless of width_noise / pad_right.
        space_px = bbox_calc.char_width * scale * random.uniform(0.4, 0.8)
        if random.random() < 0.05:          # occasional wide/narrow gap
            space_px *= random.uniform(0.5, 1.8)
        current_x = (bbox[2] / 1000.0) * bbox_calc.template_width + space_px

    return annotations


# Standard EU driver's licence field-number → KEY label mapping.
# These numbers are defined by EU Directive 2006/126/EC and are consistent
# across all member-state templates.
# 6., 7., 9. are structural separators (signature / vehicle categories) —
# they are NOT extractable fields, but must be explicitly labeled so the
# model doesn't overgeneralise the "N." pattern to mean "key".
_EU_FIELD_KEY_LABELS = {
    "1.":  "SURNAME_KEY",
    "2.":  "GIVEN_NAMES_KEY",
    "3.":  "DOB_KEY",
    "4a.": "ISS_DATE_KEY",
    "4b.": "EXP_DATE_KEY",
    "4c.": "AUTHORITY_KEY",
    "4d.": "ADMIN_NO_KEY",
    "5.":  "LIC_NO_KEY",
    "6.":  "FIELD_MARKER",
    "7.":  "FIELD_MARKER",
    "9.":  "FIELD_MARKER",
    "8.":  "ADDRESS_KEY",
}


def process_static_anchors(static_anchors, template_width, template_height):
    """Process static anchor text and generate annotations.
    Numbered EU field prefixes (1., 4a., etc.) are assigned their _KEY label
    so the model learns position-invariant field anchoring."""
    annotations = []

    for anchor in static_anchors:
        text = anchor['text']
        raw_box = anchor['bbox']

        # Unpack [x, y, w, h] format (pixel coordinates)
        x, y, width_px, height_px = raw_box

        # Apply jitter in pixels (80% chance, ±4 pixels — matches generate_script.py)
        if random.random() < 0.8:
            x += random.randint(-1, 1)
            y += random.randint(-1, 1)

        # Clamp to template bounds
        x = max(0, min(template_width, x))
        y = max(0, min(template_height, y))

        # Convert to [x1, y1, x2, y2] normalized to 0-1000
        norm_box = [
            int(1000 * x / template_width),
            int(1000 * y / template_height),
            int(1000 * (x + width_px) / template_width),
            int(1000 * (y + height_px) / template_height)
        ]
        norm_box = [max(0, min(1000, val)) for val in norm_box]

        label = _EU_FIELD_KEY_LABELS.get(text, 'O')
        ner_label = f"B-{label}" if label != 'O' else 'O'

        annotations.append({
            "token": text,
            "bbox": norm_box,
            "label": ner_label
        })

    return annotations


# ================= MAIN GENERATOR =================

def generate_synthetic_annotation(filename_prefix, template_config, output_dir, doc_type_name=None, silent=False, ocr_error_rate=0.03, debug=False, debug_output_dir=None):
    """Generate a synthetic annotation JSON for LayoutLMv1"""
    global current_annotations
    current_annotations = []

    # Get script directory for resolving relative paths
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # Get template path and load to get actual dimensions
    template_path = template_config.get('template_path', None)
    template_width = 2300  # Default fallback dimensions
    template_height = 1400

    if template_path:
        full_template_path = template_path
        if not os.path.exists(full_template_path):
            full_template_path = os.path.join(script_dir, template_path)

        if os.path.exists(full_template_path):
            if DEBUG_AVAILABLE:
                img = cv2.imread(full_template_path)
                if img is not None:
                    template_height, template_width = img.shape[:2]
            else:
                # Load dimensions without full debug stack (PIL only)
                try:
                    from PIL import Image as _PILImage
                    with _PILImage.open(full_template_path) as _img:
                        template_width, template_height = _img.size
                except Exception:
                    pass

    # Initialize generators with actual template dimensions
    data_gen = DataGenerator(doc_type_name=doc_type_name)
    bbox_calc = BoundingBoxCalculator(template_width, template_height)
    ocr_sim = OCRErrorSimulator(error_rate=ocr_error_rate) if ocr_error_rate > 0 else None

    # Process dynamic text fields
    field_mappings = template_config['field_mappings']
    addr_line2_used = False

    for field_name, field_config in field_mappings.items():
        # Generate data for this field
        generated_text = data_gen.generate(field_name, field_config)

        # Handle optional fields
        if field_config.get('optional', False):
            if field_name == 'txt_addr_line2':
                if random.choice([True, False]) and generated_text:
                    annotations = process_text_field(generated_text, field_config, bbox_calc, ocr_sim)
                    current_annotations.extend(annotations)
                    addr_line2_used = True
                continue

        # Handle state_country positioning
        if field_name == 'txt_state_country':
            if not addr_line2_used and 'txt_addr_line2' in field_mappings:
                alt_config = field_config.copy()
                alt_config['pos'] = field_mappings['txt_addr_line2']['pos']
                annotations = process_text_field(generated_text, alt_config, bbox_calc, ocr_sim)
            else:
                annotations = process_text_field(generated_text, field_config, bbox_calc, ocr_sim)
            current_annotations.extend(annotations)
            continue

        # Process normal fields
        annotations = process_text_field(generated_text, field_config, bbox_calc, ocr_sim)
        current_annotations.extend(annotations)

    # Process static anchors
    if 'static_anchors' in template_config:
        anchor_annotations = process_static_anchors(
            template_config['static_anchors'],
            template_width, template_height
        )
        current_annotations.extend(anchor_annotations)

    # Sort annotations by position (top to bottom, left to right)
    # Use y-binning to group tokens on approximately the same line
    def sort_key(annotation):
        y1 = annotation['bbox'][1]
        x1 = annotation['bbox'][0]
        # Bin y-coordinates into groups of ~50 units to handle:
        # - Position jitter (±5), bbox jitter (±3), baseline noise (±3), padding (0-3)
        # - Baseline offset correction which can shift text significantly (~25 pixels)
        # - Misalignment between static labels and dynamic field positions in templates
        # Bin size of 50 balances grouping same-line tokens while separating different lines
        # Note: Some edge cases may still occur when tokens straddle bin boundaries
        y_bin = y1 // 50
        return (y_bin, x1)

    current_annotations.sort(key=sort_key)

    # Overlap resolution: jitter can push adjacent fields / keys into each other.
    # For same-line tokens (same y-bin), clip the right edge of the earlier token
    # and the left edge of the later token to the midpoint of the overlap.
    # Iterate twice — a single pass can miss cascading overlaps.
    # for _ in range(2):
    #     for idx in range(1, len(current_annotations)):
    #         prev_box = current_annotations[idx - 1]['bbox']
    #         curr_box = current_annotations[idx]['bbox']
    #         # Same visual line only if y-extents actually intersect
    #         if prev_box[3] <= curr_box[1] or curr_box[3] <= prev_box[1]:
    #             continue                          # different lines
    #         if prev_box[2] <= curr_box[0]:
    #             continue                          # no x-overlap
    #         # Clip only the earlier token's right edge — never touch the later
    #         # token's left edge so it can't be collapsed by the resolver.
    #         current_annotations[idx - 1]['bbox'][2] = max(prev_box[0] + 1, curr_box[0] - 1)

    # BIO repair: multi-line fields emit a fresh B- at the start of each line.
    # After sorting, those line-boundary tokens sit immediately after an I- (or B-)
    # of the same field and must be converted to I-.
    _NO_MERGE_LABELS = {'FIELD_MARKER'}
    for idx in range(1, len(current_annotations)):
        curr = current_annotations[idx]['label']
        if not curr.startswith('B-'):
            continue
        field = curr[2:]
        if field in _NO_MERGE_LABELS:
            continue
        prev = current_annotations[idx - 1]['label']
        if prev in (f'B-{field}', f'I-{field}'):
            current_annotations[idx]['label'] = f'I-{field}'

    # Build output JSON in LayoutLMv1 format
    json_data = {
        "id": filename_prefix,
        "tokens": [item['token'] for item in current_annotations],
        "bboxes": [item['bbox'] for item in current_annotations],
        "ner_tags": [item['label'] for item in current_annotations]
    }

    # Save JSON
    os.makedirs(output_dir, exist_ok=True)
    json_filename = f"{filename_prefix}.json"
    with open(os.path.join(output_dir, json_filename), "w") as f:
        json.dump(json_data, f, indent=2)

    # Generate debug visualization if requested
    if debug:
        if not DEBUG_AVAILABLE:
            if not silent:
                print("Warning: Debug visualization requires PIL, cv2, numpy. Install with: pip install pillow opencv-python numpy")
        else:
            debug_dir = debug_output_dir or os.path.join(output_dir, 'debug')
            debug_image_path = os.path.join(debug_dir, f"{filename_prefix}_debug.png")
            # Use full_template_path which was resolved earlier
            draw_debug_image(current_annotations, full_template_path, debug_image_path, template_width, template_height, script_dir)
            if not silent:
                print(f"Generated debug image: {debug_image_path}")

    if not silent:
        print(f"Generated: {json_filename}")


def generate_single_worker(args):
    """Worker function for parallel generation"""
    filename_prefix, template_config, output_dir, doc_type_name, silent, ocr_error_rate, debug, debug_output_dir = args

    global current_annotations
    current_annotations = []

    try:
        generate_synthetic_annotation(
            filename_prefix,
            template_config,
            output_dir,
            doc_type_name=doc_type_name,
            silent=silent,
            ocr_error_rate=ocr_error_rate,
            debug=debug,
            debug_output_dir=debug_output_dir
        )
        return True
    except Exception as e:
        if not silent:
            print(f"Error generating {filename_prefix}: {e}")
        return False


def generate_dataset(doc_type_name, num_samples=100, output_dir='output_layoutlm', num_workers=None, ocr_error_rate=0.03, debug=False, config_path='document_types.json', template_counts=None):
    """Generate a dataset for LayoutLMv1 with variety options.

    template_counts: optional dict {template_id: count}. Matched templates use their
    explicit count; all other templates share num_samples evenly.
    """
    print(f"Loading configuration for document type: {doc_type_name}")

    doc_config = get_document_type_config(doc_type_name, config_path)

    print(f"Document Type: {doc_config['name']}")
    print(f"Number of templates: {len(doc_config['templates'])}")
    print(f"Generating {num_samples} samples (JSON only, no images)...")
    print(f"OCR error rate: {ocr_error_rate * 100:.1f}%")

    # Debug mode setup
    debug_output_dir = None
    if debug:
        if not DEBUG_AVAILABLE:
            print("Warning: Debug mode requires PIL, cv2, numpy. Install with: pip install pillow opencv-python numpy")
            print("Continuing without debug visualization...")
            debug = False
        else:
            debug_output_dir = os.path.join(output_dir, 'debug')
            os.makedirs(debug_output_dir, exist_ok=True)
            print(f"Debug mode enabled - visualizations will be saved to: {debug_output_dir}")
            # Create color legend
            create_summary_legend(output_dir)

    if num_workers is None:
        num_workers = max(1, cpu_count() - 1)
    print(f"Using {num_workers} parallel workers")

    os.makedirs(output_dir, exist_ok=True)

    templates = doc_config['templates']
    template_counts = template_counts or {}

    # Templates without an explicit count share num_samples evenly
    unspecified = [t for t in templates if t.get('template_id') not in template_counts]
    if unspecified:
        base = num_samples // len(unspecified)
        unspec_remainder = num_samples % len(unspecified)
    else:
        base = unspec_remainder = 0

    # Prepare tasks
    tasks = []
    sample_idx = 0
    unspecified_idx = 0
    for template_config in templates:
        tid = template_config.get('template_id')
        if tid in template_counts:
            template_samples = template_counts[tid]
        else:
            template_samples = base + (1 if unspecified_idx < unspec_remainder else 0)
            unspecified_idx += 1

        print(f"Queuing {template_samples} samples for template: {template_config['template_name']} ({tid})")

        for _ in range(template_samples):
            filename_prefix = f"{doc_type_name}_sample_{sample_idx:04d}"
            silent = num_workers > 1
            tasks.append((
                filename_prefix,
                template_config,
                output_dir,
                doc_type_name,
                silent,
                ocr_error_rate,
                debug,
                debug_output_dir
            ))
            sample_idx += 1

    # Generate in parallel
    print(f"\nGenerating {len(tasks)} annotations with variety (jitter, OCR errors, format variations)...")

    if num_workers > 1:
        with Pool(num_workers) as pool:
            if TQDM_AVAILABLE:
                results = list(tqdm(pool.imap(generate_single_worker, tasks), total=len(tasks), desc="Generating", unit="doc"))
            else:
                results = pool.map(generate_single_worker, tasks)

        success_count = sum(results)
        print(f"\nSuccessfully generated: {success_count}/{len(tasks)} samples")
    else:
        if TQDM_AVAILABLE:
            for task in tqdm(tasks, desc="Generating", unit="doc"):
                generate_single_worker(task)
        else:
            for task in tasks:
                generate_single_worker(task)

    print(f"\nDone! Generated {num_samples} annotation files")
    print(f"JSON files saved to: {output_dir}")
    if debug:
        print(f"Debug visualizations saved to: {debug_output_dir}")
        print(f"Color legend saved to: {os.path.join(debug_output_dir, 'legend.png')}")
    print(f"\nVariety features applied:")
    print(f"  - Coordinate jitter (±15px position, ±3px bbox)")
    print(f"  - Font metric variations (width, height, kerning)")
    print(f"  - OCR errors ({ocr_error_rate * 100:.1f}% rate)")
    print(f"  - Text format variations (dates, names, numbers)")


# ================= CLI INTERFACE =================

def main():
    parser = argparse.ArgumentParser(
        description='Generate synthetic LayoutLMv1 annotations (JSON only, no images)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  # Generate 1000 driver's license annotations
  python generate_layoutlm.py drivers_license --num-samples 1000

  # List all available document types
  python generate_layoutlm.py --list

  # Generate with custom output directory
  python generate_layoutlm.py drivers_license --num-samples 500 --output-dir my_dataset

  # Generate with parallel workers
  python generate_layoutlm.py voters_card --num-samples 5000 --workers 8

  # Generate with higher OCR error rate for robustness training
  python generate_layoutlm.py drivers_license --num-samples 1000 --ocr-errors 0.08

  # Generate clean data (no OCR errors)
  python generate_layoutlm.py drivers_license --num-samples 1000 --ocr-errors 0

  # Generate with debug visualization (bounding boxes on template)
  python generate_layoutlm.py drivers_license --num-samples 10 --debug

Variety Features:
  - Coordinate jitter: Random position variations in bounding boxes
  - OCR errors: Character confusions, typos, spacing errors
  - Format variations: Different date formats, name orders, number formats
  - Font metric variations: Character width, height, kerning differences
        '''
    )

    parser.add_argument(
        'doc_type',
        nargs='?',
        help='Document type to generate (e.g., drivers_license)'
    )

    parser.add_argument(
        '--list',
        action='store_true',
        help='List all available document types'
    )

    parser.add_argument(
        '--num-samples',
        type=int,
        default=100,
        help='Number of samples to generate (default: 100)'
    )

    parser.add_argument(
        '--output-dir',
        type=str,
        default='output_layoutlm',
        help='Output directory for generated files (default: output_layoutlm)'
    )

    parser.add_argument(
        '--config',
        type=str,
        default='document_types.json',
        help='Path to document types configuration file (default: document_types.json)'
    )

    parser.add_argument(
        '--workers',
        type=int,
        default=None,
        help='Number of parallel workers (default: CPU count - 1)'
    )

    parser.add_argument(
        '--ocr-errors',
        type=float,
        default=0.03,
        help='OCR error rate 0.0-1.0 (default: 0.03 = 3%%). Set to 0 for clean data.'
    )

    parser.add_argument(
        '--debug',
        action='store_true',
        help='Generate debug visualization images showing bounding boxes on template. Requires: pip install pillow opencv-python numpy'
    )

    parser.add_argument(
        '--template',
        action='append',
        dest='template_specs',
        metavar='ID:COUNT',
        help='Override sample count for a specific template (e.g. eu_drivers_license_pol:300). '
             'Can be repeated. Unspecified templates share --num-samples evenly. '
             'Use --list-templates to see available IDs.'
    )

    parser.add_argument(
        '--list-templates',
        action='store_true',
        help='List available template IDs for the specified document type, then exit'
    )

    args = parser.parse_args()

    if args.list:
        print("Available document types:")
        doc_types = list_document_types(args.config)
        for dt in doc_types:
            config = get_document_type_config(dt, args.config)
            print(f"  - {dt}: {config['name']} ({len(config['templates'])} template(s))")
        return

    if not args.doc_type:
        parser.error("doc_type is required (or use --list to see available types)")

    # --list-templates: print template IDs for the doc type and exit
    if args.list_templates:
        config = get_document_type_config(args.doc_type, args.config)
        print(f"Templates for '{args.doc_type}':")
        for t in config['templates']:
            print(f"  {t.get('template_id', '(no id)'):<40}  {t['template_name']}")
        return

    # Validate OCR error rate
    if not 0 <= args.ocr_errors <= 1:
        parser.error("--ocr-errors must be between 0.0 and 1.0")

    # Parse --template ID:COUNT specs
    template_counts = {}
    for spec in (args.template_specs or []):
        if ':' not in spec:
            parser.error(f"--template must be in ID:COUNT format, got '{spec}'")
        tid, _, raw_count = spec.rpartition(':')
        try:
            template_counts[tid.strip()] = int(raw_count)
        except ValueError:
            parser.error(f"--template count must be an integer, got '{spec}'")

    try:
        generate_dataset(
            args.doc_type,
            num_samples=args.num_samples,
            output_dir=args.output_dir,
            num_workers=args.workers,
            ocr_error_rate=args.ocr_errors,
            debug=args.debug,
            config_path=args.config,
            template_counts=template_counts or None,
        )
    except Exception as e:
        print(f"Error: {e}")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
