import string
import cv2
import numpy as np
import os
import random
import json
import argparse
from faker import Faker
from PIL import Image, ImageDraw, ImageFont
from multiprocessing import Pool, cpu_count
from functools import partial
try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False

fake = Faker()

# Global list to store annotations for the current image
current_annotations = []

GLOBAL_FONT_SCALE = 40.5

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
    """Handles generation of synthetic data for different field types"""

    def __init__(self, doc_type_name=None):
        self.fake = Faker('en_NG')
        self.context = {}  # Store generated data for cross-field dependencies
        self.doc_type_name = doc_type_name  # Store document type for context-aware generation

    def generate(self, field_name, field_config):
        """Generate data based on field generator type"""
        generator_type = field_config.get('generator', 'static')

        if generator_type == 'static':
            return field_config.get('value', '')

        # Nullable fields return a dash instead of a real value some % of the time
        if field_config.get('nullable', False):
            null_prob = field_config.get('null_probability', 0.2)
            if random.random() < null_prob:
                return '-'

        # Call the appropriate generator method
        method_name = f"generate_{generator_type}"
        if hasattr(self, method_name):
            return getattr(self, method_name)(field_config)
        else:
            raise ValueError(f"Unknown generator type: {generator_type}")

    def generate_license_number(self, config):
        """Generate a random license number based on document type"""
        if self.doc_type_name == 'voters_card':
            # Format: INC2 2000 0001 1779 635
            prefix = ''.join(random.choices(string.ascii_uppercase + string.digits, k=4))
            part1 = random.randint(1000, 9999)
            part2 = random.randint(1, 9999)
            part3 = random.randint(1000, 9999)
            part4 = random.randint(100, 999)
            return f"{prefix} {part1} {part2:04d} {part3} {part4}"
        else:
            # Default format for drivers_license: EKY12345AA67
            prefix = ''.join(random.choices(string.ascii_uppercase, k=3))
    
            # 2. Generate random 2-letter middle section (e.g., "XY", "BB")
            middle = ''.join(random.choices(string.ascii_uppercase, k=2))
            
            # 3. Combine with the random numbers
            return f"{prefix}{random.randint(10000,99999)}{middle}{random.randint(10,99)}"

    def generate_date_of_birth(self, config):
        """Generate a random date of birth"""
        dob = self.fake.date_of_birth(minimum_age=18, maximum_age=65)
        self.context['dob'] = dob
        return dob.strftime("%d-%m-%Y")

    def generate_issue_date(self, config):
        """Generate issue date (in the past)"""
        iss_date = self.fake.date_between(start_date='-4y', end_date='today')
        self.context['issue_date'] = iss_date
        return iss_date.strftime("%d-%m-%Y")

    def generate_expiry_date(self, config):
        """Generate expiry date based on issue date"""
        if 'issue_date' not in self.context:
            # Fallback if issue_date wasn't generated first
            iss_date = self.fake.date_between(start_date='-4y', end_date='today')
            self.context['issue_date'] = iss_date

        iss_date = self.context['issue_date']
        try:
            exp_date = iss_date.replace(year=iss_date.year + 5)
        except ValueError:
            # Handle leap year edge case (Feb 29)
            exp_date = iss_date.replace(year=iss_date.year + 5, day=28)

        return exp_date.strftime("%d-%m-%Y")

    def generate_full_name(self, config):
        """Generate a full name with optional middle initial and suffix"""
        first = self.fake.first_name().upper()
        mid = self.fake.first_name().upper()
        last = self.fake.last_name().upper()

        # 30% chance to use middle initial instead of full middle name
        if random.random() < 0.30:
            mid = f".{mid[0]}."

        # 15% chance to add a suffix
        suffix = ""
        if random.random() < 0.15:
            suffixes = ["(JR)", "(SR)", "(II)", "(III)", "(IV)"]
            suffix = " " + random.choice(suffixes)

        full_name = f"{last} , {first} {mid}{suffix}"
        self.context['name'] = full_name
        return full_name

    def generate_address_line1(self, config):
        """Generate first line of address with occasional human name streets"""
        # Nigerian first names commonly used in street/estate names
        nigerian_names = [
            "GODSTIME", "GODS TIME", "BLESSING", "CHUKWUEMEKA", "OLUWASEUN", "ADAEZE",
            "CHIDINMA", "EMEKA", "NGOZI", "OBINNA", "CHIOMA", "IKENNA",
            "UCHENNA", "NNAMDI", "OLUMIDE", "FOLAKE", "KAYODE", "FUNKE",
            "ADEBAYO", "YETUNDE", "TUNDE", "BISI", "SEGUN", "FEMI",
            "AKINWALE", "CHINEDU", "IFEOMA", "CHIAMAKA", "OKONKWO",
            "AZUBUIKE", "NKECHI", "EBUBE", "KELECHI", "ONYEKA", "EKPENA",
            "OBIORA", "CHIDI", "AMAKA", "UCHE", "KACHI", "SOMTO"
        ]
        # Location types
        location_types = ["ESTATE", "CLOSE", "STREET", "AVENUE", "CRESCENT", "LANE", "DRIVE", "ROAD"]

        # 50% chance to use Nigerian-style address with human names
        if random.random() < 0.5:
            name = random.choice(nigerian_names)
            loc_type = random.choice(location_types)
            house_num = random.randint(1, 150)

            # Various formats - including plain name + location (no numbers/punctuation)
            formats = [
                # With numbers
                f"{house_num} {name} {loc_type}",
                f"NO {house_num} {name} {loc_type}",
                f"NO. {house_num} {name} {loc_type}",
                f"{house_num}, {name} {loc_type}",
                f"BLK {random.randint(1,20)} {name} {loc_type}",
                f"FLAT {random.randint(1,50)}, {name} {loc_type}",
                # Plain - no numbers or punctuation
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
        # Nigerian names for areas/neighborhoods
        nigerian_names = [
            "GODSTIME", "GODS TIME", "BLESSING", "CHUKWUEMEKA", "OLUWASEUN", "ADAEZE",
            "CHIDINMA", "EMEKA", "NGOZI", "OBINNA", "CHIOMA", "IKENNA",
            "UCHENNA", "NNAMDI", "OLUMIDE", "FOLAKE", "KAYODE", "FUNKE",
            "ADEBAYO", "YETUNDE", "TUNDE", "BISI", "SEGUN", "FEMI",
            "EKPENA", "OBIORA", "CHIDI", "AMAKA", "UCHE", "KACHI"
        ]
        # Location types for line 2
        location_types = ["ROAD", "STREET", "AVENUE", "WAY", "DRIVE"]
        # Area types
        area_types = ["LAYOUT", "EXTENSION", "PHASE", "QUARTERS", "VILLAGE", "TOWN", "AREA"]
        # Common Nigerian areas/towns
        areas = [
            "IKEJA", "SURULERE", "YABA", "LEKKI", "AJAH", "FESTAC",
            "OSHODI", "ISOLO", "APAPA", "IKOYI", "VICTORIA ISLAND",
            "OGBA", "AGEGE", "OJOTA", "KETU", "OGUDU", "AHOADA",
            "GBAGADA", "MAGODO", "OJODU", "BERGER", "OMOLE",
            "WARRI", "ASABA", "BENIN", "CALABAR", "UYO", "ENUGU"
        ]

        # 50% chance to use Nigerian-style address continuation
        if random.random() < 0.5:
            choice = random.random()
            if choice < 0.3:
                # Human name + area type (e.g., "BLESSING LAYOUT")
                name = random.choice(nigerian_names)
                area_type = random.choice(area_types)
                addr2 = f"{name} {area_type}"
            elif choice < 0.6:
                # Human name + road type (e.g., "EKPENA ROAD")
                name = random.choice(nigerian_names)
                loc_type = random.choice(location_types)
                addr2 = f"{name} {loc_type}"
            else:
                # Regular area name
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
        # LGA and State mapping
        lga_state_mapping = {
            # Lagos State
            "ALIMOSHO": "LAGOS", "IKEJA": "LAGOS", "SURULERE": "LAGOS", "OSHODI-ISOLO": "LAGOS",
            "KOSOFE": "LAGOS", "MUSHIN": "LAGOS", "ETTI-OSA": "LAGOS", "IKORODU": "LAGOS",
            # Kano State
            "KANO MUNICIPAL": "KANO", "FAGGE": "KANO", "DALA": "KANO", "GWALE": "KANO",
            # Kaduna State
            "KADUNA NORTH": "KADUNA", "KADUNA SOUTH": "KADUNA", "ZARIA": "KADUNA", "IGABI": "KADUNA",
            # Rivers State
            "PORT HARCOURT": "RIVERS", "OBIO-AKPOR": "RIVERS", "ELEME": "RIVERS",
            # Delta State
            "WARRI SOUTH": "DELTA", "SAPELE": "DELTA", "UVWIE": "DELTA", "OSHIMILI NORTH": "DELTA",
            # Oyo State
            "IBADAN NORTH": "OYO", "IBADAN SOUTH-WEST": "OYO", "OGBOMOSHO NORTH": "OYO",
            # Enugu State
            "ENUGU EAST": "ENUGU", "ENUGU NORTH": "ENUGU", "ENUGU SOUTH": "ENUGU",
            # Anambra State
            "ONITSHA NORTH": "ANAMBRA", "ONITSHA SOUTH": "ANAMBRA", "AWKA SOUTH": "ANAMBRA",
            # FCT
            "ABUJA MUNICIPAL": "FCT", "GWAGWALADA": "FCT", "BWARI": "FCT", "KUJE": "FCT",
            # Abia State
            "ABA NORTH": "ABIA", "ABA SOUTH": "ABIA", "UMUAHIA NORTH": "ABIA",
            # Cross River State
            "CALABAR MUNICIPAL": "CROSS RIVER", "CALABAR SOUTH": "CROSS RIVER",
            # Akwa Ibom State
            "UYO": "AKWA IBOM", "IKOT EKPENE": "AKWA IBOM", "EKET": "AKWA IBOM",
            # Edo State
            "OREDO": "EDO", "EGOR": "EDO", "IKPOBA-OKHA": "EDO",
            # Ondo State
            "AKURE SOUTH": "ONDO", "ONDO WEST": "ONDO", "OWO": "ONDO",
            # Plateau State
            "JOS NORTH": "PLATEAU", "JOS SOUTH": "PLATEAU", "BARKIN LADI": "PLATEAU",
            # Borno State
            "MAIDUGURI": "BORNO", "JERE": "BORNO", "BAMA": "BORNO",
            # Kwara State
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
        """Generate random height in meters (e.g., 1.70M)"""
        # Realistic height range for adults: 1.50m to 1.95m
        height_cm = random.randint(150, 195)
        height_m = height_cm / 100.0
        return f"{height_m:.2f}M"

    def generate_blood_group(self, config):
        """Generate random blood group"""
        # Common blood groups with realistic distribution
        blood_groups = [
            "O +",   # Most common (~37%)
            "O +",
            "O +",
            "A +",   # Second most common (~36%)
            "A +",
            "A +",
            "B +",   # Third most common (~8%)
            "AB +",  # Fourth most common (~4%)
            "O -",   # Fifth most common (~7%)
            "A -",   # Sixth most common (~6%)
            "B -",   # (~2%)
            "AB -"   # Rarest (~1%)
        ]
        return random.choice(blood_groups)

    def generate_facial_marks(self, config):
        """Generate facial marks indicator (Y or N)"""
        # Most people don't have distinguishing facial marks
        # ~15% have facial marks
        return random.choice(["N", "N", "N", "N", "N", "Y"])

    def generate_location(self, config):
        """Generate location information for voters card"""
        # 36 States of Nigeria
        nigerian_states = [
            "ABIA", "ADAMAWA", "AKWA IBOM", "ANAMBRA", "BAUCHI", "BAYELSA",
            "BENUE", "BORNO", "CROSS RIVER", "DELTA", "EBONYI", "EDO",
            "EKITI", "ENUGU", "GOMBE", "IMO", "JIGAWA", "KADUNA",
            "KANO", "KATSINA", "KEBBI", "KOGI", "KWARA", "LAGOS",
            "NASARAWA", "NIGER", "OGUN", "ONDO", "OSUN", "OYO",
            "PLATEAU", "RIVERS", "SOKOTO", "TARABA", "YOBE", "ZAMFARA", "FCT"
        ]

        # Sample Local Government Areas (LGAs)
        lgas = [
            "DUTSE", "ANIOCHA-SOUTH", "IKA SOUTH", "ETHIOPE EAST", "WARRI SOUTH",
            "OSHIMILI NORTH", "SAPELE", "UVWIE", "OKPE", "UDUOKOBONG",
            "IKOT EKPENE", "OBOT AKARA", "ABAK", "ESSIEN UDIM", "ITU",
            "KUJE", "ABAJI", "GWAGWALADA", "BWARI", "ABUJA MUNICIPAL",
            "ALIMOSHO", "IKEJA", "SURULERE", "OSHODI-ISOLO", "KOSOFE",
            "MUSHIN", "ETTI-OSA", "IKORODU", "BADAGRY", "EPE",
            "NSUKKA", "ENUGU EAST", "ENUGU NORTH", "ENUGU SOUTH", "UDI",
            "KADUNA NORTH", "KADUNA SOUTH", "ZARIA", "IGABI", "SABON GARI",
            "KANO MUNICIPAL", "FAGGE", "DALA", "GWALE", "TARAUNI",
            "NASSARAWA", "KUMBOTSO", "UNGOGO", "DAWAKIN TOFA", "GWARZO"
        ]

        # Sample Villages (mix with and without "VILLAGE", some with centered separator)
        # Using en-dash (–) instead of hyphen (-) for better vertical centering
        villages = [
            "OGWASHI – UKU", "KASHI", "AGBOR", "OWERRI – NORTH",
            "ASABA", "WARRI – SOUTH", "SAPELE VILLAGE", "UYO",
            "CALABAR", "ENUGU – EAST", "NSUKKA", "ONITSHA VILLAGE",
            "ABA", "PORT HARCOURT – CITY", "YENAGOA",
            "BENIN CITY", "AUCHI – CENTRAL", "EKPOMA VILLAGE",
            "AKURE", "ONDO – WEST", "ILESHA", "OSO VILLAGE",
            "IBADAN – NORTH", "OGBOMOSHO", "OYO", "ISEYIN VILLAGE",
            "ILORIN – SOUTH", "OFFA", "JEBBA – EAST", "LAFIAGI",
            "LOKOJA", "OKENE – CENTRAL", "IDAH VILLAGE", "KABBA",
            "MINNA – SOUTH", "BIDA", "SULEJA VILLAGE", "KONTAGORA",
            "JOS – NORTH", "BUKURU", "PANKSHIN VILLAGE", "SHENDAM",
            "KANO CITY", "KURA – EAST", "BEBEJI", "GAYA VILLAGE",
            "ZARIA CITY", "KAFANCHAN – SOUTH", "KADUNA CITY VILLAGE",
            "BIRNIN KEBBI", "ARGUNGU – WEST", "YAURI",
            "SOKOTO CITY", "BODINGA VILLAGE", "GWADABAWA – NORTH",
            "GUSAU", "ANKA VILLAGE", "KAURA NAMODA",
            "DAMATURU – CENTRAL", "POTISKUM", "GASHUA VILLAGE",
            "MAIDUGURI", "BAMA – SOUTH", "BIU", "DIKWA VILLAGE",
            "BAUCHI CITY", "AZARE – NORTH", "MISAU",
            "GOMBE CITY VILLAGE", "KUMO", "DEBA – EAST",
            "JALINGO", "WUKARI VILLAGE", "BALI – CENTRAL",
            "YOLA", "MUBI – NORTH", "NUMAN VILLAGE", "JIMETA"
        ]

        # Determine if this is line1 or line2 based on whether state has been stored
        if 'location_state' not in self.context:
            # Generate Line 1: STATE | LGA (with extra spacing around pipe)
            state = random.choice(nigerian_states)
            lga = random.choice(lgas)
            self.context['location_state'] = state
            self.context['location_lga'] = lga
            return f"{state}  |  {lga}"  # Double spaces around pipe for more spacing
        else:
            # Generate Line 2: Village
            village = random.choice(villages)
            self.context['location_village'] = village
            return village

    # ================= EU GENERATORS =================

    def _eu_name_part(self, fake_eu):
        """Return a name, with 20% chance of a hyphenated double name."""
        name = fake_eu.first_name().upper()
        if random.random() < 0.20:
            name = name + '-' + fake_eu.first_name().upper()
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
        # 30% chance to include a second given name
        if random.random() < 0.30:
            second = self._eu_name_part(fake_eu)
            name = f"{first} {second}"
        else:
            name = first
        # 15% chance to append an academic/honorific title after a comma (Czech/Slovak style)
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
        """Return a consistent year format (%Y or %y) for the current document, chosen once.
        Strongly prefer 4-digit years (80%) to keep ISS_DATE/EXP_DATE visually distinct."""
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
        """Generate a European city name as birth place (uppercase)"""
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
        """Generate an EU driving licence issuing authority.
        Real licenses use either short district codes (33-00, A-08) or office names."""
        # 35% chance of short numeric/alpha-numeric district code (e.g. Czech, Slovak, Romanian)
        if random.random() < 0.35:
            code_formats = [
                # Czech/Slovak district codes: NN-NN
                lambda: f"{random.randint(10,99)}-{random.randint(0,99):02d}",
                # Country prefix + code: AT-08, DE-12, PL-05
                lambda: f"{random.choice(['AT','DE','PL','ES','FI','IT','NL','CZ','SK','RO'])}-{random.randint(1,99):02d}",
                # Single letter + digits: A-10, B-04
                lambda: f"{random.choice('ABCDEFGHKLMNOPRSTW')}-{random.randint(1,99):02d}",
                # Pure 2-4 digit code: 08, 012, 3301
                lambda: str(random.randint(10, 9999)).zfill(random.choice([2, 3, 4])),
            ]
            return random.choice(code_formats)()

        eu_authorities = [
            # Austria
            "MAGISTRAT WIEN", "BH GRAZ-UMGEBUNG", "MAGISTRAT GRAZ", "BH SALZBURG-UMGEBUNG",
            "BEZIRKSHAUPTMANNSCHAFT INNSBRUCK",
            # Germany
            "STRASSENVERKEHRSAMT BERLIN", "LANDRATSAMT MÜNCHEN", "STRASSENVERKEHRSAMT HAMBURG",
            "LANDRATSAMT STUTTGART", "KRAFTFAHRZEUGZULASSUNGSSTELLE KÖLN",
            "STRASSENVERKEHRSAMT FRANKFURT",
            # Poland
            "PREZYDENT MIASTA WARSZAWA", "STAROSTA KRAKOWSKI", "PREZYDENT MIASTA GDAŃSK",
            "STAROSTA POZNAŃSKI", "PREZYDENT MIASTA WROCŁAW", "STAROSTA ŁÓDŹ",
            # Spain
            "JEFATURA PROVINCIAL DE TRÁFICO MADRID", "JEFATURA DE TRÁFICO BARCELONA",
            "JEFATURA PROVINCIAL DE TRÁFICO SEVILLA", "JEFATURA DE TRÁFICO VALENCIA",
            # Finland
            "TRAFICOM HELSINKI", "TRAFICOM TAMPERE", "TRAFICOM TURKU", "TRAFICOM OULU",
            # Italy
            "PREFETTURA DI ROMA", "PREFETTURA DI MILANO", "MOTORIZZAZIONE CIVILE TORINO",
            # France
            "PRÉFECTURE DE PARIS", "PRÉFECTURE DU RHÔNE", "PRÉFECTURE DES BOUCHES-DU-RHÔNE",
            # Netherlands / Belgium
            "GEMEENTE AMSTERDAM", "GEMEENTE ROTTERDAM", "STAD ANTWERPEN",
            # Czech / Slovak
            "MAGISTRÁT MĚSTA PRAHY", "KRAJSKÝ ÚŘAD BRNO", "OBVODNÝ ÚRAD BRATISLAVA",
            # Romania
            "SERVICIUL PUBLIC COMUNITAR REGIM PERMISE BUCUREȘTI",
            "SERVICIUL PUBLIC CLUJ", "SERVICIUL PUBLIC TIMIȘOARA",
        ]
        return random.choice(eu_authorities)

    def generate_eu_admin_number(self, config):
        """Generate an EU administrative number.
        Uses formats with clear internal structure (dashes/spaces at fixed positions)
        to help the model learn they differ from LIC_NO despite surface similarity."""
        D = '0123456789'

        choice = random.random()
        if choice < 0.35:
            # PESEL-style: YYMMDD-NNNNN (hyphen after date part makes it recognisable)
            year = random.randint(50, 99)
            month = random.randint(1, 12)
            day = random.randint(1, 28)
            serial = random.randint(10000, 99999)
            check = random.randint(0, 9)
            # 50% raw, 50% hyphenated after date
            if random.random() < 0.5:
                return f"{year:02d}{month:02d}{day:02d}{serial}{check}"
            else:
                return f"{year:02d}{month:02d}{day:02d}-{serial}{check}"
        elif choice < 0.55:
            # Czech/Slovak rodné číslo: YYMMDD/NNNN (slash separator — unique to admin numbers)
            year = random.randint(50, 99)
            month = random.randint(1, 12)
            day = random.randint(1, 28)
            suffix = random.randint(1000, 9999)
            return f"{year:02d}{month:02d}{day:02d}/{suffix}"
        elif choice < 0.70:
            # SSN-style with dashes: NNN-NN-NNNN (3-2-4 is distinctly SSN, not LIC_NO)
            return (f"{''.join(random.choices(D, k=3))}-"
                    f"{''.join(random.choices(D, k=2))}-"
                    f"{''.join(random.choices(D, k=4))}")
        elif choice < 0.82:
            # Spaced digit blocks: NNN NNN NNN (9 digits in groups of 3)
            return (f"{''.join(random.choices(D, k=3))} "
                    f"{''.join(random.choices(D, k=3))} "
                    f"{''.join(random.choices(D, k=3))}")
        else:
            # Generic alphanumeric ref with fixed LL-NNNNNNNNN pattern (hyphen after letters)
            letters = ''.join(random.choices('ABCDEFGHIJKLMNOPQRSTUVWXYZ', k=2))
            digits = ''.join(random.choices(D, k=9))
            return f"{letters}-{digits}"

    def generate_eu_license_number(self, config):
        """Generate a European driving licence number"""
        L = string.ascii_uppercase
        D = string.digits

        def d(n): return ''.join(random.choices(D, k=n))
        def l(n): return ''.join(random.choices(L, k=n))

        formats = [
            # Polish: CZ12345678
            lambda: l(2) + d(8),
            # Polish spaced: CZ 123456 78
            lambda: l(2) + ' ' + d(6) + ' ' + d(2),
            # German: B072RRV34
            lambda: random.choice(L) + d(3) + l(2) + 'V' + d(2),
            # German spaced: B 072 RRV 34
            lambda: random.choice(L) + ' ' + d(3) + ' ' + l(2) + random.choice(L) + ' ' + d(2),
            # Spanish 8 digits
            lambda: d(8),
            # Spanish spaced: 07 06 060481 4  (like the example)
            lambda: d(2) + ' ' + d(2) + ' ' + d(6) + ' ' + d(1),
            # Austrian/Finnish: AB123456
            lambda: l(2) + d(6),
            # Austrian spaced: AB 12 3456
            lambda: l(2) + ' ' + d(2) + ' ' + d(4),
            # French: 12AA12345 67
            lambda: d(2) + l(2) + d(5) + ' ' + d(2),
            # French spaced: 12 AA 123456 7
            lambda: d(2) + ' ' + l(2) + ' ' + d(6) + ' ' + d(1),
            # Italian: AA 123456A
            lambda: l(2) + ' ' + d(6) + random.choice(L),
            # Dutch: 1234567890
            lambda: d(10),
            # Swedish: 123456789012
            lambda: d(12),
            # Czech: 123456 AB
            lambda: d(6) + ' ' + l(2),
            # Generic alphanumeric: ABC-123456
            lambda: l(3) + '-' + d(6),
            # digits-hyphen-letter(s): 70042-G, 123456-AB
            lambda: d(5) + '-' + random.choice(L),
            lambda: d(6) + '-' + l(2),
            # letter(s)-hyphen-digits: A-70042, AB-123456
            lambda: random.choice(L) + '-' + d(5),
            lambda: l(2) + '-' + d(6),
            # Czech surname-based: MORGA753116SM9LJ35
            # Pattern: 5 surname letters + 6 digits + 2 letters + 1 digit + 2 letters + 2 digits
            lambda: l(5) + d(6) + l(2) + d(1) + l(2) + d(2),
            # Variant: 6 surname letters + 6 digits + 2 letters + 2 digits
            lambda: l(6) + d(6) + l(2) + d(2),
        ]
        return random.choice(formats)()

    def generate_eu_address_line1(self, config):
        """Generate first line of a European street address (street name + number).
        30% of the time, collapses both street and postcode/city onto one line."""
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
            ("1010", "WIEN"), ("8010", "GRAZ"), ("4020", "LINZ"),
            ("10115", "BERLIN"), ("20095", "HAMBURG"), ("80331", "MÜNCHEN"),
            ("28001", "MADRID"), ("08001", "BARCELONA"), ("41001", "SEVILLA"),
            ("00100", "HELSINKI"), ("33100", "TAMPERE"), ("20100", "TURKU"),
            ("75001", "PARIS"), ("69001", "LYON"), ("13001", "MARSEILLE"),
            ("00100", "ROMA"), ("20121", "MILANO"), ("10121", "TORINO"),
            ("1011", "AMSTERDAM"), ("3011", "ROTTERDAM"), ("2500", "DEN HAAG"),
        ]
        name = random.choice(eu_street_names)
        number = random.randint(1, 150)
        if random.random() < 0.5:
            apt = random.randint(1, 50)
            street = f"{name} {number}/{apt}"
        else:
            street = f"{name} {number}"

        # 30% chance: single-line address — suppress line2
        if random.random() < 0.30:
            postcode, city = random.choice(eu_postcodes_cities)
            line1 = f"{street}, {postcode} {city}"
            self.context['eu_addr_oneline'] = True
        else:
            line1 = street
            self.context['eu_addr_oneline'] = False
            self.context['eu_postcodes_cities'] = eu_postcodes_cities

        self.context['eu_addr1'] = line1
        return line1

    def generate_eu_address_line2(self, config):
        """Generate second line of a European address (postcode + city).
        Returns empty string when line1 already contains a single-line address."""
        if self.context.get('eu_addr_oneline'):
            return ""
        eu_postcodes_cities = self.context.get('eu_postcodes_cities', [
            ("00-001", "WARSZAWA"), ("30-001", "KRAKÓW"), ("80-001", "GDAŃSK"),
            ("50-001", "WROCŁAW"), ("60-001", "POZNAŃ"), ("90-001", "ŁÓDŹ"),
            ("1010", "WIEN"), ("8010", "GRAZ"), ("4020", "LINZ"),
            ("10115", "BERLIN"), ("20095", "HAMBURG"), ("80331", "MÜNCHEN"),
            ("28001", "MADRID"), ("08001", "BARCELONA"), ("41001", "SEVILLA"),
            ("00100", "HELSINKI"), ("33100", "TAMPERE"), ("20100", "TURKU"),
            ("75001", "PARIS"), ("69001", "LYON"), ("13001", "MARSEILLE"),
            ("00100", "ROMA"), ("20121", "MILANO"), ("10121", "TORINO"),
            ("1011", "AMSTERDAM"), ("3011", "ROTTERDAM"), ("2500", "DEN HAAG"),
        ])
        postcode, city = random.choice(eu_postcodes_cities)
        return f"{postcode} {city}"

# ================= HELPER FUNCTIONS =================

def get_ink_color(base_color_name, template_config):
    """
    Simulates printer ink variations.
    Returns BGR tuple.
    """
    if base_color_name == 'black':
        # Randomly choose between pure black, faded grey, or blue-ish black
        variations = [
            (20, 20, 20),   # Fresh Black
            (55, 50, 50),   # Faded Grey
            (80, 40, 40)    # Blue-Black Toner
        ]
        return random.choice(variations)
    elif base_color_name == 'red':
        return tuple(template_config['colors']['red_text'])
    elif base_color_name == 'white':
        return tuple(template_config['colors']['white_text'])
    else:
        return (0, 0, 0)

def apply_zoom_crop_jitter(img, bboxes):
    """
    Applies zoom in/out augmentation and updates bounding boxes.
    - 90% chance: Zoom in by cropping 5-20 pixels from random edges
    - 10% chance: Zoom out by adding 10-30 pixel black border
    Returns: (augmented_img, updated_bboxes, transform_info)
    """
    h, w = img.shape[:2]

    if random.random() < 0.9:
        # Zoom In: Crop random edges
        top = random.randint(5, 20)
        bottom = random.randint(5, 20)
        left = random.randint(5, 20)
        right = random.randint(5, 20)

        # Ensure we don't crop too much
        if h > top + bottom + 50 and w > left + right + 50:
            img = img[top:h-bottom, left:w-right]

            # Update bboxes: subtract crop amounts and denormalize/renormalize
            new_h, new_w = img.shape[:2]
            updated_bboxes = []

            for bbox in bboxes:
                # Denormalize from 0-1000 to pixel coordinates
                x1 = (bbox[0] / 1000.0) * w
                y1 = (bbox[1] / 1000.0) * h
                x2 = (bbox[2] / 1000.0) * w
                y2 = (bbox[3] / 1000.0) * h

                # Apply crop offset
                x1 = x1 - left
                y1 = y1 - top
                x2 = x2 - left
                y2 = y2 - top

                # Clip to new image bounds
                x1 = max(0, min(new_w, x1))
                y1 = max(0, min(new_h, y1))
                x2 = max(0, min(new_w, x2))
                y2 = max(0, min(new_h, y2))

                # Renormalize to 0-1000
                new_bbox = [
                    int(1000 * x1 / new_w),
                    int(1000 * y1 / new_h),
                    int(1000 * x2 / new_w),
                    int(1000 * y2 / new_h)
                ]
                updated_bboxes.append(new_bbox)

            return img, updated_bboxes, ('crop', top, bottom, left, right)
    else:
        # Zoom Out: Add black border
        border_size = random.randint(10, 30)
        img = cv2.copyMakeBorder(
            img,
            border_size, border_size, border_size, border_size,
            cv2.BORDER_CONSTANT,
            value=[0, 0, 0]
        )

        # Update bboxes: add border offset and renormalize
        new_h, new_w = img.shape[:2]
        updated_bboxes = []

        for bbox in bboxes:
            # Denormalize from 0-1000 to pixel coordinates (in original image)
            x1 = (bbox[0] / 1000.0) * w
            y1 = (bbox[1] / 1000.0) * h
            x2 = (bbox[2] / 1000.0) * w
            y2 = (bbox[3] / 1000.0) * h

            # Apply border offset
            x1 = x1 + border_size
            y1 = y1 + border_size
            x2 = x2 + border_size
            y2 = y2 + border_size

            # Renormalize to 0-1000 (with new dimensions)
            new_bbox = [
                int(1000 * x1 / new_w),
                int(1000 * y1 / new_h),
                int(1000 * x2 / new_w),
                int(1000 * y2 / new_h)
            ]
            updated_bboxes.append(new_bbox)

        return img, updated_bboxes, ('border', border_size)

    return img, bboxes, ('none',)

def apply_translation(img, bboxes):
    """
    Applies random translation (shift) to simulate off-center crop box.
    Shifts image by ±10-30 pixels in x and y directions.
    Returns: (augmented_img, updated_bboxes, transform_info)
    """
    if random.random() < 0.7:  # 70% chance of translation
        h, w = img.shape[:2]

        # Random shift amounts
        shift_x = random.randint(-30, 30)
        shift_y = random.randint(-30, 30)

        # Create translation matrix
        translation_matrix = np.float32([[1, 0, shift_x], [0, 1, shift_y]])

        # Apply translation with black border fill
        img = cv2.warpAffine(img, translation_matrix, (w, h),
                            borderMode=cv2.BORDER_CONSTANT,
                            borderValue=(0, 0, 0))

        # Update bboxes
        updated_bboxes = []
        for bbox in bboxes:
            # Denormalize from 0-1000 to pixel coordinates
            x1 = (bbox[0] / 1000.0) * w
            y1 = (bbox[1] / 1000.0) * h
            x2 = (bbox[2] / 1000.0) * w
            y2 = (bbox[3] / 1000.0) * h

            # Apply translation
            x1 += shift_x
            y1 += shift_y
            x2 += shift_x
            y2 += shift_y

            # Clip to image bounds
            x1 = max(0, min(w, x1))
            y1 = max(0, min(h, y1))
            x2 = max(0, min(w, x2))
            y2 = max(0, min(h, y2))

            # Renormalize to 0-1000
            new_bbox = [
                int(1000 * x1 / w),
                int(1000 * y1 / h),
                int(1000 * x2 / w),
                int(1000 * y2 / h)
            ]
            updated_bboxes.append(new_bbox)

        return img, updated_bboxes, ('translate', shift_x, shift_y)

    return img, bboxes, ('none',)

def apply_rotation(img, bboxes):
    """
    Applies gentle rotation (±2 degrees) to simulate imperfect deskewing.
    Returns: (augmented_img, updated_bboxes, transform_info)
    """
    if random.random() < 0.6:  # 60% chance of rotation
        h, w = img.shape[:2]

        # Random rotation angle between -2 and +2 degrees
        angle = random.uniform(-2.0, 2.0)

        # Get rotation matrix around image center
        center = (w // 2, h // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

        # Calculate new bounding box to avoid cropping
        cos = np.abs(rotation_matrix[0, 0])
        sin = np.abs(rotation_matrix[0, 1])
        new_w = int((h * sin) + (w * cos))
        new_h = int((h * cos) + (w * sin))

        # Adjust rotation matrix for new image size
        rotation_matrix[0, 2] += (new_w / 2) - center[0]
        rotation_matrix[1, 2] += (new_h / 2) - center[1]

        # Apply rotation with black border fill
        img = cv2.warpAffine(img, rotation_matrix, (new_w, new_h),
                            borderMode=cv2.BORDER_CONSTANT,
                            borderValue=(0, 0, 0))

        # Transform bounding boxes
        updated_bboxes = []
        for bbox in bboxes:
            # Denormalize from 0-1000 to pixel coordinates (original image)
            x1 = (bbox[0] / 1000.0) * w
            y1 = (bbox[1] / 1000.0) * h
            x2 = (bbox[2] / 1000.0) * w
            y2 = (bbox[3] / 1000.0) * h

            # Get all 4 corners of the bounding box
            corners = np.array([
                [x1, y1, 1],
                [x2, y1, 1],
                [x1, y2, 1],
                [x2, y2, 1]
            ])

            # Apply rotation matrix to all corners
            rotated_corners = corners @ rotation_matrix.T

            # Find new bounding box from rotated corners
            new_x1 = np.min(rotated_corners[:, 0])
            new_y1 = np.min(rotated_corners[:, 1])
            new_x2 = np.max(rotated_corners[:, 0])
            new_y2 = np.max(rotated_corners[:, 1])

            # Clip to new image bounds
            new_x1 = max(0, min(new_w, new_x1))
            new_y1 = max(0, min(new_h, new_y1))
            new_x2 = max(0, min(new_w, new_x2))
            new_y2 = max(0, min(new_h, new_y2))

            # Renormalize to 0-1000
            new_bbox = [
                int(1000 * new_x1 / new_w),
                int(1000 * new_y1 / new_h),
                int(1000 * new_x2 / new_w),
                int(1000 * new_y2 / new_h)
            ]
            updated_bboxes.append(new_bbox)

        return img, updated_bboxes, ('rotate', angle)

    return img, bboxes, ('none',)

def draw_bboxes_on_image(img, annotations):
    """
    Draw bounding boxes on image for debugging.
    Legend panel on the left shows label → color mapping.
    Only labels that appear in annotations are shown in the legend.
    """
    debug_img = img.copy()
    h, w = debug_img.shape[:2]

    label_colors = {
        'LIC_NO':      (0, 255, 0),
        'NAME':        (255, 80, 80),
        'SURNAME':     (255, 80, 80),
        'GIVEN_NAMES': (200, 80, 255),
        'DOB':         (0, 255, 255),    # yellow
        'BIRTH_PLACE': (0, 0, 220),       # red
        'ISS_DATE':    (255, 0, 255),
        'EXP_DATE':    (128, 0, 220),
        'AUTHORITY':   (255, 180, 0),     # teal
        'ADMIN_NO':    (0, 255, 128),
        'ADDRESS':     (255, 165, 0),
        'SEX':         (0, 128, 255),
        'HEIGHT':      (180, 255, 60),
        'BLOOD_GROUP': (60, 60, 255),
        'O':           (160, 160, 160),
    }
    default_color = (255, 255, 255)

    # Merge consecutive B-/I- tokens into one box per field span
    spans = []  # list of (base_label, merged_bbox)
    for annotation in annotations:
        label = annotation['label']
        bbox = annotation['bbox']
        base_label = label.split('-')[-1] if '-' in label else label
        prefix = label.split('-')[0] if '-' in label else ''

        same_line = (
            prefix == 'I'
            and spans
            and spans[-1][0] == base_label
            and bbox[1] <= spans[-1][1][3] + 10  # new token starts within current span's bottom
        )
        if same_line:
            prev_label, prev_bbox = spans[-1]
            spans[-1] = (prev_label, [
                min(prev_bbox[0], bbox[0]),
                min(prev_bbox[1], bbox[1]),
                max(prev_bbox[2], bbox[2]),
                max(prev_bbox[3], bbox[3]),
            ])
        else:
            spans.append((base_label, list(bbox)))

    for base_label, bbox in spans:
        color = label_colors.get(base_label, default_color)
        x1 = int((bbox[0] / 1000.0) * w)
        y1 = int((bbox[1] / 1000.0) * h)
        x2 = int((bbox[2] / 1000.0) * w)
        y2 = int((bbox[3] / 1000.0) * h)
        cv2.rectangle(debug_img, (x1, y1), (x2, y2), color, 1)

    # Build legend from labels that actually appear in this image
    seen_labels = []
    seen_set = set()
    for annotation in annotations:
        label = annotation['label']
        base_label = label.split('-')[-1] if '-' in label else label
        if base_label not in seen_set:
            seen_labels.append(base_label)
            seen_set.add(base_label)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.45
    font_thickness = 1
    row_h = 22
    swatch_size = 14
    padding = 10

    # Measure widest label to size the panel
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

    # Pad document image height to match panel if needed
    if h < panel_h:
        pad = np.zeros((panel_h - h, w, 3), dtype=np.uint8)
        debug_img = np.vstack([debug_img, pad])

    return np.hstack([panel, debug_img])

def apply_glare(img):
    """
    Simulates camera flash glare or light reflection on the document.
    Adds random bright spots that fade out radially.
    """
    if random.random() < 0.3:  # 30% chance of glare
        h, w = img.shape[:2]
        overlay = img.copy()

        # Random number of glare spots (1-2)
        num_glares = random.randint(1, 2)

        for _ in range(num_glares):
            # Random position for glare center
            center_x = random.randint(int(w * 0.2), int(w * 0.8))
            center_y = random.randint(int(h * 0.2), int(h * 0.8))

            # Random glare size (reduced maximum size)
            radius = random.randint(min(h, w) // 10, min(h, w) // 6)

            # Create radial gradient for glare effect
            for i in range(radius):
                alpha = 1.0 - (i / radius) ** 2  # Quadratic falloff
                intensity = int(120 * alpha)  # Brightness of glare (reduced from 200)

                cv2.circle(
                    overlay,
                    (center_x, center_y),
                    radius - i,
                    (intensity, intensity, intensity),
                    -1
                )

            # Blend glare with original image (reduced alpha for more subtle effect)
            alpha = random.uniform(0.15, 0.35)  # Glare intensity (reduced from 0.3-0.6)
            img = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)

    return img

def apply_shadows(img):
    """
    Simulates uneven lighting with subtle shadows/vignetting.
    """
    if random.random() < 0.3:  # 30% chance of shadows
        h, w = img.shape[:2]

        # Create shadow overlay
        shadow = np.ones((h, w), dtype=np.float32)

        # Random shadow type
        shadow_type = random.choice(['corner', 'edge', 'vignette'])

        if shadow_type == 'corner':
            # Shadow from one corner
            corner = random.choice(['tl', 'tr', 'bl', 'br'])
            for y in range(h):
                for x in range(w):
                    if corner == 'tl':
                        dist = np.sqrt(x**2 + y**2) / np.sqrt(w**2 + h**2)
                    elif corner == 'tr':
                        dist = np.sqrt((w-x)**2 + y**2) / np.sqrt(w**2 + h**2)
                    elif corner == 'bl':
                        dist = np.sqrt(x**2 + (h-y)**2) / np.sqrt(w**2 + h**2)
                    else:  # br
                        dist = np.sqrt((w-x)**2 + (h-y)**2) / np.sqrt(w**2 + h**2)
                    shadow[y, x] = 0.7 + 0.3 * dist

        elif shadow_type == 'edge':
            # Shadow from one edge
            edge = random.choice(['top', 'bottom', 'left', 'right'])
            intensity = random.uniform(0.6, 0.85)
            if edge == 'top':
                for y in range(h):
                    shadow[y, :] = intensity + (1 - intensity) * (y / h)
            elif edge == 'bottom':
                for y in range(h):
                    shadow[y, :] = intensity + (1 - intensity) * ((h - y) / h)
            elif edge == 'left':
                for x in range(w):
                    shadow[:, x] = intensity + (1 - intensity) * (x / w)
            else:  # right
                for x in range(w):
                    shadow[:, x] = intensity + (1 - intensity) * ((w - x) / w)

        else:  # vignette
            # Radial vignetting
            center_x, center_y = w // 2, h // 2
            max_dist = np.sqrt(center_x**2 + center_y**2)
            for y in range(h):
                for x in range(w):
                    dist = np.sqrt((x - center_x)**2 + (y - center_y)**2)
                    shadow[y, x] = 0.7 + 0.3 * (1 - dist / max_dist)

        # Apply shadow to image
        img = (img * shadow[:, :, np.newaxis]).astype(np.uint8)

    return img

def apply_color_temperature(img):
    """
    Simulates different color temperatures (warm/cool lighting).
    """
    if random.random() < 0.4:  # 40% chance of color temperature shift
        temp_shift = random.choice(['warm', 'cool', 'neutral'])

        if temp_shift == 'warm':
            # Add warm (yellowish/orange) tint
            warmth = random.uniform(1.05, 1.15)
            img[:, :, 2] = np.clip(img[:, :, 2] * warmth, 0, 255).astype(np.uint8)  # Red
            img[:, :, 1] = np.clip(img[:, :, 1] * random.uniform(1.0, 1.08), 0, 255).astype(np.uint8)  # Green
            img[:, :, 0] = np.clip(img[:, :, 0] * random.uniform(0.85, 0.95), 0, 255).astype(np.uint8)  # Blue

        elif temp_shift == 'cool':
            # Add cool (bluish) tint
            coolness = random.uniform(1.05, 1.15)
            img[:, :, 0] = np.clip(img[:, :, 0] * coolness, 0, 255).astype(np.uint8)  # Blue
            img[:, :, 1] = np.clip(img[:, :, 1] * random.uniform(0.95, 1.0), 0, 255).astype(np.uint8)  # Green
            img[:, :, 2] = np.clip(img[:, :, 2] * random.uniform(0.90, 0.98), 0, 255).astype(np.uint8)  # Red

    return img

def apply_motion_blur(img):
    """
    Simulates motion blur from camera shake.
    """
    if random.random() < 0.15:  # 15% chance of motion blur
        # Random motion blur direction and amount
        size = random.choice([3, 5, 7])
        angle = random.uniform(0, 180)

        # Create motion blur kernel
        kernel = np.zeros((size, size))
        kernel[int((size-1)/2), :] = np.ones(size)
        kernel = kernel / size

        # Rotate kernel to simulate different motion directions
        M = cv2.getRotationMatrix2D((size/2, size/2), angle, 1.0)
        kernel = cv2.warpAffine(kernel, M, (size, size))

        # Apply motion blur
        img = cv2.filter2D(img, -1, kernel)

    return img

def apply_saturation(img):
    """
    Adjusts color saturation to simulate different camera settings.
    """
    if random.random() < 0.4:  # 40% chance of saturation adjustment
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)

        # Randomly increase or decrease saturation
        sat_scale = random.uniform(0.7, 1.3)
        s = np.clip(s.astype(float) * sat_scale, 0, 255).astype('uint8')

        final_hsv = cv2.merge((h, s, v))
        img = cv2.cvtColor(final_hsv, cv2.COLOR_HSV2BGR)

    return img

def apply_sharpening(img):
    """
    Applies subtle sharpening to simulate phone camera processing.
    """
    if random.random() < 0.15:  # 15% chance of sharpening (reduced from 25%)
        # Sharpening kernel with reduced strength
        strength = random.uniform(0.1, 0.3)  # Reduced from 0.3-0.8
        kernel = np.array([
            [0, -strength, 0],
            [-strength, 1 + 4*strength, -strength],
            [0, -strength, 0]
        ])
        img = cv2.filter2D(img, -1, kernel)
        img = np.clip(img, 0, 255).astype(np.uint8)

    return img

def apply_cutout(img):
    """
    Simulates physical document damage, stains, occlusions, and wear.
    Creates random rectangular or circular cutouts with various effects.
    """
    if random.random() < 0.25:  # 25% chance of cutout/damage
        h, w = img.shape[:2]

        # Random number of damage spots (1-3)
        num_spots = random.randint(1, 3)

        for _ in range(num_spots):
            # Random damage type
            damage_type = random.choice(['stain', 'fade', 'dark_spot', 'scratch', 'corner_fold'])

            if damage_type == 'stain':
                # Coffee/water stains (brownish or grayish semi-transparent circles)
                center_x = random.randint(int(w * 0.1), int(w * 0.9))
                center_y = random.randint(int(h * 0.1), int(h * 0.9))
                radius = random.randint(min(h, w) // 15, min(h, w) // 8)

                # Create stain overlay
                overlay = img.copy()
                stain_color = random.choice([
                    (120, 140, 160),  # Grayish water stain
                    (100, 130, 180),  # Brownish coffee stain
                    (80, 110, 140)    # Yellowish stain
                ])
                cv2.circle(overlay, (center_x, center_y), radius, stain_color, -1)

                # Blend with feathered edges
                alpha = random.uniform(0.2, 0.4)
                img = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)

            elif damage_type == 'fade':
                # Faded rectangular area (simulates sun damage or wear)
                x1 = random.randint(0, w // 2)
                y1 = random.randint(0, h // 2)
                width = random.randint(w // 8, w // 4)
                height = random.randint(h // 8, h // 4)
                x2 = min(x1 + width, w)
                y2 = min(y1 + height, h)

                # Lighten the area
                fade_strength = random.uniform(1.2, 1.5)
                img[y1:y2, x1:x2] = np.clip(img[y1:y2, x1:x2] * fade_strength, 0, 255).astype(np.uint8)

            elif damage_type == 'dark_spot':
                # Dark smudge or dirt
                center_x = random.randint(int(w * 0.1), int(w * 0.9))
                center_y = random.randint(int(h * 0.1), int(h * 0.9))
                radius = random.randint(min(h, w) // 20, min(h, w) // 12)

                overlay = img.copy()
                darkness = random.randint(20, 60)
                cv2.circle(overlay, (center_x, center_y), radius, (darkness, darkness, darkness), -1)

                alpha = random.uniform(0.3, 0.5)
                img = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)

            elif damage_type == 'scratch':
                # Linear scratch or crease
                if random.choice([True, False]):
                    # Horizontal scratch
                    y = random.randint(int(h * 0.2), int(h * 0.8))
                    x1 = random.randint(0, w // 3)
                    x2 = random.randint(2 * w // 3, w)
                    thickness = random.randint(1, 3)
                    scratch_color = random.randint(180, 220)
                    cv2.line(img, (x1, y), (x2, y), (scratch_color, scratch_color, scratch_color), thickness)
                else:
                    # Vertical scratch
                    x = random.randint(int(w * 0.2), int(w * 0.8))
                    y1 = random.randint(0, h // 3)
                    y2 = random.randint(2 * h // 3, h)
                    thickness = random.randint(1, 3)
                    scratch_color = random.randint(180, 220)
                    cv2.line(img, (x, y1), (x, y2), (scratch_color, scratch_color, scratch_color), thickness)

            elif damage_type == 'corner_fold':
                # Folded corner (darkens a triangular region)
                corner = random.choice(['tl', 'tr', 'bl', 'br'])
                fold_size = random.randint(min(h, w) // 10, min(h, w) // 6)

                if corner == 'tl':
                    points = np.array([[0, 0], [fold_size, 0], [0, fold_size]], np.int32)
                elif corner == 'tr':
                    points = np.array([[w, 0], [w - fold_size, 0], [w, fold_size]], np.int32)
                elif corner == 'bl':
                    points = np.array([[0, h], [fold_size, h], [0, h - fold_size]], np.int32)
                else:  # br
                    points = np.array([[w, h], [w - fold_size, h], [w, h - fold_size]], np.int32)

                overlay = img.copy()
                cv2.fillPoly(overlay, [points], (100, 100, 100))
                alpha = random.uniform(0.2, 0.4)
                img = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)

    return img

def apply_jpeg_compression(img):
    """
    Simulates JPEG compression artifacts from mobile phone cameras.
    """
    if random.random() < 0.7:  # 70% chance of compression
        # Random JPEG quality (lower = more compression artifacts)
        quality = random.randint(65, 95)

        # Encode to JPEG and decode back
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        _, encimg = cv2.imencode('.jpg', img, encode_param)
        img = cv2.imdecode(encimg, 1)

    return img

def apply_pixel_augmentations(img):
    """
    Applies Blur, Noise, and Brightness changes.
    Does NOT rotate (to preserve bounding box integrity).
    """
    # 1. Random Blur (Simulate bad camera focus)
    if random.random() < 0.5:
        ksize = random.choice([3, 5])
        img = cv2.GaussianBlur(img, (ksize, ksize), 0)

    # 2. Random Noise (Simulate ISO grain)
    if random.random() < 0.4:
        sigma = random.randint(2, 8)
        gauss = np.random.normal(0, sigma, img.shape).astype('uint8')
        img = cv2.add(img, gauss)

    # 3. Brightness/Contrast (Simulate lighting conditions)
    if random.random() < 0.6:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)

        # Randomly darken or brighten
        val_scale = random.uniform(0.8, 1.15)
        v = np.clip(v.astype(float) * val_scale, 0, 255).astype('uint8')

        final_hsv = cv2.merge((h, s, v))
        img = cv2.cvtColor(final_hsv, cv2.COLOR_HSV2BGR)

    return img

def put_text_and_log(img, text, field_config, template_config):
    """
    Draws text with consistent baselines, proper spacing, robust font loading,
    and context-aware BIO tagging.
    """
    # Extract config values
    pos = tuple(field_config['pos'])
    scale = field_config['scale']
    label = field_config['label']
    color = field_config.get('color', 'black')
    is_bold = field_config.get('is_bold', False)
    thick = field_config.get('thick', 0)

    # Use the bold or normal font name from config
    font_name_pref = template_config['fonts']['bold'] if is_bold else template_config['fonts']['normal']

    # Get dynamic color
    color_bgr = get_ink_color(color, template_config)
    color_rgb = (color_bgr[2], color_bgr[1], color_bgr[0])

    # Calculate Font Size based on Global Scale
    font_size = int(scale * GLOBAL_FONT_SCALE)

    # --- ROBUST FONT SELECTION ---
    try:
        # 1. Try loading by name (e.g., "Helvetica-Bold")
        font = ImageFont.truetype(font_name_pref, font_size)
    except OSError as e:
        print(e)
        try:
            # 2. Try macOS specific system paths for Helvetica
            # index 0 = Regular, 1 = Bold
            font_index = 1 if is_bold else 0
            font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", font_size, index=font_index)
        except OSError:
            try:
                # 3. Try generic Arial (common on Windows/Linux)
                font = ImageFont.truetype("arial.ttf", font_size)
            except OSError:
                # 4. Final Fallback: Default bitmap font (ugly but works)
                print(f"Warning: Could not load requested font. Using default for {text}")
                font = ImageFont.load_default()

    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw_img = ImageDraw.Draw(img_pil)

    x, y = pos
    current_x = x
    h, w = img.shape[:2]

    # --- 1. SETUP METRICS ---
    # Get font metrics to calculate consistent baseline
    try:
        ascent, descent = font.getmetrics()
    except AttributeError:
        # Fallback for default font which might lack metrics
        ascent, descent = font_size, 5

    consistent_top = y - ascent

    # Calculate space width using proper typographic length
    try:
        space_width = font.getlength(" ")
    except AttributeError:
        space_width = draw_img.textlength(" ", font=font)

    # Split text into words
    words = text.split()

    for word in words:
        if not word.strip():
            continue

        # --- 2. DRAWING (Visuals) ---
        # Draw the word with consistent top (all words share same baseline)
        word_y_position = consistent_top

        # Check if word is a standalone punctuation character that needs vertical adjustment
        # High punctuation: floats near top (apostrophes, quotes)
        high_punctuation = {',', "'", '"', '`', ''', ''', '"', '"'}
        # Mid-line punctuation: should be vertically centered with text (math operators, dashes)
        mid_punctuation = {'-', '–', '—', '+', '=', '~', '·', '•', '*', '/', '×', '÷'}

        if word in high_punctuation:
            # These characters float high - adjust to align with x-height
            try:
                punct_bbox = font.getbbox(word)
                punct_height = punct_bbox[3] - punct_bbox[1]
                x_height = ascent * 0.6
                vertical_offset = (x_height - punct_height) / 2 + (ascent - x_height)
                word_y_position = consistent_top + vertical_offset
            except (AttributeError, TypeError):
                word_y_position = consistent_top + (ascent * 0.3)
        elif word in mid_punctuation:
            # These characters should be vertically centered with uppercase letters
            # Use a simple fixed offset: shift down by ~35% of ascent to center with caps
            word_y_position = consistent_top + (ascent * 0.35)

        # Apply stroke/thickness if specified
        if thick > 0:
            draw_img.text((current_x, word_y_position), word, font=font, fill=color_rgb,
                         stroke_width=thick, stroke_fill=color_rgb, anchor='lt')
        else:
            draw_img.text((current_x, word_y_position), word, font=font, fill=color_rgb, anchor='lt')

        # --- 3. BOUNDING BOX (Data) ---
        # Get the actual ink bounding box for the word using textbbox
        try:
            # textbbox returns absolute coordinates of the bounding box
            word_bbox = draw_img.textbbox((current_x, word_y_position), word, font=font, anchor='lt')
        except AttributeError:
            # Fallback: use getbbox and calculate manually
            bbox_offsets = font.getbbox(word)
            word_bbox = [
                current_x + bbox_offsets[0],
                word_y_position + bbox_offsets[1],
                current_x + bbox_offsets[2],
                word_y_position + bbox_offsets[3]
            ]

        # Add padding to account for anti-aliasing and stroke
        padding = max(1, thick // 2)
        min_x = word_bbox[0] - padding
        min_y = word_bbox[1] - padding
        max_x = word_bbox[2] + padding
        max_y = word_bbox[3] + padding

        norm_box = [
            int(1000 * min_x / w),
            int(1000 * min_y / h),
            int(1000 * max_x / w),
            int(1000 * max_y / h)
        ]
        norm_box = [max(0, min(1000, val)) for val in norm_box]

        # --- 4. SMART BIO LOGIC ---
        raw_label = label

        if raw_label == 'O':
            final_label = 'O'
        else:
            # Check context: If the PREVIOUS saved token had the same label,
            # we continue with "I-", even if this is a new line or block.
            if len(current_annotations) > 0:
                last_entry = current_annotations[-1]
                last_full_label = last_entry['label']

                # Strip existing B-/I- prefix
                last_entity = last_full_label.split("-")[1] if "-" in last_full_label else last_full_label

                if last_entity == raw_label:
                    prefix = "I-"
                else:
                    prefix = "B-"
            else:
                prefix = "B-"

            final_label = f"{prefix}{raw_label}"

        # Replace en-dash with regular hyphen for tokenization
        word_text = word.replace('–', '-')

        current_annotations.append({
            "token": word_text,
            "bbox": norm_box,
            "label": final_label
        })

        # --- 5. ADVANCE CURSOR ---
        try:
            word_advance = font.getlength(word)
        except AttributeError:
            word_advance = draw_img.textlength(word, font=font)

        # Advance by word width plus space
        current_x += word_advance + space_width

    img[:] = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

def place_image(base_img, overlay_path, box_config):
    """Simple image placement (for Faces) with transparency support"""
    if not os.path.exists(overlay_path):
        return
    overlay = cv2.imread(overlay_path, cv2.IMREAD_UNCHANGED)
    if overlay is None:
        return

    bx, by, bw, bh = box_config
    overlay_resized = cv2.resize(overlay, (bw, bh))

    # Handle transparency if alpha channel exists
    if overlay_resized.shape[2] == 4:  # Has alpha channel
        alpha = overlay_resized[:, :, 3] / 255.0
        for c in range(3):  # Apply alpha blending for each color channel
            base_img[by:by+bh, bx:bx+bw, c] = (
                alpha * overlay_resized[:, :, c] +
                (1 - alpha) * base_img[by:by+bh, bx:bx+bw, c]
            )
    else:
        base_img[by:by+bh, bx:bx+bw] = overlay_resized

# Standard EU driver's licence field-number → KEY label mapping (EU Directive 2006/126/EC)
_EU_FIELD_KEY_LABELS = {
    "1.":  "SURNAME_KEY",
    "2.":  "GIVEN_NAMES_KEY",
    "3.":  "DOB_KEY",
    "4a.": "ISS_DATE_KEY",
    "4b.": "EXP_DATE_KEY",
    "4c.": "AUTHORITY_KEY",
    "4d.": "ADMIN_NO_KEY",
    "5.":  "LIC_NO_KEY",
    "8.":  "ADDRESS_KEY",
}


def process_static_anchors(img, static_anchors):
    """Process static anchor text and add to annotations with position jitter"""
    h, w = img.shape[:2]

    for anchor in static_anchors:
        text = anchor['text']
        raw_box = anchor['bbox']

        # Unpack GIMP format [x, y, w, h]
        x, y, width_px, height_px = raw_box

        # Apply random position jitter to prevent position memorization
        if random.random() < 0.8:  # 80% chance of jitter
            jitter_x = random.randint(-4, 4)  # ±8 pixels horizontal
            jitter_y = random.randint(-4, 4)  # ±8 pixels vertical
            x += jitter_x
            y += jitter_y

        # Convert to [x1, y1, x2, y2]
        x1 = x
        y1 = y
        x2 = x + width_px
        y2 = y + height_px

        # Normalize to 0-1000
        norm_box = [
            int(1000 * x1 / w),
            int(1000 * y1 / h),
            int(1000 * x2 / w),
            int(1000 * y2 / h)
        ]

        # Clamp just in case
        norm_box = [max(0, min(1000, val)) for val in norm_box]

        label = _EU_FIELD_KEY_LABELS.get(text, 'O')
        ner_label = f"B-{label}" if label != 'O' else 'O'

        current_annotations.append({
            "token": text,
            "bbox": norm_box,
            "label": ner_label
        })

# ================= MAIN GENERATOR =================

def generate_synthetic_document(filename_prefix, template_config, output_img_dir, output_json_dir, doc_type_name=None, debug=False, silent=False):
    """Generate a synthetic document based on template configuration"""
    global current_annotations
    current_annotations = []  # Reset for this image

    # Load template image
    img = cv2.imread(template_config['template_path'])
    if img is None:
        if not silent:
            print(f"Error: Template not found at {template_config['template_path']}")
        return

    # Initialize data generator with document type context
    data_gen = DataGenerator(doc_type_name=doc_type_name)

    # --- 1. PLACE PHOTO ASSETS (disabled) ---
    # if 'photo_box' in template_config and os.path.exists(template_config.get('faces_dir', '')):
    #     faces_dir = template_config['faces_dir']
    #     faces = [f for f in os.listdir(faces_dir) if f.endswith(('png','jpg','jpeg'))]
    #     if faces:
    #         place_image(img, os.path.join(faces_dir, random.choice(faces)), template_config['photo_box'])

    # --- 2. GENERATE AND PLACE DYNAMIC TEXT FIELDS ---
    field_mappings = template_config['field_mappings']

    # Track which address line to use for state_country if addr_line2 is skipped
    addr_line2_used = False

    for field_name, field_config in field_mappings.items():
        # Generate data for this field
        generated_text = data_gen.generate(field_name, field_config)

        # Apply random position jitter to prevent position memorization
        # This forces the model to learn semantic relationships instead of absolute coordinates
        jittered_config = field_config.copy()
        if random.random() < 0.8:  # 80% chance of jitter
            jitter_x = random.randint(-4, 4)  # ±8 pixels horizontal
            jitter_y = random.randint(-4, 4)  # ±8 pixels vertical
            original_pos = field_config['pos']
            jittered_config['pos'] = [original_pos[0] + jitter_x, original_pos[1] + jitter_y]

        # Handle optional fields
        if field_config.get('optional', False):
            # For address_line2, randomly decide whether to include it
            if field_name == 'txt_addr_line2':
                if random.choice([True, False]) and generated_text:
                    put_text_and_log(img, generated_text, jittered_config, template_config)
                    addr_line2_used = True
                continue

        # Handle state_country positioning based on whether addr_line2 was used
        if field_name == 'txt_state_country':
            if not addr_line2_used and 'txt_addr_line2' in field_mappings:
                # Use addr_line2 position for state_country
                alt_config = jittered_config.copy()
                alt_config['pos'] = field_mappings['txt_addr_line2']['pos']
                # Apply jitter to alt position too
                if random.random() < 0.8:
                    jitter_x = random.randint(-4, 4)
                    jitter_y = random.randint(-4, 4)
                    alt_config['pos'] = [alt_config['pos'][0] + jitter_x, alt_config['pos'][1] + jitter_y]
                put_text_and_log(img, generated_text, alt_config, template_config)
            else:
                put_text_and_log(img, generated_text, jittered_config, template_config)
            continue

        # Place text on image with jittered position
        put_text_and_log(img, generated_text, jittered_config, template_config)

    # --- 3. PROCESS STATIC ANCHORS ---
    if 'static_anchors' in template_config:
        process_static_anchors(img, template_config['static_anchors'])

    # Sort annotations by position (top to bottom, left to right)
    current_annotations.sort(key=lambda x: (x['bbox'][1], x['bbox'][0]))

    # --- 4. APPLY AUGMENTATIONS ---
    # Extract bboxes for transformation
    bboxes = [item['bbox'] for item in current_annotations]

    # Apply geometric transformations that affect bounding boxes
    img, bboxes, _ = apply_rotation(img, bboxes)          # Gentle rotation ±2° for imperfect deskewing
    img, bboxes, _ = apply_translation(img, bboxes)       # Shift ±10-30px for off-center crop

    # Apply lighting effects (doesn't affect bboxes)
    img = apply_glare(img)                                # Camera flash glare (reduced intensity)
    img = apply_shadows(img)                              # Uneven lighting/shadows
    img = apply_color_temperature(img)                    # Color temperature shifts (warm/cool)

    # Apply pixel-level augmentations (doesn't affect bboxes)
    # img = apply_pixel_augmentations(img)                  # Blur, noise, brightness
    img = apply_motion_blur(img)                          # Camera shake motion blur
    img = apply_saturation(img)                           # Color saturation variation
    img = apply_sharpening(img)                           # Over-sharpening from phone cameras
    img = apply_cutout(img)                               # Document damage, stains, wear

    # Apply zoom/crop jitter last (affects bboxes)
    img, bboxes, _ = apply_zoom_crop_jitter(img, bboxes)  # Crop edges or add borders

    # Update annotations with transformed bboxes
    for i, annotation in enumerate(current_annotations):
        annotation['bbox'] = bboxes[i]

    # Apply JPEG compression last (after all other augmentations)
    # img = apply_jpeg_compression(img)                     # JPEG compression artifacts

    # --- 5. SAVE OUTPUTS ---
    img_filename = f"{filename_prefix}.jpg"
    json_filename = f"{filename_prefix}.json"
    debug_filename = f"{filename_prefix}_debug.jpg"

    # Save Image
    os.makedirs(output_img_dir, exist_ok=True)
    cv2.imwrite(os.path.join(output_img_dir, img_filename), img)

    # Save Debug Image with bounding boxes (only if debug mode is enabled)
    if debug:
        debug_img = draw_bboxes_on_image(img, current_annotations)
        debug_dir = os.path.join(output_img_dir, 'debug')
        os.makedirs(debug_dir, exist_ok=True)
        cv2.imwrite(os.path.join(debug_dir, debug_filename), debug_img)

    # Save JSON Ground Truth
    json_data = {
        "id": filename_prefix,
        "image_path": img_filename,
        "tokens": [item['token'] for item in current_annotations],
        "bboxes": [item['bbox'] for item in current_annotations],
        "ner_tags": [item['label'] for item in current_annotations]
    }

    os.makedirs(output_json_dir, exist_ok=True)
    with open(os.path.join(output_json_dir, json_filename), "w") as f:
        json.dump(json_data, f, indent=2)

    if not silent:
        print(f"Generated: {img_filename}")

def generate_single_document_worker(args):
    """Worker function for parallel document generation"""
    filename_prefix, template_config, output_img_dir, output_json_dir, doc_type_name, debug, silent = args

    # Each worker needs its own global annotations list
    global current_annotations
    current_annotations = []

    try:
        generate_synthetic_document(
            filename_prefix,
            template_config,
            output_img_dir,
            output_json_dir,
            doc_type_name=doc_type_name,
            debug=debug,
            silent=silent
        )
        return True
    except Exception as e:
        if not silent:
            print(f"Error generating {filename_prefix}: {e}")
        return False

def generate_dataset(doc_type_name, num_samples=100, output_base_dir='output', debug=False, num_workers=None, config_path='document_types.json', template_counts=None):
    """Generate a dataset for a specific document type with parallel processing.

    template_counts: optional dict {template_id: count}. Matched templates use their
    explicit count; all other templates share num_samples evenly.
    """
    print(f"Loading configuration for document type: {doc_type_name}")

    # Load document type configuration
    doc_config = get_document_type_config(doc_type_name, config_path)

    print(f"Document Type: {doc_config['name']}")
    print(f"Number of templates: {len(doc_config['templates'])}")
    print(f"Generating {num_samples} samples...")
    if debug:
        print("Debug mode: ON - Bounding boxes will be drawn on images")

    # Determine number of workers
    if num_workers is None:
        num_workers = max(1, cpu_count() - 1)  # Leave one core free
    print(f"Using {num_workers} parallel workers")

    # Create output directories
    output_img_dir = os.path.join(output_base_dir, 'images')
    output_json_dir = os.path.join(output_base_dir, 'json')
    os.makedirs(output_img_dir, exist_ok=True)
    os.makedirs(output_json_dir, exist_ok=True)

    templates = doc_config['templates']
    template_counts = template_counts or {}

    # Templates without an explicit count share num_samples evenly
    unspecified = [t for t in templates if t.get('template_id') not in template_counts]
    if unspecified:
        base = num_samples // len(unspecified)
        unspec_remainder = num_samples % len(unspecified)
    else:
        base = unspec_remainder = 0

    # Prepare all tasks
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
            # Silent mode when using parallel workers to avoid cluttered output
            silent = num_workers > 1
            tasks.append((
                filename_prefix,
                template_config,
                output_img_dir,
                output_json_dir,
                doc_type_name,
                debug,
                silent
            ))
            sample_idx += 1

    # Generate documents in parallel
    print(f"\nGenerating {len(tasks)} documents using {num_workers} workers...")

    if num_workers > 1:
        with Pool(num_workers) as pool:
            if TQDM_AVAILABLE:
                results = list(tqdm(pool.imap(generate_single_document_worker, tasks), total=len(tasks), desc="Generating", unit="doc"))
            else:
                results = pool.map(generate_single_document_worker, tasks)

        success_count = sum(results)
        print(f"\nSuccessfully generated: {success_count}/{len(tasks)} samples")
    else:
        # Single-threaded fallback
        if TQDM_AVAILABLE:
            for task in tqdm(tasks, desc="Generating", unit="doc"):
                generate_single_document_worker(task)
        else:
            for task in tasks:
                generate_single_document_worker(task)

    print(f"\nDone! Generated {num_samples} samples across {len(templates)} template(s)")
    print(f"Images saved to: {output_img_dir}")
    print(f"JSON annotations saved to: {output_json_dir}")
    if debug:
        print(f"Debug images with bounding boxes saved to: {os.path.join(output_img_dir, 'debug')}")

# ================= CLI INTERFACE =================

def main():
    parser = argparse.ArgumentParser(
        description='Generate synthetic document datasets',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  # Generate 1000 driver's license samples
  python generate_script.py drivers_license --num-samples 1000

  # List all available document types
  python generate_script.py --list

  # Generate with custom output directory
  python generate_script.py drivers_license --num-samples 500 --output-dir my_dataset

  # Generate with debug mode (saves images with bounding boxes)
  python generate_script.py voters_card --num-samples 10 --debug

  # Generate with parallel workers (faster)
  python generate_script.py drivers_license --num-samples 5000 --workers 8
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
        default='output',
        help='Output directory for generated files (default: output)'
    )

    parser.add_argument(
        '--config',
        type=str,
        default='document_types.json',
        help='Path to document types configuration file (default: document_types.json)'
    )

    parser.add_argument(
        '--debug',
        action='store_true',
        help='Enable debug mode to save images with bounding boxes drawn'
    )

    parser.add_argument(
        '--workers',
        type=int,
        default=None,
        help='Number of parallel workers (default: CPU count - 1)'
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

    # List document types if requested
    if args.list:
        print("Available document types:")
        doc_types = list_document_types(args.config)
        for dt in doc_types:
            config = get_document_type_config(dt, args.config)
            print(f"  - {dt}: {config['name']} ({len(config['templates'])} template(s))")
        return

    # Validate document type is provided
    if not args.doc_type:
        parser.error("doc_type is required (or use --list to see available types)")

    # --list-templates: print template IDs for the doc type and exit
    if args.list_templates:
        config = get_document_type_config(args.doc_type, args.config)
        print(f"Templates for '{args.doc_type}':")
        for t in config['templates']:
            print(f"  {t.get('template_id', '(no id)'):<40}  {t['template_name']}")
        return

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

    # Generate dataset
    try:
        generate_dataset(
            args.doc_type,
            num_samples=args.num_samples,
            output_base_dir=args.output_dir,
            debug=args.debug,
            num_workers=args.workers,
            config_path=args.config,
            template_counts=template_counts or None,
        )
    except Exception as e:
        print(f"Error: {e}")
        return 1

    return 0

if __name__ == "__main__":
    exit(main())
