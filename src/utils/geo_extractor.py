"""
Arabic Geolocation Extractor
Extracts location mentions from Arabic text and maps to coordinates.
"""

import re
from loguru import logger


# Gulf region location gazetteer — Arabic name → (lat, lon, english_name)
GULF_GAZETTEER = {
    # Yemen
    "مأرب": (15.47, 45.32, "Marib"),
    "صنعاء": (15.37, 44.19, "Sanaa"),
    "عدن": (12.80, 45.03, "Aden"),
    "تعز": (13.58, 44.02, "Taiz"),
    "الحديدة": (14.80, 42.95, "Hodeidah"),
    "حضرموت": (15.33, 48.78, "Hadramaut"),
    "المكلا": (14.54, 49.13, "Mukalla"),
    "الجوف": (16.05, 45.50, "Al Jawf"),
    "صعدة": (16.94, 43.76, "Saada"),
    "حجة": (15.69, 43.60, "Hajjah"),
    "البيضاء": (14.17, 45.57, "Al Bayda"),
    "شبوة": (14.85, 47.02, "Shabwah"),
    "لحج": (13.05, 44.88, "Lahij"),
    "ابين": (13.37, 46.05, "Abyan"),
    "الضالع": (13.70, 44.73, "Al Dhale"),
    "اب": (13.97, 44.18, "Ibb"),

    # UAE
    "ابوظبي": (24.45, 54.38, "Abu Dhabi"),
    "دبي": (25.20, 55.27, "Dubai"),
    "الشارقة": (25.34, 55.41, "Sharjah"),
    "العين": (24.22, 55.77, "Al Ain"),
    "الفجيرة": (25.12, 56.33, "Fujairah"),
    "رأس الخيمة": (25.79, 55.94, "Ras Al Khaimah"),
    "عجمان": (25.41, 55.43, "Ajman"),

    # Saudi Arabia
    "الرياض": (24.71, 46.68, "Riyadh"),
    "جدة": (21.49, 39.19, "Jeddah"),
    "مكة": (21.39, 39.86, "Mecca"),
    "المدينة": (24.47, 39.61, "Medina"),
    "الدمام": (26.43, 50.10, "Dammam"),
    "جازان": (16.89, 42.55, "Jazan"),
    "نجران": (17.49, 44.13, "Najran"),
    "تبوك": (28.38, 36.57, "Tabuk"),
    "ابها": (18.22, 42.50, "Abha"),

    # Oman
    "مسقط": (23.59, 58.54, "Muscat"),
    "صلالة": (17.02, 54.09, "Salalah"),
    "صحار": (24.35, 56.73, "Sohar"),

    # Bahrain / Qatar / Kuwait
    "المنامة": (26.23, 50.59, "Manama"),
    "الدوحة": (25.29, 51.53, "Doha"),
    "الكويت": (29.38, 47.99, "Kuwait City"),

    # Iraq
    "بغداد": (33.31, 44.37, "Baghdad"),
    "البصرة": (30.51, 47.81, "Basra"),
    "الموصل": (36.34, 43.14, "Mosul"),
    "اربيل": (36.19, 44.01, "Erbil"),

    # Sudan
    "الخرطوم": (15.59, 32.53, "Khartoum"),
    "بورتسودان": (19.62, 37.22, "Port Sudan"),
    "الفاشر": (13.63, 25.35, "El Fasher"),

    # Libya
    "طرابلس": (32.90, 13.18, "Tripoli"),
    "بنغازي": (32.12, 20.09, "Benghazi"),
    "مصراتة": (32.38, 15.09, "Misrata"),

    # Strategic locations
    "باب المندب": (12.58, 43.33, "Bab el-Mandeb"),
    "مضيق هرمز": (26.57, 56.25, "Strait of Hormuz"),
    "البحر الاحمر": (20.00, 38.00, "Red Sea"),
    "خليج عدن": (12.50, 47.00, "Gulf of Aden"),
    "الخليج العربي": (26.00, 52.00, "Arabian Gulf"),
}

# Directional keywords
DIRECTION_KEYWORDS = {
    "شمال": "north",
    "جنوب": "south",
    "شرق": "east",
    "غرب": "west",
    "شمالي": "northern",
    "جنوبي": "southern",
    "شرقي": "eastern",
    "غربي": "western",
    "الحدود": "border",
    "الساحل": "coast",
}


def extract_locations(text):
    """Extract location mentions from Arabic text.

    Returns list of dicts with lat, lon, name, and matched text.
    """
    locations = []
    seen = set()

    for arabic_name, (lat, lon, english_name) in GULF_GAZETTEER.items():
        if arabic_name in text and arabic_name not in seen:
            # Find context around the match
            idx = text.find(arabic_name)
            context_start = max(0, idx - 30)
            context_end = min(len(text), idx + len(arabic_name) + 30)
            context = text[context_start:context_end]

            locations.append({
                "lat": lat,
                "lon": lon,
                "name": english_name,
                "arabic_name": arabic_name,
                "context": context,
            })
            seen.add(arabic_name)

    return locations


def extract_directions(text):
    """Extract directional references from text."""
    found = []
    for ar_dir, en_dir in DIRECTION_KEYWORDS.items():
        if ar_dir in text:
            found.append(en_dir)
    return found


def enrich_alert_with_location(alert_text):
    """Extract location and return best match for an alert."""
    locations = extract_locations(alert_text)
    if locations:
        # Return first (most prominent) location
        loc = locations[0]
        directions = extract_directions(alert_text)
        return {
            "lat": loc["lat"],
            "lon": loc["lon"],
            "name": loc["name"],
            "arabic_name": loc["arabic_name"],
            "directions": directions,
        }
    return None


if __name__ == "__main__":
    # Test
    test_texts = [
        "رصد تحركات عسكرية كبيرة في محافظة مأرب قادمة من الجنوب",
        "غارات جوية على مواقع في صنعاء وتعز",
        "سفينة حربية تعبر مضيق هرمز",
        "الطقس مشمس في الرياض",
    ]

    for text in test_texts:
        locs = extract_locations(text)
        dirs = extract_directions(text)
        print(f"Text: {text[:60]}")
        print(f"  Locations: {[l['name'] for l in locs]}")
        print(f"  Directions: {dirs}")
        print()
