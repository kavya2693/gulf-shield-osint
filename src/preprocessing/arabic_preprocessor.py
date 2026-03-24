"""
Arabic Text Preprocessing Pipeline
Cleans and normalizes Arabic text for classification.
"""

import re
import json
from pathlib import Path

import pandas as pd
from loguru import logger


class ArabicPreprocessor:
    """Preprocesses Arabic text for military OSINT classification."""

    # Arabic diacritics (tashkeel)
    DIACRITICS = re.compile(r"[\u0617-\u061A\u064B-\u0652]")

    # Arabic tatweel (kashida)
    TATWEEL = re.compile(r"\u0640")

    # URLs
    URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")

    # Mentions & hashtags
    MENTION_PATTERN = re.compile(r"@\w+")

    # Emojis
    EMOJI_PATTERN = re.compile(
        "["
        "\U0001F600-\U0001F64F"
        "\U0001F300-\U0001F5FF"
        "\U0001F680-\U0001F6FF"
        "\U0001F1E0-\U0001F1FF"
        "\U00002702-\U000027B0"
        "]+",
        flags=re.UNICODE,
    )

    # Arabic letter normalization mapping
    NORMALIZATION_MAP = {
        "\u0622": "\u0627",  # alef madda -> alef
        "\u0623": "\u0627",  # alef hamza above -> alef
        "\u0625": "\u0627",  # alef hamza below -> alef
        "\u0649": "\u064A",  # alef maksura -> ya
        "\u0629": "\u0647",  # ta marbuta -> ha
    }

    # Military-related Arabic keywords for relevance filtering
    MILITARY_KEYWORDS = [
        "عسكري", "جيش", "قوات", "هجوم", "قصف", "صاروخ",
        "طائرة", "مسيرة", "درون", "دبابة", "مدرعة",
        "اشتباك", "معركة", "حرب", "سلاح", "ذخيرة",
        "انفجار", "غارة", "قنبلة", "لغم", "كمين",
        "تحشيد", "انتشار", "تعزيزات", "رتل", "قافلة",
        "شهيد", "قتيل", "جريح", "إصابة", "ضحايا",
        "حوثي", "تحالف", "مقاومة", "ميليشيا",
    ]

    def __init__(self, min_length=10, max_length=512):
        self.min_length = min_length
        self.max_length = max_length

    def clean_text(self, text):
        """Clean a single Arabic text."""
        if not text or not isinstance(text, str):
            return ""

        # Remove URLs
        text = self.URL_PATTERN.sub("", text)

        # Remove mentions
        text = self.MENTION_PATTERN.sub("", text)

        # Remove emojis
        text = self.EMOJI_PATTERN.sub("", text)

        # Remove diacritics
        text = self.DIACRITICS.sub("", text)

        # Remove tatweel
        text = self.TATWEEL.sub("", text)

        # Normalize Arabic letters
        for orig, replacement in self.NORMALIZATION_MAP.items():
            text = text.replace(orig, replacement)

        # Remove extra whitespace
        text = re.sub(r"\s+", " ", text).strip()

        return text

    def is_arabic(self, text):
        """Check if text is predominantly Arabic."""
        if not text:
            return False
        arabic_chars = len(re.findall(r"[\u0600-\u06FF]", text))
        total_chars = len(re.findall(r"\S", text))
        if total_chars == 0:
            return False
        return (arabic_chars / total_chars) > 0.3

    def has_military_relevance(self, text):
        """Check if text contains military-related keywords."""
        return any(kw in text for kw in self.MILITARY_KEYWORDS)

    def process_raw_data(self, input_path, output_path=None):
        """Process raw Telegram data JSON into cleaned dataset."""
        input_path = Path(input_path)

        with open(input_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        logger.info(f"Processing {len(raw_data)} raw messages")

        processed = []
        for msg in raw_data:
            text = msg.get("text", "")
            cleaned = self.clean_text(text)

            # Filter
            if len(cleaned) < self.min_length:
                continue
            if not self.is_arabic(cleaned):
                continue

            processed.append({
                "id": msg.get("id"),
                "channel": msg.get("channel"),
                "text": cleaned,
                "original_text": text,
                "date": msg.get("date"),
                "views": msg.get("views", 0),
                "has_military_keywords": self.has_military_relevance(cleaned),
            })

        df = pd.DataFrame(processed)
        logger.info(
            f"After filtering: {len(df)} messages "
            f"({df['has_military_keywords'].sum()} with military keywords)"
        )

        # Save
        if output_path is None:
            output_path = Path("data/processed") / f"cleaned_{input_path.stem}.csv"

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False, encoding="utf-8")
        logger.info(f"Saved processed data to {output_path}")

        return df

    def create_labeling_file(self, df, output_path="data/labeled/to_label.csv"):
        """Create a CSV file for manual labeling.

        Prioritizes messages with military keywords.
        Labels: military_movement, equipment_sighting, conflict_escalation,
                casualty_report, political_statement, irrelevant
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Prioritize military keyword messages
        military = df[df["has_military_keywords"]].head(1500)
        other = df[~df["has_military_keywords"]].sample(
            min(500, len(df[~df["has_military_keywords"]])),
            random_state=42,
        )

        to_label = pd.concat([military, other]).sample(frac=1, random_state=42)
        to_label["label"] = ""  # empty column for manual labeling
        to_label[["id", "text", "channel", "date", "label"]].to_csv(
            output_path, index=False, encoding="utf-8"
        )

        logger.info(
            f"Created labeling file with {len(to_label)} samples at {output_path}"
        )
        return to_label


def generate_synthetic_training_data(output_path="data/labeled/synthetic_train.csv"):
    """Generate synthetic labeled training data for bootstrapping.

    This creates example Arabic military posts for each category
    so you can start training immediately while collecting real data.
    """
    samples = [
        # military_movement
        ("قوات التحالف تتحرك نحو الجنوب في عملية عسكرية واسعة", "military_movement"),
        ("رصد تحركات عسكرية كبيرة على الحدود الشمالية", "military_movement"),
        ("رتل عسكري يتجه نحو مدينة مأرب من عدة محاور", "military_movement"),
        ("انتشار قوات خاصة في محيط المطار", "military_movement"),
        ("تعزيزات عسكرية ضخمة تصل الى خطوط المواجهة", "military_movement"),
        ("حشود عسكرية على الحدود تنذر بعملية وشيكة", "military_movement"),
        ("قوات الجيش تعيد الانتشار في المنطقة الغربية", "military_movement"),
        ("وصول تعزيزات من اللواء الثالث الى منطقة العمليات", "military_movement"),
        ("تقدم القوات البرية باتجاه المناطق المحررة", "military_movement"),
        ("سحب وحدات عسكرية من الخطوط الامامية", "military_movement"),

        # equipment_sighting
        ("رصد طائرات مسيرة تحلق فوق المنطقة الصناعية", "equipment_sighting"),
        ("وصول شحنة اسلحة جديدة الى الميناء", "equipment_sighting"),
        ("مدرعات وآليات ثقيلة شوهدت في الطريق الرئيسي", "equipment_sighting"),
        ("صواريخ باليستية جديدة تم نشرها في مواقع متقدمة", "equipment_sighting"),
        ("طائرات حربية تحلق على ارتفاع منخفض فوق المدينة", "equipment_sighting"),
        ("رصد منظومة دفاع جوي جديدة في المنطقة", "equipment_sighting"),
        ("سفن حربية ترسو في الميناء منذ صباح اليوم", "equipment_sighting"),
        ("دبابات من طراز حديث شوهدت قرب الحدود", "equipment_sighting"),
        ("منصات اطلاق صواريخ متحركة في المنطقة الشرقية", "equipment_sighting"),
        ("طائرات نقل عسكري تهبط في القاعدة الجوية", "equipment_sighting"),

        # conflict_escalation
        ("تصعيد خطير في المنطقة بعد سلسلة غارات جوية متواصلة", "conflict_escalation"),
        ("قصف مدفعي عنيف يستهدف احياء سكنية منذ الفجر", "conflict_escalation"),
        ("اشتباكات متقطعة على خطوط التماس في عدة جبهات", "conflict_escalation"),
        ("غارات جوية مكثفة تستهدف مواقع في العاصمة", "conflict_escalation"),
        ("انهيار وقف اطلاق النار بعد خروقات متبادلة", "conflict_escalation"),
        ("هجوم صاروخي يستهدف قاعدة عسكرية رئيسية", "conflict_escalation"),
        ("معارك ضارية تدور في محيط المدينة القديمة", "conflict_escalation"),
        ("تبادل للقصف المدفعي على طول خط المواجهة", "conflict_escalation"),
        ("عمليات قنص متبادلة في المنطقة المحايدة", "conflict_escalation"),
        ("تفجير عبوة ناسفة استهدفت دورية عسكرية", "conflict_escalation"),

        # casualty_report
        ("سقوط عدد من الشهداء والجرحى جراء القصف", "casualty_report"),
        ("مقتل خمسة عناصر في كمين مسلح على الطريق", "casualty_report"),
        ("اصابة عشرة مدنيين بينهم اطفال في الغارة الاخيرة", "casualty_report"),
        ("ارتفاع حصيلة الضحايا الى عشرين قتيلا وثلاثين جريحا", "casualty_report"),
        ("استشهاد قائد عسكري بارز في عملية اغتيال", "casualty_report"),
        ("نقل الجرحى الى المستشفى الميداني بعد القصف", "casualty_report"),
        ("مقتل واصابة العشرات في تفجير استهدف سوقا شعبيا", "casualty_report"),
        ("تشييع جنازة شهداء المعركة في موكب مهيب", "casualty_report"),
        ("الصليب الاحمر يعلن مقتل مدنيين في القصف الاخير", "casualty_report"),
        ("حصيلة اولية: سبعة قتلى من بينهم امراة وطفلان", "casualty_report"),

        # political_statement
        ("وزير الخارجية يدعو لحل سياسي شامل للازمة", "political_statement"),
        ("بيان رسمي يدين الاعتداء ويطالب بتحقيق دولي", "political_statement"),
        ("مجلس الامن يعقد جلسة طارئة لبحث التطورات", "political_statement"),
        ("الرئيس يؤكد ان الحوار هو السبيل الوحيد للسلام", "political_statement"),
        ("المبعوث الاممي يلتقي اطراف النزاع لبحث وقف النار", "political_statement"),
        ("الحكومة ترفض شروط المعارضة وتصفها بغير الواقعية", "political_statement"),
        ("قمة اقليمية لبحث الازمة الامنية في المنطقة", "political_statement"),
        ("تصريحات نارية من الطرفين تهدد مسار المفاوضات", "political_statement"),
        ("توقيع اتفاق اطاري لوقف الاعمال العدائية", "political_statement"),
        ("دعوة دولية للتهدئة واحترام القانون الانساني الدولي", "political_statement"),

        # irrelevant
        ("الطقس اليوم مشمس مع ارتفاع في درجات الحرارة", "irrelevant"),
        ("نتائج مباريات الدوري المحلي لكرة القدم", "irrelevant"),
        ("وصفة جديدة لتحضير الكبسة السعودية", "irrelevant"),
        ("عروض تخفيضات نهاية الموسم في المول الكبير", "irrelevant"),
        ("تهنئة بمناسبة عيد الفطر المبارك", "irrelevant"),
        ("فتح باب التسجيل للفصل الدراسي الجديد", "irrelevant"),
        ("ازدحام مروري كبير على الطريق السريع", "irrelevant"),
        ("افتتاح مطعم جديد في وسط المدينة", "irrelevant"),
        ("نصائح صحية للوقاية من الحرارة المرتفعة", "irrelevant"),
        ("مسلسل رمضاني جديد يحقق نسب مشاهدة عالية", "irrelevant"),
    ]

    df = pd.DataFrame(samples, columns=["text", "label"])

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")

    logger.info(f"Generated {len(df)} synthetic training samples at {output_path}")
    return df


if __name__ == "__main__":
    # Generate synthetic data for immediate training
    generate_synthetic_training_data()
