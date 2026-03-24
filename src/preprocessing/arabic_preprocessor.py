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

    Creates ~300 example Arabic military posts for each category
    so you can start training immediately while collecting real data.
    """
    samples = [
        # ── military_movement (50 samples) ──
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
        ("الفرقة السابعة تنتقل الى مواقع جديدة شرق المدينة", "military_movement"),
        ("تحركات ليلية للقوات الخاصة قرب الحدود الجنوبية", "military_movement"),
        ("انسحاب تكتيكي للقوات من المحور الشمالي الشرقي", "military_movement"),
        ("نقل كتيبة مشاة كاملة الى خط المواجهة الامامي", "military_movement"),
        ("ارسال فرق استطلاع متقدمة لتأمين المحاور الرئيسية", "military_movement"),
        ("تغيير مفاجئ في مواقع الانتشار العسكري بالمنطقة", "military_movement"),
        ("القوات البحرية تعيد تموضعها في مضيق باب المندب", "military_movement"),
        ("وحدات الحرس الجمهوري تتحرك نحو العاصمة", "military_movement"),
        ("حركة مكثفة للشاحنات العسكرية على الطريق الدولي", "military_movement"),
        ("تجميع قوات من عدة الوية في منطقة التجمع الرئيسية", "military_movement"),
        ("دوريات عسكرية مكثفة في الاحياء الشرقية للمدينة", "military_movement"),
        ("القوات الجوية تنقل وحدات مظلية الى قاعدة متقدمة", "military_movement"),
        ("كتائب الدعم السريع تتمركز على تقاطع الطرق الحيوي", "military_movement"),
        ("رصد قوافل عسكرية تتحرك ليلا باتجاه الشمال", "military_movement"),
        ("قوات حفظ السلام تعيد انتشارها على خط وقف النار", "military_movement"),
        ("فتح محاور جديدة للتقدم العسكري في الريف الغربي", "military_movement"),
        ("نشر وحدات هندسة عسكرية لتأمين الجسور والمعابر", "military_movement"),
        ("قوات التدخل السريع تصل الى نقاط التماس", "military_movement"),
        ("تحريك احتياطي استراتيجي نحو الجبهة الشرقية", "military_movement"),
        ("استكمال عملية اعادة الانتشار في القطاع الجنوبي", "military_movement"),
        ("القيادة العسكرية تأمر بتحريك القوات نحو الحدود", "military_movement"),
        ("وصول تعزيزات بحرية الى ميناء عدن صباح اليوم", "military_movement"),
        ("الجيش يبدأ عملية تمشيط واسعة في المناطق الجبلية", "military_movement"),
        ("تحرك لواء مدرع كامل نحو خطوط المواجهة الامامية", "military_movement"),
        ("وحدات المغاوير تتقدم في محور الساحل الغربي", "military_movement"),
        ("حشد قوات كبيرة في معسكر التدريب قبل العملية", "military_movement"),
        ("فرق الهندسة العسكرية تفتح طرق امداد جديدة", "military_movement"),
        ("استقدام وحدات اضافية من المنطقة العسكرية الثانية", "military_movement"),
        ("تحركات عسكرية مريبة رصدت بالقرب من المنشآت النفطية", "military_movement"),
        ("قوات الامن تنتشر بكثافة في محيط القصر الرئاسي", "military_movement"),
        ("كتيبة صواريخ تغير مواقعها بشكل مفاجئ", "military_movement"),
        ("الجيش ينشر حواجز تفتيش جديدة على المداخل الرئيسية", "military_movement"),
        ("وصول سفينة انزال محملة بالعتاد الى الساحل", "military_movement"),
        ("قوات خاصة تنفذ عملية انزال جوي خلف خطوط العدو", "military_movement"),
        ("تراجع القوات المدافعة الى مواقع بديلة محصنة", "military_movement"),
        ("الحرس الوطني يرسل كتائب اضافية لتعزيز الدفاعات", "military_movement"),
        ("بدء عملية اخلاء للمواقع العسكرية المتقدمة", "military_movement"),
        ("قوات المارينز تنزل على الشاطئ في عملية برمائية", "military_movement"),
        ("تحريك بطاريات دفاع جوي الى مواقع جديدة", "military_movement"),
        ("الجيش يكمل تطويق المدينة من ثلاثة محاور", "military_movement"),

        # ── equipment_sighting (50 samples) ──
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
        ("رصد رادارات مراقبة جديدة على قمم الجبال", "equipment_sighting"),
        ("شاحنات محملة بصناديق ذخيرة تدخل القاعدة العسكرية", "equipment_sighting"),
        ("مروحيات هجومية من طراز اباتشي شوهدت في المنطقة", "equipment_sighting"),
        ("نشر منظومة صواريخ ارض جو متطورة في المطار", "equipment_sighting"),
        ("غواصة عسكرية رصدت قبالة الساحل الشرقي", "equipment_sighting"),
        ("ناقلات جند مدرعة جديدة تصل الى الوحدات الميدانية", "equipment_sighting"),
        ("طائرة استطلاع بدون طيار تحلق فوق المنطقة الحدودية", "equipment_sighting"),
        ("رصد منظومة حرب الكترونية متقدمة في المنطقة", "equipment_sighting"),
        ("سفينة شحن عسكري تفرغ حمولتها في ميناء الحديدة", "equipment_sighting"),
        ("مدافع هاوتزر ثقيلة نصبت على التلال المحيطة بالمدينة", "equipment_sighting"),
        ("طائرات اف خمسة عشر شوهدت تحلق في المجال الجوي", "equipment_sighting"),
        ("عربات مدرعة مزودة بصواريخ مضادة للدروع في الموقع", "equipment_sighting"),
        ("رصد طائرة تجسس تحلق على ارتفاع عال فوق المنطقة", "equipment_sighting"),
        ("وصول دفعة جديدة من الصواريخ المضادة للطائرات", "equipment_sighting"),
        ("نصب كاميرات مراقبة حرارية على طول خط الحدود", "equipment_sighting"),
        ("شوهدت الات حفر عسكرية تعمل في بناء تحصينات", "equipment_sighting"),
        ("رصد قوارب حربية سريعة تقوم بدوريات في المياه الاقليمية", "equipment_sighting"),
        ("نشر منظومات تشويش الكتروني حول القاعدة الجوية", "equipment_sighting"),
        ("دبابات تي اثنين وسبعين شوهدت في رتل متجه شمالا", "equipment_sighting"),
        ("طائرات شحن عسكري من طراز سي سبعة عشر تهبط", "equipment_sighting"),
        ("منصات اطلاق صواريخ كاتيوشا رصدت في مواقع محصنة", "equipment_sighting"),
        ("نشر زوارق انزال على الشاطئ استعدادا لعملية", "equipment_sighting"),
        ("صواريخ كروز رصدت في مستودعات قرب الحدود", "equipment_sighting"),
        ("عربات اسعاف عسكرية جديدة وصلت الى المستشفى الميداني", "equipment_sighting"),
        ("رادار بعيد المدى نصب على قمة جبل استراتيجي", "equipment_sighting"),
        ("اسلحة ثقيلة جديدة وزعت على الوحدات الميدانية", "equipment_sighting"),
        ("طائرات تزود بالوقود جوا شوهدت فوق المنطقة", "equipment_sighting"),
        ("مدرعات برادلي وصلت الى ميناء جبل علي", "equipment_sighting"),
        ("صواريخ مضادة للسفن نشرت على الساحل", "equipment_sighting"),
        ("رصد طائرات مسيرة انتحارية في مخازن الميليشيات", "equipment_sighting"),
        ("وصول شحنة اسلحة خفيفة ومتوسطة عبر المعبر الحدودي", "equipment_sighting"),
        ("سيارات مصفحة رباعية الدفع رصدت في القرى الحدودية", "equipment_sighting"),
        ("طائرات مروحية للنقل الثقيل تحمل معدات عسكرية", "equipment_sighting"),
        ("نشر بطاريات صواريخ باتريوت في مواقع دفاعية", "equipment_sighting"),
        ("رصد طائرة بدون طيار من طراز بيرقدار فوق المنطقة", "equipment_sighting"),
        ("منظومة القبة الحديدية المتنقلة وصلت الى الموقع", "equipment_sighting"),
        ("اسلحة مضادة للدبابات وزعت على المقاتلين", "equipment_sighting"),
        ("رصد اجهزة اتصال عسكرية متطورة في المنطقة", "equipment_sighting"),
        ("حاملة طائرات امريكية تعبر مضيق هرمز", "equipment_sighting"),
        ("نشر صواريخ سكود في مواقع اطلاق سرية", "equipment_sighting"),

        # ── conflict_escalation (50 samples) ──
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
        ("قصف صاروخي يستهدف المنطقة الخضراء في العاصمة", "conflict_escalation"),
        ("اشتباكات عنيفة بالاسلحة الثقيلة في ضواحي المدينة", "conflict_escalation"),
        ("غارات ليلية مكثفة تضرب مواقع التخزين والامداد", "conflict_escalation"),
        ("تصاعد حدة المواجهات على الجبهة الشمالية الغربية", "conflict_escalation"),
        ("الطيران الحربي يشن اعنف موجة غارات منذ بداية الحرب", "conflict_escalation"),
        ("هجمات متزامنة على عدة مواقع عسكرية في المحافظة", "conflict_escalation"),
        ("قصف بالبراميل المتفجرة يستهدف المناطق المأهولة", "conflict_escalation"),
        ("معارك شوارع ضارية في الاحياء الجنوبية للمدينة", "conflict_escalation"),
        ("تبادل اطلاق نار كثيف عبر خطوط التماس", "conflict_escalation"),
        ("هجوم مفاجئ يستهدف نقطة تفتيش عسكرية رئيسية", "conflict_escalation"),
        ("صواريخ باليستية تسقط على منطقة سكنية مكتظة", "conflict_escalation"),
        ("اشتباكات بين فصائل مسلحة تخلف دمارا واسعا", "conflict_escalation"),
        ("قصف جوي يدمر جسرا حيويا يربط بين المحافظتين", "conflict_escalation"),
        ("عملية انغماسية تستهدف مقر قيادة عسكري", "conflict_escalation"),
        ("تصعيد متبادل يهدد بانهيار اتفاق الهدنة", "conflict_escalation"),
        ("قصف عنيف يستهدف المستشفى الميداني الوحيد في المنطقة", "conflict_escalation"),
        ("اطلاق صواريخ على مطار دولي يؤدي الى توقف الملاحة", "conflict_escalation"),
        ("انفجارات عنيفة تهز المدينة مع ارتفاع اعمدة الدخان", "conflict_escalation"),
        ("هجوم بطائرات مسيرة مفخخة على منشأة نفطية", "conflict_escalation"),
        ("حصار عسكري محكم على المدينة يمنع دخول المساعدات", "conflict_escalation"),
        ("قذائف هاون تسقط على سوق شعبي مزدحم", "conflict_escalation"),
        ("عمليات تسلل واشتباك على خطوط الجبهة الامامية", "conflict_escalation"),
        ("كمين محكم يستهدف قافلة عسكرية على الطريق الرئيسي", "conflict_escalation"),
        ("اطلاق نار كثيف يستمر لساعات في وسط المدينة", "conflict_escalation"),
        ("قصف متبادل بالمدفعية الثقيلة يستمر طوال الليل", "conflict_escalation"),
        ("هجوم انتحاري يستهدف حاجز تفتيش للجيش", "conflict_escalation"),
        ("تصعيد عسكري غير مسبوق في محافظة الحديدة", "conflict_escalation"),
        ("ضربات صاروخية تستهدف مخازن اسلحة ووقود", "conflict_escalation"),
        ("اشتباكات عنيفة تندلع مجددا بعد هدوء نسبي", "conflict_escalation"),
        ("عملية عسكرية واسعة تبدأ فجر اليوم في الريف الشمالي", "conflict_escalation"),
        ("الطيران يقصف مواقع داخل الاحياء المدنية", "conflict_escalation"),
        ("تبادل لاطلاق الصواريخ عبر الحدود بين البلدين", "conflict_escalation"),
        ("هجوم واسع النطاق يستهدف المنطقة الصناعية", "conflict_escalation"),
        ("اعمال عنف تتصاعد في العاصمة مع سقوط قذائف", "conflict_escalation"),
        ("سقوط صاروخ على مبنى سكني يخلف دمارا هائلا", "conflict_escalation"),
        ("قوات المعارضة تشن هجوما معاكسا على عدة محاور", "conflict_escalation"),
        ("تكثيف الغارات الجوية مع اقتراب القوات البرية", "conflict_escalation"),
        ("انفجار سيارة مفخخة قرب مبنى حكومي", "conflict_escalation"),
        ("معارك طاحنة للسيطرة على تلة استراتيجية", "conflict_escalation"),
        ("قصف بالفوسفور الابيض يستهدف مناطق زراعية", "conflict_escalation"),

        # ── casualty_report (50 samples) ──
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
        ("سقوط ثلاثة عشر شهيدا في قصف استهدف حيا سكنيا", "casualty_report"),
        ("عائلة كاملة تحت الانقاض بعد غارة على منزلهم", "casualty_report"),
        ("اصابة ستة جنود في انفجار لغم ارضي على الطريق", "casualty_report"),
        ("مقتل مسعفين اثنين اثناء محاولتهم انقاذ الجرحى", "casualty_report"),
        ("ارتفاع عدد الضحايا المدنيين الى مئة وعشرين هذا الشهر", "casualty_report"),
        ("استشهاد طفل متأثرا بجراحه في المستشفى", "casualty_report"),
        ("اصابة صحفي بشظايا قذيفة اثناء تغطيته للمعارك", "casualty_report"),
        ("مقتل عنصرين من قوات حفظ السلام في كمين", "casualty_report"),
        ("انتشال جثث من تحت انقاض مبان مدمرة", "casualty_report"),
        ("الهلال الاحمر يعلن عجزه عن التعامل مع اعداد الجرحى", "casualty_report"),
        ("خسائر بشرية فادحة في صفوف الطرفين المتحاربين", "casualty_report"),
        ("مقتل مدنيين في انفجار بقايا ذخائر غير منفجرة", "casualty_report"),
        ("وفاة خمسة جرحى بسبب نقص الادوية في المستشفى", "casualty_report"),
        ("استشهاد عامل اغاثة دولي في منطقة النزاع", "casualty_report"),
        ("اصابات خطيرة بين المدنيين نتيجة القصف العشوائي", "casualty_report"),
        ("مقتل واصابة اكثر من خمسين شخصا في هجوم على مسجد", "casualty_report"),
        ("ارتفاع حصيلة ضحايا الغارة الجوية الى ثلاثين قتيلا", "casualty_report"),
        ("اصابة اطفال بحروق بالغة نتيجة استخدام اسلحة محرمة", "casualty_report"),
        ("سقوط ضحايا مدنيين في قصف استهدف مدرسة", "casualty_report"),
        ("مقتل ثلاثة عناصر امنية في هجوم على نقطة تفتيش", "casualty_report"),
        ("المستشفيات تعلن حالة طوارئ لاستقبال المصابين", "casualty_report"),
        ("جرحى في حالة حرجة ينقلون جوا الى مستشفيات خارج البلاد", "casualty_report"),
        ("مقتل قائد ميداني بارز خلال معارك الامس", "casualty_report"),
        ("سقوط ضحايا بين النازحين نتيجة قصف مخيم لاجئين", "casualty_report"),
        ("اعداد القتلى ترتفع مع استمرار عمليات البحث والانقاذ", "casualty_report"),
        ("وفاة طبيب متطوع متأثرا بجراحه في المستشفى الميداني", "casualty_report"),
        ("خسائر كبيرة في صفوف المليشيات المسلحة", "casualty_report"),
        ("اصابة عشرين شخصا بينهم نساء واطفال في قصف عشوائي", "casualty_report"),
        ("مقتل مراسل تلفزيوني اثناء تغطيته للاشتباكات", "casualty_report"),
        ("ارتفاع حصيلة الشهداء الى اربعين في مجزرة المدرسة", "casualty_report"),
        ("اصابة عمال اغاثة بجروح خطيرة اثناء توزيع المساعدات", "casualty_report"),
        ("مقتل واصابة العديد في قصف استهدف حفل زفاف", "casualty_report"),
        ("نقل المصابين بسيارات خاصة بسبب تدمير سيارات الاسعاف", "casualty_report"),
        ("استشهاد امرأة حامل وطفليها في غارة ليلية", "casualty_report"),
        ("حصيلة ثقيلة من الضحايا في صفوف قوات الحكومة", "casualty_report"),
        ("اصابات متفاوتة بين مدنيين نتيجة سقوط شظايا صاروخ", "casualty_report"),
        ("مقتل عنصر من الدفاع المدني خلال عمليات الاطفاء", "casualty_report"),
        ("ضحايا من بينهم اطفال في انفجار مخلفات حرب", "casualty_report"),
        ("مقتل ثمانية واصابة خمسة عشر في تفجير مزدوج", "casualty_report"),
        ("استشهاد مجموعة من المقاتلين في غارة استهدفت موقعهم", "casualty_report"),

        # ── political_statement (50 samples) ──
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
        ("الامين العام للامم المتحدة يعبر عن قلقه العميق", "political_statement"),
        ("السفير يستدعى للتشاور بعد تصاعد التوتر الدبلوماسي", "political_statement"),
        ("الجامعة العربية تدعو لاجتماع طارئ على مستوى وزراء الخارجية", "political_statement"),
        ("رئيس الوزراء يؤكد التزام حكومته بمسار التفاوض", "political_statement"),
        ("اعلان حالة الطوارئ في المحافظات الحدودية", "political_statement"),
        ("مجلس التعاون الخليجي يصدر بيانا مشتركا حول الازمة", "political_statement"),
        ("المعارضة تعلن رفضها لنتائج جولة المفاوضات الاخيرة", "political_statement"),
        ("زيارة دبلوماسية مفاجئة لوزير الدفاع الى العاصمة", "political_statement"),
        ("الاتحاد الاوروبي يفرض عقوبات جديدة على اطراف النزاع", "political_statement"),
        ("تشكيل لجنة تحقيق دولية في جرائم الحرب المرتكبة", "political_statement"),
        ("الرئيس يعلن مبادرة سلام جديدة من خمس نقاط", "political_statement"),
        ("وزارة الدفاع تصدر بيانا حول العمليات العسكرية الاخيرة", "political_statement"),
        ("مؤتمر صحفي للمتحدث باسم الحكومة حول التطورات الامنية", "political_statement"),
        ("دعوة لحوار وطني شامل يضم جميع الاطراف السياسية", "political_statement"),
        ("فرض حظر اسلحة دولي على الاطراف المتحاربة", "political_statement"),
        ("خطاب رئاسي يتوعد بالرد الحازم على الاعتداءات", "political_statement"),
        ("اتفاق على تمديد الهدنة لمدة شهرين اضافيين", "political_statement"),
        ("المحكمة الجنائية الدولية تفتح تحقيقا في النزاع", "political_statement"),
        ("وساطة عمانية لاحتواء التصعيد بين الاطراف المتنازعة", "political_statement"),
        ("البرلمان يصوت على تفويض استخدام القوة العسكرية", "political_statement"),
        ("بيان ثلاثي مشترك يطالب بوقف فوري لاطلاق النار", "political_statement"),
        ("مسؤول امني كبير يحذر من تداعيات استمرار النزاع", "political_statement"),
        ("وزراء الخارجية العرب يبحثون خطة سلام اقليمية", "political_statement"),
        ("الحكومة تعلن فتح ممرات انسانية لاجلاء المدنيين", "political_statement"),
        ("قرار اممي جديد يدعو الى حماية المدنيين في مناطق النزاع", "political_statement"),
        ("تعيين مبعوث خاص جديد لادارة ملف المفاوضات", "political_statement"),
        ("اتهامات متبادلة بين الحكومة والمعارضة بعرقلة السلام", "political_statement"),
        ("حكومة الوحدة الوطنية تعقد اول اجتماع لها في العاصمة", "political_statement"),
        ("الامم المتحدة تحذر من كارثة انسانية وشيكة في المنطقة", "political_statement"),
        ("رفض شعبي واسع لاتفاقية التطبيع مع الطرف المعادي", "political_statement"),
        ("مسؤول حكومي يعلن عن خطة لاعادة اعمار المناطق المتضررة", "political_statement"),
        ("اجتماع عاجل لمجلس الامن القومي لبحث التهديدات", "political_statement"),
        ("الخارجية تستنكر التدخل الاجنبي في الشؤون الداخلية", "political_statement"),
        ("رئيس المجلس الانتقالي يدعو الى انتخابات مبكرة", "political_statement"),
        ("تصريح ناري لوزير الدفاع يهدد بعملية عسكرية شاملة", "political_statement"),
        ("مفاوضات سرية تجري في عاصمة اوروبية حول الازمة", "political_statement"),
        ("الحكومة تطلب دعما عسكريا من حلفائها الاقليميين", "political_statement"),
        ("بيان مشترك يؤكد على ضرورة الحل السلمي للنزاع", "political_statement"),
        ("المجلس الاعلى للدولة يجمد عضوية نواب الحزب المعارض", "political_statement"),
        ("اتفاق مبدئي على تقاسم السلطة بين الفرقاء السياسيين", "political_statement"),

        # ── irrelevant (50 samples) ──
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
        ("سعر صرف الدولار يرتفع مقابل العملة المحلية", "irrelevant"),
        ("حفل زفاف كبير في فندق خمس نجوم", "irrelevant"),
        ("نتائج امتحانات الثانوية العامة تعلن غدا", "irrelevant"),
        ("مهرجان التسوق الكبير يبدأ الاسبوع المقبل", "irrelevant"),
        ("اطلاق تطبيق جديد للتوصيل في المدينة", "irrelevant"),
        ("دورة تدريبية مجانية في البرمجة للمبتدئين", "irrelevant"),
        ("حديقة حيوان جديدة تفتح ابوابها للزوار", "irrelevant"),
        ("ارتفاع اسعار المواد الغذائية في الاسواق المحلية", "irrelevant"),
        ("المنتخب الوطني يفوز في تصفيات كأس العالم", "irrelevant"),
        ("افتتاح معرض الكتاب الدولي في العاصمة", "irrelevant"),
        ("طبيب ينصح بشرب ثمانية اكواب ماء يوميا", "irrelevant"),
        ("تخفيضات كبيرة على الاجهزة الالكترونية في المتاجر", "irrelevant"),
        ("فيلم عربي جديد يحصد جوائز في مهرجان دولي", "irrelevant"),
        ("شركة اتصالات تطلق عرض انترنت جديد غير محدود", "irrelevant"),
        ("سباق ماراثون سنوي ينطلق في شوارع المدينة", "irrelevant"),
        ("وزارة التعليم تعلن موعد بداية العام الدراسي", "irrelevant"),
        ("مقهى جديد يقدم اجواء مميزة في الحي القديم", "irrelevant"),
        ("نصائح للسفر باقل التكاليف خلال فصل الصيف", "irrelevant"),
        ("معرض فني يضم اعمال فنانين محليين وعالميين", "irrelevant"),
        ("تطبيق جديد لتعلم اللغة الانجليزية مجانا", "irrelevant"),
        ("وصول شحنة فواكه استوائية طازجة الى السوق المركزي", "irrelevant"),
        ("مسابقة شعرية كبرى تنطلق في الشهر المقبل", "irrelevant"),
        ("حملة تنظيف الشواطئ تبدأ يوم السبت بمشاركة المتطوعين", "irrelevant"),
        ("مطار جديد يبدأ استقبال الرحلات الدولية", "irrelevant"),
        ("ارتفاع درجات الحرارة الى اربعين درجة مئوية", "irrelevant"),
        ("بنك محلي يطلق بطاقة ائتمان بمزايا حصرية", "irrelevant"),
        ("حفل موسيقي كبير في المدرج الروماني مساء اليوم", "irrelevant"),
        ("تدشين خط مترو جديد يربط وسط المدينة بالمطار", "irrelevant"),
        ("وزارة الصحة تطلق حملة تطعيم مجانية ضد الانفلونزا", "irrelevant"),
        ("مؤتمر تقني يناقش مستقبل الذكاء الاصطناعي", "irrelevant"),
        ("افتتاح مركز تجاري ضخم في الضاحية الشمالية", "irrelevant"),
        ("بطولة تنس الطاولة تنطلق في صالة الالعاب الرياضية", "irrelevant"),
        ("موسم حصاد الزيتون يبدأ في المناطق الريفية", "irrelevant"),
        ("جامعة محلية تعلن عن منح دراسية للطلاب المتفوقين", "irrelevant"),
        ("سوق الاسهم يغلق على ارتفاع طفيف في نهاية الاسبوع", "irrelevant"),
        ("حملة توعية حول مخاطر التدخين تنطلق في المدارس", "irrelevant"),
        ("افتتاح ملعب كرة قدم جديد بمواصفات عالمية", "irrelevant"),
        ("معرض سيارات يعرض احدث الموديلات لعام الفين", "irrelevant"),
        ("مسلسل تاريخي جديد يثير جدلا واسعا على منصات التواصل", "irrelevant"),
        ("تأجيل الامتحانات النهائية بسبب سوء الاحوال الجوية", "irrelevant"),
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
