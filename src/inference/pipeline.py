"""
Unified Inference Pipeline
Combines Arabic OSINT classification + SAR change detection into alerts.
"""

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml
from loguru import logger


class Alert:
    """Single intelligence alert."""

    SEVERITY_LEVELS = {
        "military_movement": "HIGH",
        "equipment_sighting": "HIGH",
        "conflict_escalation": "CRITICAL",
        "casualty_report": "MEDIUM",
        "political_statement": "LOW",
        "irrelevant": "NONE",
    }

    def __init__(self, source, category, confidence, text, timestamp=None,
                 location=None, metadata=None):
        self.id = f"ALERT-{datetime.now().strftime('%Y%m%d%H%M%S')}-{id(self) % 10000:04d}"
        self.source = source  # "osint" or "sar"
        self.category = category
        self.confidence = confidence
        self.severity = self.SEVERITY_LEVELS.get(category, "UNKNOWN")
        self.text = text
        self.timestamp = timestamp or datetime.now().isoformat()
        self.location = location  # {"lat": ..., "lon": ..., "name": ...}
        self.metadata = metadata or {}

    def to_dict(self):
        return {
            "id": self.id,
            "source": self.source,
            "category": self.category,
            "confidence": self.confidence,
            "severity": self.severity,
            "text": self.text,
            "timestamp": self.timestamp,
            "location": self.location,
            "metadata": self.metadata,
        }

    def __repr__(self):
        return f"Alert({self.severity} | {self.category} | {self.confidence:.0%})"


class IntelligencePipeline:
    """Main pipeline combining all intelligence sources."""

    def __init__(self, config_path="configs/config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        self.threshold = self.config["inference"]["confidence_threshold"]
        self.alert_threshold = self.config["inference"]["alert_threshold"]
        self.alerts = []
        self.arabic_classifier = None
        self.sar_detector = None

    def load_models(self):
        """Load trained models."""
        # Arabic classifier
        arabic_model_path = Path("models/arabic_classifier/best_model")
        if arabic_model_path.exists():
            from src.training.arabic_classifier import ArabicMilitaryClassifier
            self.arabic_classifier = ArabicMilitaryClassifier.load_trained(str(arabic_model_path))
            logger.info("Arabic classifier loaded")
        else:
            logger.warning("Arabic classifier not found. Run training first.")

        # SAR detector
        sar_model_path = Path("models/sar_detector/best_model.pt")
        if sar_model_path.exists():
            from src.training.sar_change_detector import SARChangeTrainer
            trainer = SARChangeTrainer()
            trainer.setup_model()
            import torch
            trainer.model.load_state_dict(torch.load(sar_model_path, weights_only=True))
            self.sar_detector = trainer
            logger.info("SAR detector loaded")
        else:
            logger.warning("SAR detector not found. Run training first.")

    def process_text(self, texts, channel="unknown"):
        """Process Arabic text through the classifier."""
        if self.arabic_classifier is None:
            logger.error("Arabic classifier not loaded")
            return []

        predictions = self.arabic_classifier.predict(texts)
        new_alerts = []

        for pred in predictions:
            if pred["label"] == "irrelevant":
                continue
            if pred["confidence"] < self.threshold:
                continue

            alert = Alert(
                source="osint",
                category=pred["label"],
                confidence=pred["confidence"],
                text=pred["text"],
                metadata={"channel": channel, "all_scores": pred["all_scores"]},
            )
            new_alerts.append(alert)
            self.alerts.append(alert)

        logger.info(f"Generated {len(new_alerts)} alerts from {len(texts)} texts")
        return new_alerts

    def process_sar_pair(self, before_path, after_path, location=None):
        """Process a SAR image pair through change detector."""
        if self.sar_detector is None:
            logger.error("SAR detector not loaded")
            return None

        pred_mask, change_summary = self.sar_detector.predict(before_path, after_path)

        # Generate alerts for significant changes
        new_alerts = []
        for change_type, percentage in change_summary.items():
            if change_type == "no_change":
                continue
            if percentage < 1.0:  # less than 1% changed
                continue

            alert = Alert(
                source="sar",
                category=change_type,
                confidence=min(percentage / 10, 1.0),
                text=f"SAR detected {change_type}: {percentage:.1f}% of area changed",
                location=location,
                metadata={"change_summary": change_summary},
            )
            new_alerts.append(alert)
            self.alerts.append(alert)

        return pred_mask, change_summary, new_alerts

    def get_alerts(self, severity=None, source=None, limit=100):
        """Get filtered alerts."""
        filtered = self.alerts

        if severity:
            filtered = [a for a in filtered if a.severity == severity]
        if source:
            filtered = [a for a in filtered if a.source == source]

        # Sort by timestamp (newest first)
        filtered.sort(key=lambda a: a.timestamp, reverse=True)
        return filtered[:limit]

    def get_alert_summary(self):
        """Get summary statistics."""
        if not self.alerts:
            return {"total": 0, "by_severity": {}, "by_category": {}, "by_source": {}}

        df = pd.DataFrame([a.to_dict() for a in self.alerts])
        return {
            "total": len(self.alerts),
            "by_severity": df["severity"].value_counts().to_dict(),
            "by_category": df["category"].value_counts().to_dict(),
            "by_source": df["source"].value_counts().to_dict(),
        }

    def export_alerts(self, output_path="data/processed/alerts.json"):
        """Export all alerts to JSON."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        data = [a.to_dict() for a in self.alerts]
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        logger.info(f"Exported {len(data)} alerts to {output_path}")


# Demo data for UI testing without trained models
def generate_demo_alerts():
    """Generate realistic demo alerts for dashboard testing."""
    demo_alerts = [
        Alert(
            source="osint", category="military_movement", confidence=0.94,
            text="رصد تحركات عسكرية كبيرة على الحدود الشمالية مع تعزيزات قادمة من الجنوب",
            location={"lat": 16.05, "lon": 43.15, "name": "Marib Region"},
            timestamp="2026-03-24T08:30:00",
        ),
        Alert(
            source="osint", category="equipment_sighting", confidence=0.88,
            text="طائرات مسيرة جديدة شوهدت تحلق فوق المنطقة الصناعية قرب الميناء",
            location={"lat": 12.80, "lon": 45.03, "name": "Aden Port"},
            timestamp="2026-03-24T07:15:00",
        ),
        Alert(
            source="osint", category="conflict_escalation", confidence=0.91,
            text="قصف مدفعي عنيف يستهدف مواقع متعددة منذ ساعات الفجر الاولى",
            location={"lat": 15.35, "lon": 44.21, "name": "Taiz Front"},
            timestamp="2026-03-24T05:45:00",
        ),
        Alert(
            source="sar", category="new_construction", confidence=0.85,
            text="SAR detected new_construction: 12.3% of area changed",
            location={"lat": 15.95, "lon": 43.85, "name": "Border Zone Alpha"},
            timestamp="2026-03-24T04:00:00",
        ),
        Alert(
            source="sar", category="vehicle_activity", confidence=0.79,
            text="SAR detected vehicle_activity: 8.7% of area changed",
            location={"lat": 24.45, "lon": 54.65, "name": "Eastern Sector"},
            timestamp="2026-03-24T03:30:00",
        ),
        Alert(
            source="osint", category="casualty_report", confidence=0.87,
            text="سقوط عدد من الشهداء والجرحى جراء الغارات الجوية على المنطقة السكنية",
            location={"lat": 13.58, "lon": 44.02, "name": "Taiz City"},
            timestamp="2026-03-24T02:00:00",
        ),
        Alert(
            source="osint", category="military_movement", confidence=0.82,
            text="رتل عسكري كبير يتجه شمالا عبر الطريق الساحلي الرئيسي",
            location={"lat": 14.80, "lon": 42.95, "name": "Coastal Highway"},
            timestamp="2026-03-23T22:00:00",
        ),
        Alert(
            source="sar", category="fortification", confidence=0.76,
            text="SAR detected fortification: 5.2% of area changed — possible defensive positions",
            location={"lat": 16.20, "lon": 43.50, "name": "Northern Ridgeline"},
            timestamp="2026-03-23T20:00:00",
        ),
        Alert(
            source="osint", category="political_statement", confidence=0.90,
            text="المبعوث الاممي يدعو جميع الاطراف الى وقف فوري لاطلاق النار",
            location={"lat": 15.37, "lon": 44.19, "name": "Sanaa"},
            timestamp="2026-03-23T18:00:00",
        ),
        Alert(
            source="osint", category="equipment_sighting", confidence=0.86,
            text="وصول صواريخ باليستية جديدة الى مواقع متقدمة حسب مصادر ميدانية",
            location={"lat": 15.50, "lon": 43.60, "name": "Western Front"},
            timestamp="2026-03-23T16:00:00",
        ),
    ]
    return demo_alerts
