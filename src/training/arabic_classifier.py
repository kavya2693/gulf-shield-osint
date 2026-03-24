"""
Arabic Military Post Classifier — LoRA Fine-tuning Pipeline
Fine-tunes CAMeLBERT on Arabic military text classification.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from datasets import Dataset
from loguru import logger
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)


class ArabicMilitaryClassifier:
    """LoRA fine-tuned CAMeLBERT for Arabic military post classification."""

    LABEL_MAP = {
        "military_movement": 0,
        "equipment_sighting": 1,
        "conflict_escalation": 2,
        "casualty_report": 3,
        "political_statement": 4,
        "irrelevant": 5,
    }
    ID_TO_LABEL = {v: k for k, v in LABEL_MAP.items()}

    def __init__(self, config_path="configs/config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        model_cfg = self.config["arabic_model"]
        self.base_model_name = model_cfg["base_model"]
        self.training_cfg = model_cfg["training"]
        self.num_labels = model_cfg["num_labels"]

        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        logger.info(f"Using device: {self.device}")

        self.tokenizer = None
        self.model = None

    def load_data(self, data_path):
        """Load labeled CSV data."""
        df = pd.read_csv(data_path)
        df = df.dropna(subset=["text", "label"])
        df["label_id"] = df["label"].map(self.LABEL_MAP)
        df = df.dropna(subset=["label_id"])
        df["label_id"] = df["label_id"].astype(int)

        logger.info(f"Loaded {len(df)} labeled samples")
        logger.info(f"Label distribution:\n{df['label'].value_counts()}")
        return df

    def prepare_datasets(self, df):
        """Split into train/eval and create HuggingFace datasets."""
        train_df, eval_df = train_test_split(
            df,
            test_size=self.training_cfg["eval_split"],
            stratify=df["label"],
            random_state=42,
        )

        train_dataset = Dataset.from_pandas(train_df[["text", "label_id"]].reset_index(drop=True))
        eval_dataset = Dataset.from_pandas(eval_df[["text", "label_id"]].reset_index(drop=True))

        def tokenize(batch):
            return self.tokenizer(
                batch["text"],
                padding="max_length",
                truncation=True,
                max_length=self.training_cfg["max_length"],
            )

        train_dataset = train_dataset.map(tokenize, batched=True)
        eval_dataset = eval_dataset.map(tokenize, batched=True)

        train_dataset = train_dataset.rename_column("label_id", "labels")
        eval_dataset = eval_dataset.rename_column("label_id", "labels")

        train_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
        eval_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

        logger.info(f"Train: {len(train_dataset)}, Eval: {len(eval_dataset)}")
        return train_dataset, eval_dataset

    def setup_model(self):
        """Load base model and apply LoRA."""
        logger.info(f"Loading base model: {self.base_model_name}")

        self.tokenizer = AutoTokenizer.from_pretrained(self.base_model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.base_model_name,
            num_labels=self.num_labels,
            id2label=self.ID_TO_LABEL,
            label2id=self.LABEL_MAP,
        )

        # Apply LoRA
        lora_config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=self.training_cfg["lora_r"],
            lora_alpha=self.training_cfg["lora_alpha"],
            lora_dropout=self.training_cfg["lora_dropout"],
            target_modules=["query", "value"],  # attention layers
        )
        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()

        return self.model

    def compute_metrics(self, eval_pred):
        """Compute F1 score for evaluation."""
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        f1 = f1_score(labels, predictions, average="weighted")
        return {"f1": f1}

    def train(self, train_dataset, eval_dataset, output_dir="models/arabic_classifier"):
        """Run training."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        training_args = TrainingArguments(
            output_dir=str(output_dir / "checkpoints"),
            num_train_epochs=self.training_cfg["epochs"],
            per_device_train_batch_size=self.training_cfg["batch_size"],
            per_device_eval_batch_size=self.training_cfg["batch_size"],
            learning_rate=self.training_cfg["learning_rate"],
            weight_decay=self.training_cfg["weight_decay"],
            warmup_ratio=self.training_cfg["warmup_ratio"],
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            greater_is_better=True,
            logging_steps=10,
            fp16=self.device == "cuda",
            report_to="none",
            save_total_limit=3,
        )

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            compute_metrics=self.compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
        )

        logger.info("Starting training...")
        trainer.train()

        # Save best model
        best_path = output_dir / "best_model"
        trainer.save_model(str(best_path))
        self.tokenizer.save_pretrained(str(best_path))
        logger.info(f"Best model saved to {best_path}")

        # Evaluate
        results = trainer.evaluate()
        logger.info(f"Eval results: {results}")

        return trainer, results

    def predict(self, texts):
        """Predict labels for a list of texts."""
        if isinstance(texts, str):
            texts = [texts]

        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.training_cfg["max_length"],
            return_tensors="pt",
        ).to(self.device)

        self.model.eval()
        with torch.no_grad():
            outputs = self.model(**inputs)

        probs = torch.softmax(outputs.logits, dim=-1)
        predictions = torch.argmax(probs, dim=-1)

        results = []
        for i, (pred, prob) in enumerate(zip(predictions, probs)):
            label = self.ID_TO_LABEL[pred.item()]
            confidence = prob[pred].item()
            results.append({
                "text": texts[i][:100] + "..." if len(texts[i]) > 100 else texts[i],
                "label": label,
                "confidence": round(confidence, 4),
                "all_scores": {
                    self.ID_TO_LABEL[j]: round(p.item(), 4)
                    for j, p in enumerate(prob)
                },
            })

        return results

    @classmethod
    def load_trained(cls, model_path="models/arabic_classifier/best_model", config_path="configs/config.yaml"):
        """Load a trained model for inference."""
        instance = cls(config_path=config_path)
        instance.tokenizer = AutoTokenizer.from_pretrained(model_path)
        instance.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        instance.model.to(instance.device)
        instance.model.eval()
        logger.info(f"Loaded trained model from {model_path}")
        return instance


def main():
    """Full training pipeline."""
    classifier = ArabicMilitaryClassifier()

    # Load data (use synthetic for bootstrapping)
    data_path = "data/labeled/synthetic_train.csv"
    if not Path(data_path).exists():
        from src.preprocessing.arabic_preprocessor import generate_synthetic_training_data
        generate_synthetic_training_data(data_path)

    df = classifier.load_data(data_path)
    classifier.setup_model()
    train_ds, eval_ds = classifier.prepare_datasets(df)
    trainer, results = classifier.train(train_ds, eval_ds)

    # Test prediction
    test_texts = [
        "قوات التحالف تتقدم نحو مواقع جديدة في الجنوب",
        "الطقس مشمس اليوم في الرياض",
    ]
    predictions = classifier.predict(test_texts)
    for p in predictions:
        logger.info(f"  {p['label']} ({p['confidence']:.2%}): {p['text']}")


if __name__ == "__main__":
    main()
