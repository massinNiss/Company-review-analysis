"""Model loading, single-review explainable inference, and batch reputation aggregation."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from preprocess import clean_text, detect_script  # noqa: E402

MODEL_PATH = ROOT_DIR / "models" / "model.joblib"
REPORT_PATH = ROOT_DIR / "models" / "evaluation_report.json"
DEFAULT_CONFIDENCE_THRESHOLD = 0.65
LOW_SAMPLE_WARNING_THRESHOLD = 30


class SentimentService:
    """Thread-safe wrapper around the exported TF-IDF + Logistic Regression pipeline."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        report_path: Path = REPORT_PATH,
    ) -> None:
        self.model_path = Path(model_path)
        self.report_path = Path(report_path)
        self.pipeline = joblib.load(self.model_path)
        self.tfidf = self.pipeline.named_steps["tfidf"]
        self.clf = self.pipeline.named_steps["clf"]
        self.feature_names = self.tfidf.get_feature_names_out()
        self.coefs = self.clf.coef_[0]
        self.report: dict[str, Any] = {}
        if self.report_path.exists():
            with open(self.report_path, "r", encoding="utf-8") as f:
                self.report = json.load(f)

    def _explain_row(self, raw_text: str, top_k: int = 8) -> list[dict[str, Any]]:
        """Return top positive/negative tokens contributing to this review's prediction."""
        vec = self.tfidf.transform([raw_text])
        if vec.nnz == 0:
            return []
        idx = vec.indices
        vals = vec.data
        contribs = vals * self.coefs[idx]
        order = np.argsort(np.abs(contribs))[::-1][:top_k]
        tokens = []
        for pos in order:
            weight = float(contribs[pos])
            if abs(weight) < 1e-4:
                continue
            tokens.append({
                "token": str(self.feature_names[idx[pos]]),
                "contribution": round(weight, 4),
                "direction": "positive" if weight > 0 else "negative",
            })
        return tokens

    def predict_one(
        self,
        text: str,
        threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ) -> dict[str, Any]:
        """Predict polarity, confidence, script, and influential tokens for one review."""
        raw = str(text or "").strip()
        if not raw:
            raise ValueError("Review text must not be empty.")

        proba = self.pipeline.predict_proba([raw])[0]
        classes = list(self.clf.classes_)
        neg_idx = classes.index(-1)
        pos_idx = classes.index(1)

        prob_neg = float(proba[neg_idx])
        prob_pos = float(proba[pos_idx])
        polarity = 1 if prob_pos >= prob_neg else -1
        confidence = max(prob_pos, prob_neg)

        return {
            "text": raw,
            "clean_text": clean_text(raw),
            "script": detect_script(raw),
            "polarity": polarity,
            "label": "Positif" if polarity == 1 else "Négatif",
            "confidence": round(confidence, 4),
            "prob_positive": round(prob_pos, 4),
            "prob_negative": round(prob_neg, 4),
            "needs_review": bool(confidence < threshold),
            "threshold": threshold,
            "influential_tokens": self._explain_row(raw, top_k=10),
        }

    def predict_batch(
        self,
        df: pd.DataFrame,
        text_col: Optional[str] = None,
        company_col: Optional[str] = None,
        threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ) -> dict[str, Any]:
        """Run vectorized batch prediction and compute company reputation aggregates."""
        if df.empty:
            raise ValueError("Uploaded CSV contains no rows.")

        # Auto-detect text column if not explicitly specified
        cols_lower = {c.lower().strip(): c for c in df.columns}
        if text_col is None:
            for candidate in ("text", "review", "review_description", "comment", "avis"):
                if candidate in cols_lower:
                    text_col = cols_lower[candidate]
                    break
        if text_col is None or text_col not in df.columns:
            raise ValueError(
                f"CSV must contain a text column ('text', 'review', 'review_description', or 'avis'). Found: {list(df.columns)}"
            )

        if company_col is None:
            for candidate in ("company", "company_name", "entreprise", "brand"):
                if candidate in cols_lower:
                    company_col = cols_lower[candidate]
                    break

        work = df.copy()
        work[text_col] = work[text_col].fillna("").astype(str).str.strip()
        work = work[work[text_col] != ""].reset_index(drop=True)
        if work.empty:
            raise ValueError("All rows in the text column are empty.")

        probs = self.pipeline.predict_proba(work[text_col].tolist())
        classes = list(self.clf.classes_)
        pos_idx = classes.index(1)
        neg_idx = classes.index(-1)

        prob_pos = probs[:, pos_idx]
        prob_neg = probs[:, neg_idx]
        polarity = np.where(prob_pos >= prob_neg, 1, -1)
        confidence = np.maximum(prob_pos, prob_neg)
        needs_review = confidence < threshold

        work["predicted_polarity"] = polarity
        work["predicted_label"] = np.where(polarity == 1, "Positif", "Négatif")
        work["confidence"] = np.round(confidence, 4)
        work["prob_positive"] = np.round(prob_pos, 4)
        work["needs_review"] = needs_review
        work["script"] = work[text_col].map(detect_script)

        total = int(len(work))
        pos_count = int((polarity == 1).sum())
        neg_count = int((polarity == -1).sum())
        reputation_score = round(float(polarity.mean()), 4)
        avg_confidence = round(float(confidence.mean()), 4)
        needs_review_count = int(needs_review.sum())

        company_ranking = []
        if company_col and company_col in work.columns:
            work[company_col] = work[company_col].fillna("Inconnu").astype(str).str.strip()
            for comp, grp in work.groupby(company_col):
                n_comp = int(len(grp))
                c_pos = int((grp["predicted_polarity"] == 1).sum())
                c_neg = int((grp["predicted_polarity"] == -1).sum())
                c_score = round(float(grp["predicted_polarity"].mean()), 4)
                company_ranking.append({
                    "company": comp,
                    "total_reviews": n_comp,
                    "reputation_score": c_score,
                    "positive_count": c_pos,
                    "negative_count": c_neg,
                    "positive_pct": round(c_pos / n_comp * 100.0, 1),
                    "avg_confidence": round(float(grp["confidence"].mean()), 4),
                    "needs_review_count": int(grp["needs_review"].sum()),
                    "low_sample_warning": n_comp < LOW_SAMPLE_WARNING_THRESHOLD,
                })
            company_ranking.sort(key=lambda x: x["reputation_score"], reverse=True)

        records = []
        for idx_row, row in work.iterrows():
            records.append({
                "index": int(idx_row),
                "company": str(row[company_col]) if company_col and company_col in work.columns else None,
                "text": row[text_col],
                "script": row["script"],
                "polarity": int(row["predicted_polarity"]),
                "label": row["predicted_label"],
                "confidence": float(row["confidence"]),
                "needs_review": bool(row["needs_review"]),
            })

        return {
            "summary": {
                "total_reviews": total,
                "reputation_score": reputation_score,
                "positive_count": pos_count,
                "negative_count": neg_count,
                "positive_pct": round(pos_count / total * 100.0, 1),
                "negative_pct": round(neg_count / total * 100.0, 1),
                "avg_confidence": avg_confidence,
                "needs_review_count": needs_review_count,
                "threshold": threshold,
                "low_sample_warning": total < LOW_SAMPLE_WARNING_THRESHOLD,
                "low_sample_threshold": LOW_SAMPLE_WARNING_THRESHOLD,
                "has_company_column": bool(company_col and company_col in work.columns),
            },
            "company_ranking": company_ranking,
            "predictions": records,
        }
