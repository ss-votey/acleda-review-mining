from __future__ import annotations
from pathlib import Path
import pandas as pd

from src.config import load_config
from src.collect_google_play import GooglePlayCollector
from src.collect_app_store import AppStoreCollector
from src.etl_clean import clean_reviews
from src.lang_detect import detect_language
from src.sentiment import add_sentiment_columns
from src.painpoint_exports import export_pain_points
from src.painpoint_mapping import apply_painpoint_labels
from src.priority_scoring import compute_priority_table
from src.topic_modeling import search_best_k
from src.report_generator import save_basic_outputs


def main():
    PROJECT_ROOT = Path(__file__).resolve().parents[1]  # acleda-review-mining/
    cfg = load_config(str(PROJECT_ROOT / "config.yaml"))

    # ---- 1) COLLECT ----
    gp_collector = GooglePlayCollector(
        app_id=cfg.google_play["app_id"],
        start_date=cfg.dataset.start_date,
        end_date_exclusive=cfg.dataset.end_date_exclusive,
        batch_size=cfg.google_play["batch_size"],
        sleep_seconds=cfg.google_play["sleep_seconds"],
    )

    gp_df = gp_collector.fetch_all_locales(cfg.google_play["locales"])
    gp_raw_path = cfg.paths.raw_dir / "google_play_2025_raw.csv"
    gp_df.to_csv(gp_raw_path, index=False, encoding="utf-8-sig")

    app_df = pd.DataFrame()
    if int(cfg.app_store["app_id"]) > 0:
        as_collector = AppStoreCollector(
            app_id=int(cfg.app_store["app_id"]),
            country=cfg.app_store["country"],
            start_date=cfg.dataset.start_date,
            end_date_exclusive=cfg.dataset.end_date_exclusive,
            max_pages=cfg.app_store["max_pages"],
            sleep_seconds=cfg.app_store["sleep_seconds"],
        )
        app_df = as_collector.fetch()
        app_raw_path = cfg.paths.raw_dir / "app_store_2025_raw.csv"
        app_df.to_csv(app_raw_path, index=False, encoding="utf-8-sig")

    # ---- 2) MERGE + CLEAN ----
    merged = pd.concat([gp_df, app_df], ignore_index=True) if not app_df.empty else gp_df
    merged = clean_reviews(merged)

    # ---- 3) LANGUAGE DETECTION ----
    merged["lang"] = merged["review_text"].map(detect_language)

    # ---- 4) SENTIMENT ----
    merged = add_sentiment_columns(merged)

    # ---- 5) ADOPTION/RETENTION LABELING ----
    merged = apply_painpoint_labels(merged)

    # ---- 5.1) EXPORT PAIN POINT FILES ----
    pain_dir = cfg.paths.out_dir / "pain_points"
    export_pain_points(merged, pain_dir, sample_n=50)

    processed_path = cfg.paths.processed_dir / "reviews_2025_processed.csv"
    merged.to_csv(processed_path, index=False, encoding="utf-8-sig")

    # ---- 6) TOPIC MODELING (English only) ----
    en_df = merged[merged["lang"] == "en"].copy()
    topic_result = None
    if len(en_df) >= 50:
        topic_result = search_best_k(
            english_reviews=en_df,
            k_min=cfg.topic_modeling["k_min"],
            k_max=cfg.topic_modeling["k_max"],
            random_state=cfg.topic_modeling["random_state"],
            max_features=cfg.topic_modeling["max_features"],
            max_df=cfg.topic_modeling["max_df"],
            min_df=cfg.topic_modeling["min_df"],
        )

        topics_dir = cfg.paths.out_dir / "topics"
        topics_dir.mkdir(parents=True, exist_ok=True)

        # Save coherence scores
        pd.DataFrame(
            [{"k": k, "coherence": v} for k, v in topic_result.coherence_scores.items()]
        ).to_csv(topics_dir / "coherence_scores.csv", index=False)

        # Save top topics
        pd.DataFrame(topic_result.topics).to_csv(topics_dir / f"topics_best_k={topic_result.best_k}.csv", index=False)

    # ---- 7) PRIORITY SCORING ----
    priority_df = compute_priority_table(merged)

    # ---- 8) REPORT OUTPUTS ----
    report_dir = cfg.paths.out_dir / "reports"
    save_basic_outputs(merged, priority_df, report_dir)

    print("✅ Pipeline complete!")
    print(f"Raw saved: {cfg.paths.raw_dir}")
    print(f"Processed saved: {cfg.paths.processed_dir}")
    print(f"Outputs saved: {cfg.paths.out_dir}")


if __name__ == "__main__":
    main()
