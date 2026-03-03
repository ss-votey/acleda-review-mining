from __future__ import annotations
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime
import time

import pandas as pd
from tqdm import tqdm
from google_play_scraper import reviews, Sort


@dataclass
class GooglePlayCollector:
    app_id: str
    start_date: str
    end_date_exclusive: str
    batch_size: int = 200
    sleep_seconds: float = 1.0

    def _in_window(self, dt: datetime) -> bool:
        start = datetime.fromisoformat(self.start_date)
        end = datetime.fromisoformat(self.end_date_exclusive)
        return start <= dt < end

    def fetch_locale(self, country: str, lang: str) -> pd.DataFrame:
        """
        Collect newest-first reviews and stop when we pass before 2025.
        Uses continuation_token pagination (as thesis methodology).
        """
        all_rows: List[Dict[str, Any]] = []
        token: Optional[str] = None

        pbar = tqdm(desc=f"GooglePlay {country}/{lang}", unit="batch")
        while True:
            result, token = reviews(
                self.app_id,
                lang=lang,
                country=country,
                sort=Sort.NEWEST,
                count=self.batch_size,
                continuation_token=token,
            )

            if not result:
                break

            # map to unified schema
            batch_rows = []
            oldest_dt = None

            for r in result:
                dt: datetime = r.get("at")
                if oldest_dt is None or dt < oldest_dt:
                    oldest_dt = dt

                if self._in_window(dt):
                    batch_rows.append(
                        {
                            "platform": "google_play",
                            "review_id": r.get("reviewId"),
                            "date": dt.isoformat(),
                            "rating": r.get("score"),
                            "review_text": r.get("content") or "",
                            "app_version": r.get("reviewCreatedVersion"),
                            "thumbs_up": r.get("thumbsUpCount"),
                            "locale_country": country,
                            "locale_lang": lang,
                        }
                    )

            all_rows.extend(batch_rows)

            # stop condition: once oldest review is older than the start window
            if oldest_dt is not None and oldest_dt < datetime.fromisoformat(self.start_date):
                break

            if token is None:
                break

            pbar.update(1)
            time.sleep(self.sleep_seconds)

        pbar.close()
        df = pd.DataFrame(all_rows)
        if df.empty:
            return df

        # deduplicate within this locale run
        df = df.drop_duplicates(subset=["platform", "review_id"])
        return df

    def fetch_all_locales(self, locales: List[Dict[str, str]]) -> pd.DataFrame:
        frames = []
        for loc in locales:
            frames.append(self.fetch_locale(loc["country"], loc["lang"]))

        if not frames:
            return pd.DataFrame()

        df = pd.concat(frames, ignore_index=True)
        # deduplicate across locales (same review can appear in different pulls)
        df = df.drop_duplicates(subset=["platform", "review_id"])
        return df
