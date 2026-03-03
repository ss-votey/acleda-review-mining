from __future__ import annotations
from typing import Dict, Any, List, Optional
from dataclasses import dataclass
from datetime import datetime
import time
import requests
import pandas as pd
from tqdm import tqdm


@dataclass
class AppStoreCollector:
    app_id: int
    country: str
    start_date: str
    end_date_exclusive: str
    max_pages: int = 10
    sleep_seconds: float = 0.8

    def _in_window(self, dt: datetime) -> bool:
        start = datetime.fromisoformat(self.start_date)
        end = datetime.fromisoformat(self.end_date_exclusive)
        return start <= dt < end

    def fetch(self) -> pd.DataFrame:
        """
        Apple public endpoint pattern:
        https://itunes.apple.com/{country}/rss/customerreviews/page={page}/id={app_id}/sortby=mostrecent/json
        Limited to page 1..10 (≈ up to 500 reviews per country).
        """
        all_rows: List[Dict[str, Any]] = []
        oldest_seen: Optional[datetime] = None

        pbar = tqdm(range(1, self.max_pages + 1), desc="AppStore", unit="page")
        for page in pbar:
            url = (
                f"https://itunes.apple.com/{self.country}/rss/customerreviews/"
                f"page={page}/id={self.app_id}/sortby=mostrecent/json"
            )

            try:
                resp = requests.get(url, timeout=30)
                if resp.status_code != 200:
                    break
                data = resp.json()
            except Exception:
                break

            feed = data.get("feed", {})
            entries = feed.get("entry", [])
            if not entries:
                break

            # Apple feed sometimes has first entry as app metadata (not a review).
            # Reviews contain "author", "content", and "im:rating".
            for e in entries:
                rating = e.get("im:rating", {}).get("label")
                content = e.get("content", {}).get("label")
                updated = e.get("updated", {}).get("label")

                if not (rating and updated):
                    continue

                try:
                    dt = datetime.fromisoformat(updated.replace("Z", "+00:00")).replace(tzinfo=None)
                except Exception:
                    continue

                if oldest_seen is None or dt < oldest_seen:
                    oldest_seen = dt

                if self._in_window(dt):
                    review_id = e.get("id", {}).get("label") or f"appstore_{page}_{len(all_rows)}"
                    title = e.get("title", {}).get("label", "")
                    author = e.get("author", {}).get("name", {}).get("label", "")

                    all_rows.append(
                        {
                            "platform": "app_store",
                            "review_id": review_id,
                            "date": dt.isoformat(),
                            "rating": int(rating),
                            "review_text": (title + " " + (content or "")).strip(),
                            "app_version": None,   # not always available in RSS
                            "thumbs_up": None,
                            "locale_country": self.country,
                            "locale_lang": None,
                            "author": author,
                        }
                    )

            time.sleep(self.sleep_seconds)

        pbar.close()

        df = pd.DataFrame(all_rows)
        if df.empty:
            return df

        df = df.drop_duplicates(subset=["platform", "review_id"])

        # Completeness check (report in logs/summary)
        # If oldest_seen is still inside 2025 and you hit max_pages, dataset is incomplete.
        return df
