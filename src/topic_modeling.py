from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any
import re

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

from gensim.corpora import Dictionary
from gensim.models import CoherenceModel


TOKEN_RE = re.compile(r"[A-Za-z]{2,}")


def simple_english_tokenize(text: str) -> List[str]:
    """
    Lightweight tokenizer for topic modeling (English only).
    """
    return TOKEN_RE.findall(text.lower())


@dataclass
class LDATopicModelResult:
    best_k: int
    coherence_scores: Dict[int, float]
    topics: List[Dict[str, Any]]


def compute_coherence(tokens_list: List[List[str]], topics_words: List[List[str]]) -> float:
    dictionary = Dictionary(tokens_list)
    corpus = [dictionary.doc2bow(toks) for toks in tokens_list]
    cm = CoherenceModel(
        topics=topics_words,
        texts=tokens_list,
        corpus=corpus,
        dictionary=dictionary,
        coherence="c_v",
    )
    return float(cm.get_coherence())


def fit_lda_and_extract_topics(
    docs: List[str],
    k: int,
    max_features: int = 15000,
    max_df: float = 0.95,
    min_df: int = 3,
    random_state: int = 42,
    top_n_words: int = 12,
) -> Tuple[LatentDirichletAllocation, CountVectorizer, List[List[str]]]:
    vectorizer = CountVectorizer(
        max_features=max_features,
        max_df=max_df,
        min_df=min_df,
        stop_words="english",
    )
    X = vectorizer.fit_transform(docs)

    lda = LatentDirichletAllocation(
        n_components=k,
        random_state=random_state,
        learning_method="batch",
    )
    lda.fit(X)

    feature_names = vectorizer.get_feature_names_out()

    topics_words: List[List[str]] = []
    for topic_idx, topic in enumerate(lda.components_):
        top_idx = topic.argsort()[::-1][:top_n_words]
        topics_words.append([feature_names[i] for i in top_idx])

    return lda, vectorizer, topics_words


def search_best_k(
    english_reviews: pd.DataFrame,
    k_min: int,
    k_max: int,
    random_state: int,
    max_features: int,
    max_df: float,
    min_df: int,
) -> LDATopicModelResult:
    """
    Try multiple topic counts and pick the highest coherence model.
    """
    docs = english_reviews["review_text"].astype(str).tolist()
    tokens_list = [simple_english_tokenize(d) for d in docs]

    coherence_scores: Dict[int, float] = {}
    topics_pack: Dict[int, List[List[str]]] = {}

    for k in range(k_min, k_max + 1):
        lda, vec, topics_words = fit_lda_and_extract_topics(
            docs,
            k=k,
            random_state=random_state,
            max_features=max_features,
            max_df=max_df,
            min_df=min_df,
        )
        coh = compute_coherence(tokens_list, topics_words)
        coherence_scores[k] = coh
        topics_pack[k] = topics_words

    best_k = max(coherence_scores, key=coherence_scores.get)

    topics = []
    for i, words in enumerate(topics_pack[best_k], start=1):
        topics.append({"topic_id": i, "top_words": words})

    return LDATopicModelResult(
        best_k=best_k,
        coherence_scores=coherence_scores,
        topics=topics,
    )
