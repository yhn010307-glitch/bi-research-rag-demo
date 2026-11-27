"""Single-purpose Evidence candidate scoring and stable reranking."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional, Protocol, Sequence, Tuple

from ..retrieval_tools import EvidencePassageHit


class PairScorer(Protocol):
    """Score existing query-passage pairs; no retrieval or policy decisions."""

    def score(self, pairs: Sequence[tuple[str, str]]) -> Sequence[float]: ...


class CrossEncoderPairScorer:
    """Local-only sentence-transformers CrossEncoder pair scorer."""

    def __init__(
        self,
        model_path: Path,
        *,
        device: str = "auto",
        max_length: int = 512,
        batch_size: int = 4,
    ) -> None:
        if not model_path.is_dir():
            raise FileNotFoundError(f"reranker model directory is missing: {model_path}")
        if max_length < 1 or batch_size < 1:
            raise ValueError("max_length and batch_size must be positive")
        import torch
        from sentence_transformers import CrossEncoder

        resolved_device = (
            "cuda" if device == "auto" and torch.cuda.is_available()
            else "cpu" if device == "auto"
            else device
        )
        model_kwargs = {"torch_dtype": torch.float16} if resolved_device.startswith("cuda") else {}
        self._torch = torch
        self._batch_size = batch_size
        self._model = CrossEncoder(
            str(model_path.resolve()),
            device=resolved_device,
            local_files_only=True,
            trust_remote_code=False,
            max_length=max_length,
            model_kwargs=model_kwargs,
        )

    @property
    def device(self) -> str:
        return str(next(self._model.model.parameters()).device)

    def score(self, pairs: Sequence[tuple[str, str]]) -> Sequence[float]:
        if not pairs:
            return ()
        values = self._model.predict(
            list(pairs),
            batch_size=self._batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        if self.device.startswith("cuda"):
            self._torch.cuda.synchronize()
        return tuple(float(value) for value in values)


class LazyCrossEncoderPairScorer:
    """Load the local reranker only when the first real retrieval needs it."""

    def __init__(
        self,
        model_path: Path,
        *,
        device: str = "auto",
        max_length: int = 512,
        batch_size: int = 4,
    ) -> None:
        self._settings = (Path(model_path), device, max_length, batch_size)
        self._delegate: Optional[CrossEncoderPairScorer] = None

    def score(self, pairs: Sequence[tuple[str, str]]) -> Sequence[float]:
        if not pairs:
            return ()
        if self._delegate is None:
            path, device, max_length, batch_size = self._settings
            self._delegate = CrossEncoderPairScorer(
                path,
                device=device,
                max_length=max_length,
                batch_size=batch_size,
            )
        return self._delegate.score(pairs)


def normalize_rerank_scores(scores: Sequence[float]) -> Tuple[float, ...]:
    """Mirror RAGFlow's provider-neutral [0, 1] reranker score contract."""

    values = [float(value) for value in scores]
    if not values:
        return ()
    low, high = min(values), max(values)
    if low >= 0.0 and high <= 1.0:
        return tuple(values)
    span = high - low
    if span < 1e-3:
        return tuple(min(1.0, max(0.0, value)) for value in values)
    return tuple((value - low) / span for value in values)


@dataclass(frozen=True)
class HybridRerankScores:
    final_scores: Tuple[float, ...]
    model_scores: Tuple[float, ...]


def score_text_candidates(
    query: str,
    texts: Sequence[str],
    lexical_scores: Sequence[float],
    scorer: PairScorer,
    *,
    lexical_weight: float,
    model_weight: float,
) -> HybridRerankScores:
    """RAGFlow-shaped model rerank: token score plus normalized model score."""

    if len(texts) != len(lexical_scores):
        raise ValueError("texts and lexical_scores must have the same length")
    if not texts:
        return HybridRerankScores((), ())
    pairs = [(str(query).strip(), str(text)) for text in texts]
    model_scores = normalize_rerank_scores(scorer.score(pairs))
    if len(model_scores) != len(texts):
        raise RuntimeError("pair scorer returned a different number of scores")
    final_scores = tuple(
        lexical_weight * float(lexical) + model_weight * float(model)
        for lexical, model in zip(lexical_scores, model_scores)
    )
    return HybridRerankScores(final_scores, model_scores)


@dataclass(frozen=True)
class RerankOutcome:
    results: Tuple[EvidencePassageHit, ...]
    candidate_count: int
    returned_count: int


class EvidenceCandidateReranker:
    """Reorder supplied Evidence candidates only; never retrieves or expands them."""

    SCORE_SEMANTICS = "cross_encoder_score_higher_is_better"

    def __init__(self, scorer: PairScorer):
        self._scorer = scorer

    def rerank(
        self,
        query: str,
        candidates: Sequence[EvidencePassageHit],
        *,
        limit: int,
    ) -> RerankOutcome:
        normalized_query = str(query).strip()
        if not normalized_query:
            raise ValueError("query must not be empty")
        if limit < 1 or limit > len(candidates):
            raise ValueError("limit must be between 1 and the candidate count")
        pairs = [(normalized_query, item.content) for item in candidates]
        scores = tuple(float(value) for value in self._scorer.score(pairs))
        if len(scores) != len(candidates):
            raise RuntimeError("pair scorer returned a different number of scores")
        order = sorted(range(len(candidates)), key=lambda index: (-scores[index], index))
        results = tuple(
            replace(
                candidates[index],
                raw_score=scores[index],
                score_semantics=self.SCORE_SEMANTICS,
            )
            for index in order[:limit]
        )
        return RerankOutcome(
            results=results,
            candidate_count=len(candidates),
            returned_count=len(results),
        )
