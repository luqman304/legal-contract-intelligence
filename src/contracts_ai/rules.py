"""Reads contracts when no language model is connected: the measured keyword rules, plus search for questions.

Same methods and same output as ContractModel, so the review, the risk rules and the report do not change."""

import math
import re
from collections import Counter

from .baseline import COMPILED
from .llm import Passage
from .parsing import Clause, detect_language
from .taxonomy import BY_KEY, CLAUSE_TYPES, ClauseType

SENTENCE_END = re.compile(r"(?<=[.;:])\s+(?=[A-ZÀ-Ý\"“«(•\-–])|\n\s*\n")
MAX_WORDS = 90
NOTICE = re.compile(r"(\d{1,3})\)?\s+(?:\w+\s+)?(days?|jours?|months?|mois)\b", re.I)
AUTOMATIC = re.compile(r"automatic|successive|tacite", re.I)
CAPPED = re.compile(r"not exceed|maximum|plafon|ne peu\w+ (?:excéder|dépasser)", re.I)
MUTUAL = re.compile(r"either party|each party|neither party|both parties|chacune des parties|l'une ou l'autre", re.I)
COMMON = {"about", "after", "agreement", "avec", "been", "contract", "contrat", "dans", "does", "elle", "from", "have",
          "into", "leur", "many", "much", "need", "needed", "party", "parties", "pour", "quel", "quelle", "quels",
          "shall", "sont", "that", "there", "this", "what", "when", "which", "will", "with", "would", "your"}


def _sentences(text: str) -> list[tuple[int, int]]:
    """Start and end of every sentence, without the white space around it."""
    cuts = [0, *(m.end() for m in SENTENCE_END.finditer(text)), len(text)]
    spans = []
    for start, end in zip(cuts, cuts[1:], strict=False):
        part = text[start:end]
        if part.strip():
            spans.append((start + len(part) - len(part.lstrip()), start + len(part.rstrip())))
    return spans


def _passage(clause: Clause, start: int, end: int) -> Passage:
    """The whole sentence around a match, shortened to a readable length. Always a literal slice of the contract."""
    around = [(a, b) for a, b in _sentences(clause.text) if a < end and b > start]
    left, right = (around[0][0], around[-1][1]) if around else (start, end)
    if len(clause.text[left:right].split()) > MAX_WORDS:
        words = [m.span() for m in re.finditer(r"\S+", clause.text[left:right])]
        first = next(i for i, (_, b) in enumerate(words) if left + b > start)
        last = max(i for i, (a, _) in enumerate(words) if left + a < end)
        spare = max(0, MAX_WORDS - (last - first + 1)) // 2
        a, b = words[max(0, first - spare)][0], words[min(len(words) - 1, last + spare)][1]
        left, right = left + a, left + b
    return Passage(clause.id, clause.start + left, clause.start + right, clause.text[left:right])


def _stems(text: str) -> set[str]:
    return {w[:5] for w in re.findall(r"[a-zà-ÿ]{4,}", text.lower()) if w not in COMMON}


def _closest_type(question: str) -> ClauseType | None:
    asked = _stems(question)
    score, _, best = max(
        (len(asked & _stems(f"{c.en} {c.fr} {c.definition} {c.query_en} {c.query_fr}")), -i, c)
        for i, c in enumerate(CLAUSE_TYPES)
    )
    return best if score else None


class RuleReader:
    name = "keyword rules"

    def extract(self, clauses: list[Clause]) -> tuple[list[dict], list[dict], float]:
        french = detect_language("\n".join(c.text for c in clauses)) == "fr"
        findings, seen = [], set()
        for clause in clauses:
            for key, pattern in COMPILED.items():
                match = pattern.search(clause.text)
                if match is None:
                    continue
                passage = _passage(clause, *match.span())
                if (key, passage.start) not in seen:
                    seen.add((key, passage.start))
                    findings.append(self._finding(key, passage, french))
        return findings, [], 0.0

    def _finding(self, key: str, passage: Passage, french: bool) -> dict:
        text, days = passage.text, None
        if key in ("termination_convenience", "renewal") and (notice := NOTICE.search(text)):
            days = int(notice[1]) * (30 if notice[2].lower().startswith("mo") else 1)
        automatic = bool(AUTOMATIC.search(text)) if key == "renewal" else None
        capped = bool(CAPPED.search(text)) if key == "penalties" else None
        kind = BY_KEY[key]
        notes = [f"{kind.fr} : passage repéré par mots-clés." if french else f"{kind.en}: passage found by keywords."]
        if days:
            notes.append(f"Délai indiqué : {days} jours." if french else f"Period stated: {days} days.")
        if automatic:
            notes.append("Reconduction automatique." if french else "Renews automatically.")
        if capped:
            notes.append("Un maximum est indiqué." if french else "A maximum is stated.")
        return {"type": key, "clause_id": passage.clause_id, "quote": text, "start": passage.start, "end": passage.end,
                "summary": " ".join(notes), "benefits": "both" if MUTUAL.search(text) else "unclear",
                "notice_days": days, "automatic": automatic, "capped": capped}

    def search_terms(self, question: str, language: str) -> tuple[str, float]:
        """Adds the legal words of the closest clause type, which lets an English question reach a French contract."""
        kind = _closest_type(question)
        extra = (kind.query_fr if language == "fr" else kind.query_en) if kind else ""
        return f"{question} {extra}".strip(), 0.0

    def answer(self, question: str, excerpts: list[Clause]) -> tuple[dict, float]:
        """No sentence is written here: the closest passages are shown and the reader decides."""
        language = detect_language("\n".join(c.text for c in excerpts))
        own, wider = _stems(question), _stems(self.search_terms(question, language)[0])
        sentences = [(c, a, b, _stems(c.text[a:b])) for c in excerpts for a, b in _sentences(c.text) if b - a >= 40]
        seen_in = Counter(stem for *_, stems in sentences for stem in stems)
        ranked = []
        for clause, start, end, stems in sentences:
            # Rare words count more, the reader's own words count double, long sentences get no advantage.
            weight = sum((1 + (s in own)) * math.log(1 + len(sentences) / seen_in[s]) for s in stems & wider)
            if weight:
                ranked.append((-weight / math.sqrt(len(stems)), clause.start + start, _passage(clause, start, end)))
        kind = _closest_type(question)
        hits = [(c, m) for c in excerpts if kind and (m := COMPILED[kind.key].search(c.text))]
        known = [_passage(c, *m.span()) for c, m in hits]
        best = list(dict.fromkeys([*known[:2], *(p for *_, p in sorted(ranked, key=lambda r: r[:2]))]))[:3]
        label = "Passage le plus proche" if language == "fr" else "Closest passage"
        shown = [{"text": label, "citations": [p.__dict__]} for p in best]
        return {"answerable": bool(best), "sentences": shown, "removed_sentences": 0}, 0.0
