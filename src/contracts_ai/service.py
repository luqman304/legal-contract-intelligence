"""The workflow shared by the API and the interface: read, analyse, review, ask, report."""

import threading
import uuid
from collections.abc import Callable
from functools import lru_cache
from typing import Any

from .config import Settings, get_settings
from .index import ClauseIndex
from .llm import ContractModel, ModelError
from .parsing import Clause, UnreadableDocument, detect_language, read_document, split_clauses
from .risks import assess
from .rules import RuleReader
from .store import Store
from .taxonomy import BY_KEY

STATUSES = ("accepted", "corrected", "rejected")


class NotFound(LookupError):
    pass


class Refused(RuntimeError):
    """The request is valid but cannot run now. `code` is the HTTP status."""

    def __init__(self, message: str, code: int):
        super().__init__(message)
        self.code = code


class Service:
    def __init__(self, settings: Settings, model: ContractModel | RuleReader | None = None):
        self.settings = settings
        self.store = Store(settings.data_dir / "contracts.db")
        self.index = ClauseIndex(settings.qdrant_url, settings.dense_model if settings.use_dense else None)
        self._model = model
        self._slots = threading.Semaphore(2)
        for contract_id in self.store.contract_ids():  # the in-memory index is rebuilt after a restart
            contract = self.store.contract(contract_id)
            self.index.add(contract_id, split_clauses(contract["text"]))
            if contract["status"] == "analysing":
                self.store.set_status(contract_id, "failed", "The server restarted during the analysis.")

    @property
    def model_ready(self) -> bool:
        """True with a language model. Without one, the keyword rules read the contract."""
        return isinstance(self._model, ContractModel) or self.settings.anthropic_api_key is not None

    @property
    def reader(self) -> str:
        return self.settings.model if self.model_ready else RuleReader.name

    def _call(self, client: str, run: Callable[[ContractModel | RuleReader], tuple[Any, float]]) -> Any:
        """Every reading passes here, so the budget and rate limit cannot be bypassed."""
        with self._slots:
            if self.store.calls_last_hour(client) >= self.settings.requests_per_ip_per_hour:
                raise Refused("Hourly limit reached. Try again later.", 429)
            if self.store.spent_today() >= self.settings.daily_budget_usd:
                raise Refused("Today's model budget is used up. It resets at midnight UTC.", 429)
            if self._model is None:
                self._model = ContractModel(self.settings) if self.model_ready else RuleReader()
            try:
                result, cost = run(self._model)
            except ModelError as exc:
                self.store.record_call(client, exc.cost)
                raise
            self.store.record_call(client, cost)
            return result

    def _purge(self) -> None:
        for contract_id in self.store.expired(self.settings.retention_hours):
            self.delete(contract_id)

    def add(self, name: str, content: bytes) -> str:
        self._purge()
        if len(content) > self.settings.max_upload_mb * 1_000_000:
            raise UnreadableDocument(f"The file is larger than {self.settings.max_upload_mb} MB.")
        text = read_document(name, content)
        if len(text) > self.settings.max_contract_chars:
            raise UnreadableDocument(f"The contract is longer than {self.settings.max_contract_chars:,} characters.")
        contract_id = uuid.uuid4().hex  # unguessable: knowing the id is what gives access to the contract
        self.index.add(contract_id, split_clauses(text))
        self.store.add_contract(contract_id, name[:120], detect_language(text), text)
        return contract_id

    def _contract(self, contract_id: str) -> dict:
        contract = self.store.contract(contract_id)
        if contract is None:
            raise NotFound("Unknown or expired contract.")
        return contract

    def clauses(self, contract_id: str) -> list[Clause]:
        return split_clauses(self._contract(contract_id)["text"])

    def analyse(self, contract_id: str, client: str) -> None:
        self._contract(contract_id)
        if not self.store.begin_analysis(contract_id):
            raise Refused("This contract was already analysed or is being analysed.", 409)
        clauses = self.clauses(contract_id)

        def run(model: ContractModel | RuleReader) -> tuple[tuple, float]:
            result = model.extract(clauses)
            return result, result[-1]

        try:
            findings, rejected, cost = self._call(client, run)
        except Exception as exc:
            known = isinstance(exc, (Refused, ModelError))
            self.store.set_status(contract_id, "failed", str(exc) if known else "The analysis failed.")
            raise
        self.store.save_analysis(contract_id, findings, len(rejected), cost)

    def view(self, contract_id: str) -> dict:
        contract = self._contract(contract_id)
        findings = self.store.findings(contract_id)
        analysed = contract["status"] == "analysed"
        return {
            "id": contract_id, "name": contract["name"], "language": contract["language"], "reader": self.reader,
            "status": contract["status"], "error": contract["error"], "findings": findings,
            "unverifiable_dropped": contract["rejected"], "analysis_cost_usd": contract["analysis_cost"],
            "risks": [f.dict() for f in assess(findings)] if analysed else [],
            "validated": analysed and all(f["status"] != "pending" for f in findings),
            "events": self.store.events(contract_id),
        }

    def review(self, contract_id: str, finding_id: int, status: str, reviewer: str, summary: str | None) -> None:
        self._contract(contract_id)
        if status not in STATUSES:
            raise ValueError("Unknown review status.")
        if not reviewer.strip():
            raise ValueError("A reviewer name is required.")
        if status == "corrected" and not (summary and summary.strip()):
            raise ValueError("A correction needs the corrected summary.")
        text = summary.strip() if status == "corrected" and summary else None
        if not self.store.review(contract_id, finding_id, status, reviewer.strip(), text):
            raise NotFound("Unknown finding.")

    def search(self, contract_id: str, query: str, limit: int = 8) -> list[Clause]:
        by_id = {c.id: c for c in self.clauses(contract_id)}
        return [by_id[i] for i in self.index.search(contract_id, query, limit)]

    def ask(self, contract_id: str, question: str, client: str) -> dict:
        language = self._contract(contract_id)["language"]
        terms = self._call(client, lambda m: m.search_terms(question, language))
        # Both searches matter: the model's legal vocabulary, and the user's own words such as names and amounts.
        excerpts = {c.id: c for q in (terms, question) for c in self.search(contract_id, q)}
        if not excerpts:
            return {"answerable": False, "sentences": [], "removed_sentences": 0, "searched": [], "reader": self.reader}
        ordered = sorted(excerpts.values(), key=lambda c: c.start)
        answer = self._call(client, lambda m: m.answer(question, ordered))
        self.store.log(contract_id, "question", question[:300])
        return {**answer, "searched": [c.id for c in ordered], "reader": self.reader}

    def report(self, contract_id: str) -> str:
        view = self.view(contract_id)
        if view["status"] != "analysed":
            raise Refused("Analyse the contract first.", 409)
        fr = view["language"] == "fr"
        labels = {c.id: c.label or c.id for c in self.clauses(contract_id)}
        words = {
            "draft": "PROJET : des points n'ont pas été validés par un humain." if fr
            else "DRAFT: some findings have not been validated by a person.",
            "done": "Tous les points ont été revus par un humain." if fr else "Every finding was reviewed by a person.",
            "risks": "Points d'attention" if fr else "Points of attention", "clauses": "Clauses",
            "pending": "à valider" if fr else "to validate", "ok": "validé" if fr else "validated",
            "trail": "Journal de revue" if fr else "Review trail",
        }
        kept = [f for f in view["findings"] if f["status"] != "rejected"]
        lines = [f"# {view['name']}", "", f"**{words['done'] if view['validated'] else words['draft']}**", "",
                 f"## {words['risks']}", ""]
        lines += [f"- [{r['level']}] {r['fr' if fr else 'en']}" for r in view["risks"]] or ["-"]
        lines += ["", f"## {words['clauses']}", ""]
        for f in kept:
            kind = BY_KEY[f["type"]]
            state = words["pending"] if f["status"] == "pending" else words["ok"]
            quote = " ".join(f["quote"].split())
            lines += [f"### {kind.fr if fr else kind.en} ({labels[f['clause_id']]}, {state})", "", f["summary"], "",
                      f"> {quote}", ""]
        lines += [f"## {words['trail']}", ""]
        lines += [f"- {e['at']} {e['action']} {e['detail']}" for e in view["events"]]
        return "\n".join(lines) + "\n"

    def delete(self, contract_id: str) -> None:
        self._contract(contract_id)
        self.index.remove(contract_id)
        self.store.delete(contract_id)


@lru_cache
def get_service() -> Service:
    return Service(get_settings())
