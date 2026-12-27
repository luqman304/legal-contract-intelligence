from types import SimpleNamespace

import pytest

from contracts_ai.config import Settings
from contracts_ai.llm import ContractModel
from contracts_ai.service import Service

CONTRACT = """SERVICES AGREEMENT

This Agreement is made between Alpha Ltd ("Supplier") and Beta Inc ("Customer") on 3 March 2025.

1. Services
The Supplier shall provide the hosting services described in Schedule A with reasonable skill and care at all times.

2. Term and Termination
Either party may terminate this Agreement at any time without cause upon ten (10) days' prior written notice.

3. Liability
The Supplier's total aggregate liability under this Agreement shall not exceed EUR 50,000 in any calendar year.

4. Governing Law
This Agreement shall be governed by the laws of France and any dispute shall be brought before the courts of Paris.
"""


class ScriptedClient:
    """Stands in for the Anthropic client: returns queued objects and keeps every request."""

    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []
        self.messages = SimpleNamespace(parse=self._parse)

    def _parse(self, **request):
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        stop, output = reply if isinstance(reply, tuple) else ("end_turn", reply)
        if isinstance(output, dict):
            output = request["output_format"].model_validate(output)
        usage = SimpleNamespace(input_tokens=1000, output_tokens=200)
        return SimpleNamespace(stop_reason=stop, parsed_output=output, usage=usage, model=request["model"])


@pytest.fixture
def settings(tmp_path):
    return Settings(_env_file=None, anthropic_api_key=None, data_dir=tmp_path)


@pytest.fixture
def make_service(settings):
    def make(*replies, **changes):
        chosen = settings.model_copy(update=changes)
        client = ScriptedClient(*replies)
        service = Service(chosen, ContractModel(chosen, client) if replies else None)
        service.scripted = client
        return service
    return make


def finding(kind, clause_id, quote, **extra):
    return {"type": kind, "clause_id": clause_id, "quote": quote, "summary": "Summary.", "benefits": "both",
            "notice_days": None, "automatic": None, "capped": None, **extra}
