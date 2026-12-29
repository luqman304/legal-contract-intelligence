# Legal Contract Intelligence

Reads a contract in French or English, drafts its key clauses, flags risks and answers questions. Every draft and every answer points to the exact passage. A person validates before anything is final.

**Live:** https://legal-contract-intelligence.onrender.com (free hosting: the first visit can take a minute to wake up) · **API docs:** [/api/docs](https://legal-contract-intelligence.onrender.com/api/docs)

![Risks and drafted clauses for a public hosting agreement, on the live site](docs/live.jpg)

The live server has no model key yet, so it reads contracts with the [keyword rules](src/contracts_ai/baseline.py) scored below, and says so on the page. Risk rules, quote checks, search and review are the same in both modes. With a key, a language model drafts the clauses and answers questions in full sentences.

## What it does

1. **Reads** PDF, DOCX or TXT and splits the text into numbered clauses with exact character positions.
2. **Extracts** eight clause types: liability limit, termination without cause, penalties, renewal, governing law, assignment, insurance and audit rights.
3. **Checks every quote in code.** A draft whose quote is not in the contract, word for word, is dropped and counted.
4. **Flags risks** with plain rules in [`risks.py`](src/contracts_ai/risks.py), for example a liability limit that protects one side only. A lawyer can read and change them.
5. **Answers questions** from searched clauses. A sentence without a verified citation is removed. If the contract does not settle the question, it says so.
6. **Asks a person** to accept, correct or reject each draft. Every action is logged, and the report is marked DRAFT until all drafts are reviewed.

```mermaid
flowchart LR
  A[PDF, DOCX, TXT] --> B[Clauses with positions]
  B --> C[Qdrant search]
  B --> D[Model extraction]
  D --> E{Quote found in the text?}
  E -- no --> X[Dropped and counted]
  E -- yes --> F[Risk rules]
  F --> G[Human review]
  G --> H[Report]
  C --> I[Cited answers]
  I --> E
```

## Measured results

The test set has 50 documents: 33 English commercial contracts and 17 French ones. A decision is one clause type in one document. It is correct when the clause is absent and nothing was extracted, or when an extracted passage overlaps the labelled one. Finding the right type in the wrong place is an error.

| Extractor | Correct decisions | 95% interval |
|---|---|---|
| Keyword rules, used on the live site | 81.2% of 372 | 75.5% to 86.6% |
| Language model | not measured yet | |

The model run needs an API key and will be published here whatever the score. The target is 90%.

Finding the right clause, over 195 labelled clauses:

| Search | First result | In the first 5 | In the first 8 |
|---|---|---|---|
| BM25 | 77.9% | 91.8% | 94.9% |
| Multilingual dense vectors | 50.8% | 74.9% | 80.0% |
| Both, fused | 71.8% | 91.8% | 93.3% |

Dense vectors did not help, on this set or on the 20 development contracts, so the deployed app uses BM25. For questions, the model first turns the question into legal vocabulary in the contract's language, which also lets you ask in English about a French contract.

### Limits you should know

- **The French labels are not expert labels.** They were drafted with AI assistance from the clause texts and have not been checked by a lawyer. The English labels come from legal experts (CUAD).
- **The French documents are official model contracts and general conditions**, not signed private contracts. Most come from one family (transport), so they resemble each other.
- **The baseline's French score (95%) is optimistic.** There is no French development set, so its French rules were written after reading those documents. Its English score is 75%.
- 28 of the 400 decisions are not scored because the clause is ambiguous under the definitions. They are listed in [`french_labels.json`](evals/french_labels.json).
- Scanned PDFs need OCR first. This tool is not legal advice.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
cp .env.example .env        # optional: ANTHROPIC_API_KEY for the language model
uvicorn contracts_ai.app:app
```

Open http://localhost:8000. Without a key, the keyword rules do the extraction and questions return the matching passages.

```bash
pytest -q
python evals/run_offline.py             # baseline and BM25
python evals/run_model.py --split dev   # tune prompts here
python evals/run_model.py               # final test run
```

`evals/run_offline.py --dense` also needs `pip install -e '.[dense]'`.

## Design notes

- **One process, one free server.** Streamlit and FastAPI share an ASGI app of about 210 MB. Qdrant runs in memory, or set `QDRANT_URL` to use a server.
- **Spending is capped.** All model calls pass through one function with a daily budget and an hourly limit per visitor.
- **Contracts are private by link.** Ids are random, there is no listing, and text is deleted after 24 hours or on request. Free hosting has no permanent disk, so a restart also clears everything.
- **The contract is treated as data.** Prompts say to ignore instructions inside it, and the quote check limits what a hostile document can achieve.

## Data

- English: [CUAD v1](https://www.atticusprojectai.org/cuad), The Atticus Project, CC BY 4.0. Contracts were selected and their labels mapped to eight types.
- French: model contracts from the *Code des transports* (Légifrance) and the 2021 *CCAG* general conditions for public contracts.

Code under the MIT licence.
