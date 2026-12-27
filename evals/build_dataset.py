"""Rebuild the evaluation contracts from their public sources.

English: 33 test and 20 development contracts sampled from CUAD v1 (CC BY 4.0), with its expert annotations.
French: the 14 standard contracts annexed to the Code des transports and the 2021 CCAG for goods and services,
intellectual services and works. Their labels live in french_labels.json.

    python evals/build_dataset.py CUADv1.json CCAG_DIR code-transports.parquet
"""

import html
import json
import random
import re
import sys
from pathlib import Path

import duckdb
from pypdf import PdfReader

from contracts_ai.taxonomy import CLAUSE_TYPES

OUT = Path(__file__).parent / "data"
LENGTH = (5_000, 90_000)
CCAG = {"ccag_fcs": "CCAG Fournitures courantes et services", "ccag_pi": "CCAG Prestations intellectuelles",
        "ccag_travaux": "CCAG Travaux"}


def cuad(path: str) -> tuple[list[dict], list[dict]]:
    contracts = []
    for entry in json.loads(Path(path).read_text())["data"]:
        paragraph = entry["paragraphs"][0]
        text = paragraph["context"]
        if not LENGTH[0] <= len(text) <= LENGTH[1]:
            continue
        found = {q["id"].split("__")[-1]: q["answers"] for q in paragraph["qas"]}
        contracts.append({
            "id": "", "title": entry["title"][:120], "language": "en", "source": "CUAD v1", "text": text,
            "labels": {
                c.key: [[a["answer_start"], a["answer_start"] + len(a["text"])] for a in found[c.cuad]]
                for c in CLAUSE_TYPES
            },
            "ambiguous": [],
        })
    rng = random.Random(2026)
    rng.shuffle(contracts)
    # Penalties are rare in CUAD, so a third of each split is drawn from contracts that have them.
    rare = [c for c in contracts if c["labels"]["penalties"]]
    common = [c for c in contracts if not c["labels"]["penalties"]]
    test = rare[:11] + common[:22]
    dev = rare[11:18] + common[22:35]
    for name, split in (("en", test), ("dev", dev)):
        for i, contract in enumerate(split, 1):
            contract["id"] = f"{name}{i:02d}"
    return test, dev


def french(ccag_dir: str, transports: str) -> list[dict]:
    rows = duckdb.connect().execute(
        "select num, texteHtml from read_parquet(?) where texte ilike '%contrat type%' and length(texte) > 8000 "
        "and etat = 'VIGUEUR' order by id", [transports]).fetchall()
    documents = []
    for number, body in rows:
        text = re.sub(r"</p>|<br\s*/?>|</div>|</h\d>", "\n", body)
        text = html.unescape(re.sub(r"<[^>]+>", " ", text)).replace("\xa0", " ")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r" ?\n[ \n]*", "\n", text).strip()
        documents.append((f"Code des transports, {number}", "Code des transports (Licence Ouverte)", text))
    for prefix, title in CCAG.items():
        reader = PdfReader(next(Path(ccag_dir).glob(f"{prefix}_*.pdf")))
        text = "\n".join(page.extract_text() for page in reader.pages)
        text = re.sub(r"\n1er avril 2021 JOURNAL OFFICIEL[^\n]*\n[^\n]*", "\n", text)
        documents.append((title, "Arrêtés du 30 mars 2021 (JORF)", re.sub(r"[ \t]+\n", "\n", text).strip()))
    labels_path = Path(__file__).parent / "french_labels.json"
    labels = json.loads(labels_path.read_text()) if labels_path.exists() else {}
    out = []
    for i, (title, source, text) in enumerate(documents, 1):
        contract_id, spans = f"fr{i:02d}", {c.key: [] for c in CLAUSE_TYPES}
        entry = labels.get(contract_id, {"spans": {}, "ambiguous": []})
        for key, quotes in entry["spans"].items():
            for first, last in quotes:
                start = text.index(first)
                spans[key].append([start, text.index(last, start) + len(last)])
        out.append({"id": contract_id, "title": title, "language": "fr", "source": source, "text": text,
                    "labels": spans, "ambiguous": entry["ambiguous"]})
    return out


def main() -> None:
    test, dev = cuad(sys.argv[1])
    for name, contracts in (("test", test + french(sys.argv[2], sys.argv[3])), ("dev", dev)):
        OUT.mkdir(exist_ok=True)
        with (OUT / f"{name}.jsonl").open("w") as out:
            for contract in contracts:
                out.write(json.dumps(contract, ensure_ascii=False) + "\n")
        counts = {c.key: sum(bool(x["labels"][c.key]) for x in contracts) for c in CLAUSE_TYPES}
        print(name, len(contracts), counts)


if __name__ == "__main__":
    main()
