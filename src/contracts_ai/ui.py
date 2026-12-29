"""Review interface. All rules live in the service, so nothing here can skip a check."""

import json
from html import escape
from pathlib import Path

import streamlit as st

from contracts_ai.llm import ModelError
from contracts_ai.parsing import UnreadableDocument
from contracts_ai.rules import RuleReader
from contracts_ai.service import NotFound, Refused, get_service
from contracts_ai.taxonomy import BY_KEY

ROOT = Path.cwd()
SAMPLES = {
    "English sample: website hosting agreement": "website-hosting-agreement-en.txt",
    "French sample: commission de transport": "commission-de-transport-fr.txt",
}
LEVELS = {"high": ("High", "red"), "medium": ("Medium", "orange"), "low": ("Low", "gray")}
STATES = {"pending": "To validate", "accepted": "Accepted", "corrected": "Corrected", "rejected": "Rejected"}

st.set_page_config(page_title="Contract review", page_icon=":material/gavel:", layout="wide")
service = get_service()


def visitor() -> str:
    return str(st.context.headers.get("cf-connecting-ip") or st.context.ip_address or "local")


def open_contract(name: str, content: bytes) -> None:
    try:
        st.session_state.contract = service.add(name, content)
        st.session_state.answers = []
    except UnreadableDocument as exc:
        st.session_state.upload_error = str(exc)


def close_contract() -> None:
    st.session_state.pop("contract", None)


def quote_block(text: str, label: str) -> None:
    st.markdown(
        f'<blockquote style="border-left:3px solid #1f4e79;margin:0 0 .6rem;padding:.3rem .9rem;color:#1c2430">'
        f'<small style="color:#5a6675">{escape(label)}</small><br>{escape(" ".join(text.split()))}</blockquote>',
        unsafe_allow_html=True,
    )


def rules_note() -> str:
    score = json.loads((ROOT / "evals" / "offline_results.json").read_text())["baseline"]
    return (f"This server reads contracts with keyword rules, no language model. On {score['decisions']} labelled "
            f"decisions they were right {score['accuracy']:.0%} of the time, so check every draft.")


def start_page() -> None:
    st.title("Contract review")
    st.write(
        "Upload a contract in French or English. The system drafts the key clauses, flags risks and answers questions, "
        "always with the exact passage. A person validates every draft."
    )
    if not service.model_ready:
        st.info(rules_note())
    left, right = st.columns([3, 2], gap="large")
    with left:
        upload = st.file_uploader("Contract (PDF, DOCX or TXT, up to 8 MB)", type=["pdf", "docx", "txt"])
        if upload and st.button("Open this contract", type="primary"):
            open_contract(upload.name, upload.getvalue())
            if "contract" in st.session_state:
                st.rerun()
        if error := st.session_state.pop("upload_error", None):
            st.error(error)
        sent = ("The text is sent to a language model provider when you run the analysis or ask a question."
                if service.model_ready else "The text stays on this server.")
        st.caption(f"{sent} It is deleted after {service.settings.retention_hours} hours, or at once when you press "
                   "Delete. Do not upload confidential contracts to this public site.")
    with right:
        st.write("**Or open a public contract**")
        for label, filename in SAMPLES.items():
            if st.button(label, width="stretch"):
                open_contract(filename, (ROOT / "samples" / filename).read_bytes())
                st.rerun()
    results = ROOT / "evals" / "results.json"
    if results.exists():
        score = json.loads(results.read_text())["extraction"]
        st.caption(f"Measured on 50 labelled contracts: {score['accuracy']:.1%} of clause decisions correct "
                   f"(95% interval {score['ci95'][0]:.1%} to {score['ci95'][1]:.1%}).")


def findings_tab(view: dict, labels: dict[str, str]) -> None:
    if view["status"] in ("new", "failed"):
        if view["error"]:
            st.error(view["error"])
        if st.button("Extract clauses and risks", type="primary"):
            try:
                with st.spinner("Reading the whole contract. This can take a minute."):
                    service.analyse(view["id"], visitor())
            except (Refused, ModelError):
                pass  # stored on the contract and shown after the rerun
            st.rerun()
        return
    if view["status"] == "analysing":
        st.info("The analysis is running. Refresh in a moment.")
        return
    language = view["language"]
    st.subheader("Points of attention")
    if view["reader"] == RuleReader.name:
        st.caption("Read by keyword rules, which miss about 3 clauses in 10. Search the contract before you rely on "
                   "a clause being reported as not found.")
    if not view["risks"]:
        st.write("No rule was triggered.")
    for risk in view["risks"]:
        name, colour = LEVELS[risk["level"]]
        where = labels[view["findings"][risk["finding"]]["clause_id"]] if risk["finding"] is not None else "not found"
        st.markdown(f":{colour}-badge[{name}] {risk[language]} :gray[({where})]")
    st.subheader("Clauses to validate")
    done = sum(f["status"] != "pending" for f in view["findings"])
    total = len(view["findings"])
    st.progress(done / total if total else 1.0, text=f"{done} of {total} reviewed")
    if view["unverifiable_dropped"]:
        st.caption(f"Drafts dropped because their quote is not in the contract: {view['unverifiable_dropped']}.")
    reviewer = st.text_input("Your name, for the review trail", key="reviewer", max_chars=80)
    for finding in view["findings"]:
        kind = BY_KEY[finding["type"]]
        title = kind.fr if language == "fr" else kind.en
        with st.container(border=True):
            st.markdown(f"**{title}** :gray-badge[{STATES[finding['status']]}]")
            quote_block(finding["quote"], labels[finding["clause_id"]])
            summary = st.text_area("Summary", finding["summary"], key=f"s{finding['id']}", height=70, max_chars=1000)
            changed = summary.strip() != finding["summary"]
            row = st.container(horizontal=True)
            keep = row.button("Save correction" if changed else "Accept", key=f"a{finding['id']}",
                              disabled=not reviewer.strip() or not summary.strip())
            drop = row.button("Reject", key=f"r{finding['id']}", disabled=not reviewer.strip())
            if keep or drop:
                status = "rejected" if drop else "corrected" if changed else "accepted"
                service.review(view["id"], finding["id"], status, reviewer, summary)
                st.rerun()
    name = "report.md" if view["validated"] else "report-DRAFT.md"
    st.download_button("Download the validated report" if view["validated"] else "Download the draft report",
                       service.report(view["id"]), name, "text/markdown")


def questions_tab(view: dict, labels: dict[str, str]) -> None:
    with st.form("ask", clear_on_submit=True, border=False):
        question = st.text_input("Question about this contract", max_chars=500,
                                 placeholder="How much notice is needed to end the contract?")
        sent = st.form_submit_button("Ask", type="primary")
    if not service.model_ready:
        st.caption("Without a language model, you get the closest passages instead of a written answer.")
    if sent and len(question.strip()) >= 5:
        try:
            with st.spinner("Searching the contract"):
                answer = service.ask(view["id"], question.strip(), visitor())
            st.session_state.answers.insert(0, (question.strip(), answer))
        except (Refused, ModelError) as exc:
            st.error(str(exc))
    for asked, answer in st.session_state.get("answers", []):
        with st.container(border=True):
            st.markdown(f"**{escape(asked)}**")
            if not answer["answerable"]:
                st.write("The contract passages found do not settle this question.")
            for sentence in answer["sentences"]:
                st.text(sentence["text"])
                for citation in sentence["citations"]:
                    quote_block(citation["text"], labels[citation["clause_id"]])


def contract_page(contract_id: str) -> None:
    try:
        view = service.view(contract_id)
    except NotFound:
        close_contract()
        st.warning("This contract has expired and was deleted.")
        start_page()
        return
    clauses = service.clauses(contract_id)
    labels = {c.id: (c.label if len(c.label) > 5 or not c.label else f"Clause {c.label}") or c.id for c in clauses}
    st.title(view["name"])
    row = st.container(horizontal=True, vertical_alignment="center")
    row.caption(f"{'French' if view['language'] == 'fr' else 'English'}, {len(clauses)} clauses")
    row.button("Open another contract", on_click=close_contract)
    if row.button("Delete this contract"):
        service.delete(contract_id)
        close_contract()
        st.rerun()
    findings, questions, search, trail = st.tabs(["Clauses and risks", "Questions", "Search", "Review trail"])
    with findings:
        findings_tab(view, labels)
    with questions:
        questions_tab(view, labels)
    with search:
        query = st.text_input("Search the clauses", placeholder="préavis résiliation" if view["language"] == "fr"
                              else "termination notice", max_chars=300)
        shown = service.search(contract_id, query) if query.strip() else clauses
        st.caption(f"{len(shown)} {'best matches' if query.strip() else 'clauses, in order'}")
        for clause in shown:
            heading = " ".join(clause.title.split())[:90]
            with st.expander(f"{labels[clause.id]}  {heading}" if heading else labels[clause.id],
                             expanded=bool(query.strip()) and clause is shown[0]):
                st.text(clause.text)
    with trail:
        st.dataframe(view["events"], hide_index=True, width="stretch")


if "contract" in st.session_state:
    contract_page(st.session_state.contract)
else:
    start_page()
