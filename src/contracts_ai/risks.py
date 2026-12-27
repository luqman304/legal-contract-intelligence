"""Risk flags. The rules are plain code, so each flag can be explained, tested and changed by a lawyer."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Flag:
    rule: str
    level: str  # high, medium, low
    type: str
    en: str
    fr: str
    finding: int | None  # index of the finding it cites, or None when the clause was not found

    def dict(self) -> dict:
        return asdict(self)


MISSING = {
    "liability_cap": ("high", "No liability limit was found: exposure may be unlimited.",
                      "Aucune limitation de responsabilité trouvée : l'exposition peut être illimitée."),
    "governing_law": ("medium", "No governing law clause was found.", "Aucune clause de droit applicable trouvée."),
    "termination_convenience": ("low", "No right to end the contract without a breach was found.",
                                "Aucun droit de résiliation sans faute trouvé."),
    "insurance": ("low", "No insurance obligation was found.", "Aucune obligation d'assurance trouvée."),
}


def assess(findings: list[dict]) -> list[Flag]:
    flags = []

    def add(rule: str, level: str, i: int, en: str, fr: str) -> None:
        flags.append(Flag(rule, level, findings[i]["type"], en, fr, i))

    present = {f["type"] for f in findings if f.get("status") != "rejected"}
    for key, (level, en, fr) in MISSING.items():
        if key not in present:
            flags.append(Flag(f"missing_{key}", level, key, en, fr, None))
    for i, f in enumerate(findings):
        if f.get("status") == "rejected":
            continue
        kind, notice = f["type"], f.get("notice_days")
        one_sided = f.get("benefits") == "one_party"
        if kind == "liability_cap" and one_sided:
            add("one_sided_cap", "high", i, "The liability limit protects only one party.",
                "La limitation de responsabilité ne protège qu'une partie.")
        if kind == "termination_convenience":
            if one_sided:
                add("one_sided_exit", "medium", i, "Only one party can leave without a breach.",
                    "Une seule partie peut résilier sans faute.")
            if notice is not None and notice < 30:
                add("short_notice", "medium", i, f"The contract can end with {notice} days' notice.",
                    f"Le contrat peut prendre fin avec {notice} jours de préavis.")
        if kind == "renewal" and f.get("automatic"):
            level = "high" if notice and notice > 60 else "medium"
            add("automatic_renewal", level, i, "The contract renews on its own unless someone objects in time.",
                "Le contrat se renouvelle automatiquement sauf opposition dans les délais.")
        if kind == "penalties" and not f.get("capped"):
            add("uncapped_penalty", "medium", i, "A fixed penalty applies and no overall maximum was identified.",
                "Une pénalité forfaitaire s'applique, sans plafond global identifié.")
        if kind == "assignment" and one_sided:
            add("one_sided_assignment", "low", i, "The assignment restriction binds only one party.",
                "La restriction de cession ne lie qu'une partie.")
    order = {"high": 0, "medium": 1, "low": 2}
    return sorted(flags, key=lambda f: order[f.level])
