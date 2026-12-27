"""The clause types the system extracts, in both languages."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ClauseType:
    key: str
    en: str
    fr: str
    definition: str
    query_en: str
    query_fr: str
    cuad: str


CLAUSE_TYPES = (
    ClauseType(
        "liability_cap", "Liability limit", "Limitation de responsabilité",
        "A cap on what one party can owe the other for breach: a maximum amount, a compensation ceiling, or a time "
        "limit for bringing claims. A mere exclusion of indirect damages is not a cap.",
        "limitation of liability, in no event liable, aggregate liability shall not exceed, consequential damages",
        "limitation de responsabilité, indemnité ne peut excéder, plafond d'indemnisation, dommages indirects",
        "Cap On Liability",
    ),
    ClauseType(
        "termination_convenience", "Termination without cause", "Résiliation sans faute",
        "A right for a party to end the contract without any breach by the other, usually by giving notice.",
        "terminate this agreement at any time without cause upon prior written notice, for convenience",
        "résilier le contrat à tout moment sans motif avec préavis, résiliation pour motif d'intérêt général",
        "Termination For Convenience",
    ),
    ClauseType(
        "penalties", "Penalties", "Pénalités",
        "A fixed or formula-based amount owed on breach, delay or early termination: liquidated damages, delay "
        "penalties, fixed indemnities, termination fees. Ordinary interest on late payment alone does not count.",
        "liquidated damages, penalty for delay, early termination fee, late charge",
        "pénalités de retard, indemnité forfaitaire, clause pénale, intérêts de retard",
        "Liquidated Damages",
    ),
    ClauseType(
        "renewal", "Renewal", "Renouvellement",
        "What happens when the initial term ends: automatic or optional renewal or extension of the contract.",
        "automatically renew for successive terms, renewal term, extend the term of this agreement",
        "tacite reconduction, renouvellement du contrat, prolongation de la durée, reconduit",
        "Renewal Term",
    ),
    ClauseType(
        "governing_law", "Governing law", "Droit applicable",
        "Which country's or state's law governs the contract.",
        "governed by and construed in accordance with the laws of the State",
        "droit applicable, régi par le droit français, loi applicable au contrat",
        "Governing Law",
    ),
    ClauseType(
        "assignment", "Assignment", "Cession du contrat",
        "A consent or notice requirement, or a prohibition, on assigning or transferring the contract to a third "
        "party. Subcontracting alone does not count.",
        "may not assign or transfer this agreement without prior written consent",
        "céder ou transférer le contrat à un tiers, accord préalable écrit, cession du contrat",
        "Anti-Assignment",
    ),
    ClauseType(
        "insurance", "Insurance", "Assurance",
        "An obligation for a party to take out or maintain insurance.",
        "shall maintain insurance coverage, commercial general liability insurance, certificate of insurance",
        "souscrire une assurance, attestation d'assurance, assurance de responsabilité",
        "Insurance",
    ),
    ClauseType(
        "audit_rights", "Audit rights", "Droit de contrôle",
        "A right to audit or inspect the other party's books, records, premises or performance to check compliance.",
        "right to audit and inspect books and records, inspection of accounts",
        "contrôle sur pièces et sur place, droit d'audit, vérification des documents et comptes",
        "Audit Rights",
    ),
)
BY_KEY = {c.key: c for c in CLAUSE_TYPES}
