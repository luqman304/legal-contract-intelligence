"""Keyword rules: the simple alternative the model has to beat.

The English rules were tuned on the development split. There is
no French development split, so the French rules were written after reading the French contracts."""

import re

from .parsing import Clause

RULES = {
    "liability_cap": (
        r"liabilit[^.]{0,200}(?:not exceed|limited to|in excess of|exceed the)|(?:aggregate|maximum|total) liability"
        r"|(?:indemnité|indemnisation)[^.]{0,250}ne peut (?:excéder|dépasser)|se prescrivent|sont prescrites"),
    "termination_convenience": (
        r"terminat[^.]{0,160}(?:without cause|for convenience|for any reason|at any time)"
        r"|(?:at any time|without cause|for any reason)[^.]{0,120}terminat"
        r"|motif d.intérêt général|chacune des parties peut y mettre un terme|résiliation[^.]{0,120}à tout moment"),
    "penalties": (
        r"liquidated damages|(?:early )?termination fee|penalt(?:y|ies) (?:of|for|equal)"
        r"|pénalités (?:de|pour) retard|indemnité forfaitaire"),
    "renewal": (
        r"(?:automatically|successive)[^.]{0,80}(?:renew|extend)|renewal term|renew(?:ed)? for|tacite reconduction"),
    "governing_law": (
        r"(?:governed|construed|enforced)[^.]{0,60}(?:by|under|with)[^.]{0,120}laws?\b"
        r"|(?:droit applicable|régi par (?:le droit|la loi))"),
    "assignment": (
        r"(?:not|neither party)[^.]{0,100}(?:assign|transfer)[^.]{0,200}(?:consent|approval)"
        r"|assign[^.]{0,120}without[^.]{0,60}consent|céder (?:ou transférer )?le (?:présent )?contrat"),
    "insurance": (
        r"(?:maintain|obtain|carry|procure)[^.]{0,120}insurance"
        r"|souscri\w+[^.]{0,60}assurance|contracter les assurances|société d.assurance"),
    "audit_rights": (
        r"(?:right to|may|entitled to)[^.]{0,80}(?:audit|inspect|examine)[^.]{0,120}(?:book|record|account)"
        r"|books? (?:of account )?and records?[^.]{0,200}(?:audit|inspect|examin)|sur pièces et sur place"),
}
COMPILED = {key: re.compile(pattern, re.I | re.S) for key, pattern in RULES.items()}


def extract(clauses: list[Clause]) -> dict[str, list[tuple[int, int]]]:
    found: dict[str, list[tuple[int, int]]] = {key: [] for key in RULES}
    for clause in clauses:
        for key, pattern in COMPILED.items():
            if match := pattern.search(clause.text):
                found[key].append((clause.start + match.start(), clause.start + match.end()))
    return found
