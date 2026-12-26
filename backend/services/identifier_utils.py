import re


def has_identifier_name_hint(column_name: object) -> bool:
    """Return whether a column name contains a recognized identifier term."""
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(column_name))
    name_tokens = set(re.findall(r"[a-z0-9]+", name.lower()))
    identifier_terms = {
        "id",
        "uuid",
        "guid",
        "identifier",
        "identifiers",
        "key",
        "serial",
        "token",
    }
    return bool(name_tokens & identifier_terms)
