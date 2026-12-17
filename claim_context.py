"""Time and attribution supplied by the user, never by the verdict label."""
from dataclasses import dataclass
from datetime import date, datetime
from email.utils import parsedate_to_datetime


def parse_date(value):
    if not value:
        return None
    if isinstance(value, date):
        return value
    for fmt in ("%Y-%m-%d", "%d-%m-%Y"):
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            pass
    raise ValueError("Invalid claim date")


@dataclass(frozen=True)
class Context:
    when: date | None = None
    speaker: str = ""
    country: str = ""
    cutoff: bool = False

    def __post_init__(self):
        if self.cutoff and not self.when:
            raise ValueError("Set a claim date before restricting evidence.")
        if self.when and self.when > date.today():
            raise ValueError("Claim date cannot be in the future.")

    def fields(self):
        return {"claim_date": self.when.isoformat() if self.when else None,
                "speaker": self.speaker, "country": self.country, "as_of": self.cutoff}

    def query(self, text):
        suffix = " ".join(x for x in (self.speaker[:65], self.country[:40],
                                       self.when.strftime("%B %Y") if self.when else "") if x)
        return (text[:399-len(suffix)] + " " + suffix).strip() if suffix else text

    def allows(self, row):
        if not self.cutoff:
            return True
        value = row.get("published_date") if isinstance(row, dict) else None
        if not isinstance(value, str):
            return False
        try:
            published = date.fromisoformat(value[:10])
        except ValueError:
            try:
                published = parsedate_to_datetime(value).date()
            except (TypeError, ValueError, OverflowError):
                return False
        return published <= self.when
