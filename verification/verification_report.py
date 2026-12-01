"""Result of a verification run. Never stores a full sensitive value."""
from dataclasses import dataclass, field


def mask(value: str) -> str:
    return value[:2] + "*" * max(0, len(value) - 2)


@dataclass(frozen=True)
class Finding:
    page: int           # 1-based; 0 means the whole document
    check: str
    detail: str


@dataclass
class VerificationReport:
    findings: list = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.findings

    def add(self, page: int, check: str, detail: str) -> None:
        finding = Finding(page, check, detail)
        if finding not in self.findings:
            self.findings.append(finding)

    def rows(self) -> list:
        return [{"Page": f.page, "Check": f.check, "Detail": f.detail} for f in self.findings]
