from dataclasses import dataclass, field

from .state import Draft


@dataclass
class ReportView:
    preview: str = ""
    draft: Draft | None = None
    report_id: str | None = None
    failures: list[dict] = field(default_factory=list)
    _attempt: tuple[str, int] | None = field(default=None, init=False)

    def accept(self, part: dict) -> None:
        if part["ns"]:
            return
        data = part["data"]
        if part["type"] == "values":
            draft = data.get("draft")
            if draft != self.draft:
                self.draft = draft
                self.preview = ""
                self._attempt = None
            self.report_id = data.get("report_id")
        elif part["type"] == "custom" and data["kind"].startswith("preview_"):
            attempt = (data["task_id"], data["attempt"])
            kind = data["kind"]
            if kind == "preview_started":
                self._attempt = attempt
                self.preview = ""
            elif kind == "preview_failed":
                self.failures.append(data)
                if self._attempt == attempt:
                    self._attempt = None
                    self.preview = ""
            elif kind == "preview_delta" and self._attempt == attempt:
                self.preview += data["text"]
