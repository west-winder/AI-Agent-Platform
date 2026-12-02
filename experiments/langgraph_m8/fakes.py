from collections.abc import Iterator

from langchain_core.messages import AIMessage

from .state import Draft, FeedbackDecision, ResearchResult, Source, Style


SAMPLE_TOPIC = "校园屋顶光伏"
OVERVIEW: Source = {
    "id": "PV-01", "title": "校园屋顶示范记录", "finding": "示范组采用并网屋顶光伏。",
    "covers": ["概况"],
}
CORPUS: dict[tuple[str, str], list[Source]] = {
    (SAMPLE_TOPIC, "概况"): [OVERVIEW],
    (SAMPLE_TOPIC, "效果"): [{
        "id": "PV-02", "title": "发电监测台账", "finding": "示范组记录了逐月发电量。",
        "covers": ["效果"],
    }],
    (SAMPLE_TOPIC, "成本"): [OVERVIEW, {
        "id": "PV-03", "title": "示范预算表", "finding": "预算包含安装、并网与维护成本。",
        "covers": ["成本"],
    }],
}


class TransientResearchError(Exception):
    """Fixture retrieval is temporarily unavailable."""


class TransientReportError(Exception):
    """Fixture generation stopped partway through a stream."""


class OfflineRetriever:
    def search(self, topic: str, aspect: str) -> list[Source]:
        return CORPUS.get((topic, aspect), [])


class OfflineModel:
    def research_turn(self, topic: str, pending: list[str], turn: int) -> AIMessage:
        if not pending:
            return AIMessage(content="已完成本轮检索。")
        return AIMessage(content="", tool_calls=[{
            "name": "search_sources", "id": f"search-{turn}",
            "args": {"topic": topic, "aspect": pending[0]},
        }])

    def feedback(self, text: str, current_style: Style) -> AIMessage:
        style = current_style
        if "简洁" in text or "精简" in text:
            style = "concise"
        elif "要点" in text or "分点" in text:
            style = "bullets"
        prefix = "补充资料："
        aspects = []
        if text.startswith(prefix):
            requested = text[len(prefix):].partition("；")[0].replace("、", "，")
            aspects = list(dict.fromkeys(item.strip() for item in requested.split("，") if item.strip()))
        return AIMessage(content="", tool_calls=[{
            "name": FeedbackDecision.__name__, "id": "feedback",
            "args": {"needs_research": bool(aspects), "aspects": aspects, "style": style},
        }])

    def stream_report(
        self, topic: str, research: ResearchResult, style: Style, previous: Draft | None,
    ) -> Iterator[str]:
        title = topic if previous is None else f"{topic}（修订版）"
        if style == "concise":
            yield f"{title}｜摘要\n"
            yield " ".join(f"{source['finding']} [{source['id']}]" for source in research["sources"])
            yield "\n"
        else:
            yield f"{title}\n{'调研要点' if style == 'bullets' else '调研发现'}\n"
            marker = "- " if style == "bullets" else ""
            for source in research["sources"]:
                yield f"{marker}{source['title']}：{source['finding']} [{source['id']}]\n"
        if research["missing_information"]:
            yield f"资料缺失：{'、'.join(research['missing_information'])}。\n"
