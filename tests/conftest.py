import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from support_agent import policies
from support_agent.graph import Agent, Route
from support_agent.shop import Shop


class Scripted:
    """A language model that says what the test tells it to say, and remembers what it was shown."""

    def __init__(self, intent="policy", *texts):
        self.intent, self.texts, self.seen = intent, list(texts), []

    def with_structured_output(self, schema, include_raw):
        outer = self

        class Sorter:
            def invoke(self, messages):
                outer.seen.append(messages)
                if isinstance(outer.intent, Exception):
                    raise outer.intent
                route = Route(intent=outer.intent) if outer.intent else None
                return {"parsed": route, "raw": AIMessage("")}

        return Sorter()

    def invoke(self, messages):
        self.seen.append(messages)
        text = self.texts.pop(0) if self.texts else "NOT FOUND"
        if isinstance(text, Exception):
            raise text
        return AIMessage(text)


def by_words(question: str) -> list[Document]:
    """A search without a model download: count the words that a section shares with the question."""
    words = set(question.lower().split())
    return sorted(policies.load(), key=lambda d: -len(words & set(d.page_content.lower().split())))[:5]


@pytest.fixture
def desk():
    def make(intent="policy", *texts, shop=None, saver=None):
        model = Scripted(intent, *texts)
        agent = Agent(shop or Shop(), model, saver or InMemorySaver(), search=by_words)
        agent.model = model
        return agent

    return make
