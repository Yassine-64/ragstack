"""What LLM calls cost. Every place that turns tokens into dollars uses the same prices."""

from __future__ import annotations

from ragstack.domain.ports import LLM, ChatMessage, Completion

# ponytail: flat prices for the models we actually use; replace with a table when models multiply
_USD_PER_MTOK = {"in": 3.0, "out": 15.0}


def cost_usd(tokens_in: int, tokens_out: int) -> float:
    return (tokens_in * _USD_PER_MTOK["in"] + tokens_out * _USD_PER_MTOK["out"]) / 1e6


class MeteredLLM:
    """An LLM that adds up the tokens of every call, for work that is reported as a whole, like indexing."""

    def __init__(self, llm: LLM) -> None:
        self.llm = llm
        self.name = llm.name
        self.tokens_in = self.tokens_out = 0

    async def complete(
        self, messages: list[ChatMessage], max_tokens: int = 1024, temperature: float = 0.0
    ) -> Completion:
        reply = await self.llm.complete(messages, max_tokens, temperature)
        self.tokens_in += reply.input_tokens
        self.tokens_out += reply.output_tokens
        return reply
