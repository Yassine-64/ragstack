from ragstack.application.metering import MeteredLLM, cost_usd
from ragstack.domain.ports import ChatMessage, Completion


class LLM:
    name = "fake"

    async def complete(self, messages, max_tokens=1024, temperature=0.0):
        self.asked = (max_tokens, temperature)
        return Completion("hi", input_tokens=1000, output_tokens=200)


async def test_the_meter_adds_up_every_call_and_passes_it_through():
    llm = LLM()
    metered = MeteredLLM(llm)
    for _ in range(3):
        reply = await metered.complete([ChatMessage("user", "q")], max_tokens=7, temperature=0.5)
    assert reply.text == "hi" and llm.asked == (7, 0.5) and metered.name == "fake"
    assert (metered.tokens_in, metered.tokens_out) == (3000, 600)
    assert cost_usd(3000, 600) == 0.018
