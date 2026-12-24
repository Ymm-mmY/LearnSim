"""An offline stand-in for the LLM: replies are produced by a function, and every prompt is kept."""

import json
from unittest import mock


class StubLLM:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def __call__(self, messages, **settings):
        self.calls.append((messages, settings))
        r = self.reply(messages)
        return {"content": r if isinstance(r, str) else json.dumps(r), "usage": None, "finish_reason": "stop"}

    def installed(self):
        """Replaces the LLM wherever learnsim calls it."""
        import learnsim.baselines
        import learnsim.judge
        import learnsim.operators

        patches = [mock.patch.object(m, "chat", self) for m in (learnsim.baselines, learnsim.judge, learnsim.operators)]
        return _All(patches)

    def prompts(self):
        return ["\n".join(m["content"] for m in messages) for messages, _ in self.calls]


class _All:
    def __init__(self, patches):
        self.patches = patches

    def __enter__(self):
        for p in self.patches:
            p.start()

    def __exit__(self, *exc):
        for p in self.patches:
            p.stop()
