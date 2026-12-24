"""The student's memory, kept outside the LLM as text, and the log of every operation on it.

Three stores (work, short, long) hold items. An item belongs to one knowledge component (KC):
  id       identifier used in prompts and in the log
  kc       the knowledge component
  account  the student's own first-person account of the KC (plain language, no labels or numbers)
  history  learning episodes, [{"day": int, "how": str}, ...]
An operation takes effect only if the card that requests it is allowed to perform it.
"""

from __future__ import annotations

import copy

STORES = ("work", "short", "long")
OPS = {"read", "write", "rewrite", "append_history", "move", "recall", "answer"}


class Memory:
    def __init__(self, m0: dict | None = None, day: int = 0):
        mem = copy.deepcopy(m0 or {})
        self.stores = {s: mem.get(s, []) for s in STORES}
        self.day = day
        self.audit: list[dict] = []  # every attempted operation, accepted or not
        self._n = 100

    # ---------------------------------------------------------------- access
    def items(self, stores=("short", "long")) -> list[dict]:
        return [it for s in stores for it in self.stores[s]]

    def find(self, item_id):
        """(store, item) of an id, or (None, None)."""
        for s, items in self.stores.items():
            for it in items:
                if it["id"] == item_id:
                    return s, it
        return None, None

    def by_kc(self, kc) -> list[dict]:
        return [it for it in self.items() if it["kc"] == kc]

    def snapshot(self) -> dict:
        return copy.deepcopy(self.stores)

    def _new_id(self) -> str:
        self._n += 1
        return f"k{self._n}"

    # ---------------------------------------------------------------- what the LLM sees
    @staticmethod
    def render_item(it, store=None) -> str:
        hist = "\n".join(f"    - day {h['day']}: {h['how']}" for h in it.get("history", [])) or "    (none)"
        head = f"[{it['id']}] KC: {it['kc']}" + (f" | store: {store}-term" if store else "")
        return f'{head}\n  account (in the student\'s own words):\n    "{it["account"]}"\n  history:\n{hist}'

    def render(self, items=None) -> str:
        items = self.items() if items is None else items
        return "\n".join(self.render_item(it, self.find(it["id"])[0]) for it in items) or "(no items)"

    # ---------------------------------------------------------------- operations
    def apply(self, op: dict, allowed: set, card_id: str, slot: str, event_desc: str = "") -> bool:
        """Apply one operation requested by a card and log it. Returns whether it was accepted."""
        name = op.get("op")
        entry = {"day": self.day, "card": card_id, "slot": slot, "op": op, "event": event_desc[:200]}
        self.audit.append(entry)
        try:
            if name not in allowed or name not in OPS:
                raise ValueError(f"operation {name} not allowed for card {card_id}")
            if name == "write":
                self._write(op, entry)
            elif name == "rewrite":
                self._rewrite(op, entry)
            elif name == "append_history":
                self._existing(op)["history"].append({"day": self.day, "how": str(op.get("how", "learning episode"))})
            elif name == "move":
                self._move(op)
            else:
                raise ValueError(f"{name} is not a memory-changing operation")
        except Exception as e:  # noqa: BLE001  (a malformed operation must never stop a simulation)
            entry.update(accepted=False, reason=str(e))
            return False
        entry["accepted"] = True
        return True

    def _existing(self, op) -> dict:
        _, it = self.find(op.get("item"))
        if it is None:
            raise ValueError("no such item")
        return it

    def _write(self, op, entry):
        kc, account = op.get("kc"), str(op.get("account", "")).strip()
        if not kc or not account:
            raise ValueError("write needs kc and account")
        if self.by_kc(kc):  # one item per KC: writing to a known KC rewrites its account
            it = self.by_kc(kc)[0]
            entry["before"] = it["account"]
            it["account"] = account
        else:
            it = {"id": self._new_id(), "kc": kc, "account": account, "history": []}
            self.stores["short"].append(it)
            entry["created"] = it["id"]
        if op.get("how"):
            it["history"].append({"day": self.day, "how": str(op["how"])})
        entry["after"] = it["account"]

    def _rewrite(self, op, entry):
        it, account = self._existing(op), str(op.get("account", "")).strip()
        if not account:
            raise ValueError("rewrite needs an account")
        entry["before"], entry["after"] = it["account"], account
        it["account"] = account
        if op.get("how"):
            it["history"].append({"day": self.day, "how": str(op["how"])})

    def _move(self, op):
        store, it = self.find(op.get("item"))
        to = op.get("to", "long")
        if it is None or to not in ("short", "long") or store == to:
            raise ValueError("bad move")
        self.stores[store].remove(it)
        self.stores[to].append(it)
