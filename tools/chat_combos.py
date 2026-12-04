#!/usr/bin/env python3
"""Random finals order combinations for tools/chat_eval.py: 1-4 colours with counts 1-3, the plush in about a third,
「X 先放」/ "X first" in about a third, Chinese and English phrasings. Every case is a first order (mode total) on a
table holding every colour; the placement order said is checked separately from <out>.first.json.

  uv run tools/chat_combos.py 100 2026 outputs/chat/combos.yaml          # cases, seed, table
  uv run tools/chat_eval.py --finals --table outputs/chat/combos.yaml --out outputs/chat/eval-combos

12/04 (Ollama qwen3.5 9B Q4_K_M): 78/80 before the explicit-count guard (agentic_sim.chat.intent.explicit_counts),
then 100/100 on a new seed, the first colour right in 29/29.
"""

import json, random, sys
import yaml

rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 1204)
ZH = {"red": ["紅色", "紅的"], "yellow": ["黃色", "黃的"], "blue": ["藍色", "藍的"], "dark_green": ["深綠色", "深綠"],
      "light_green": ["淺綠色", "淺綠"], "purple": ["紫色", "紫的"], "cyan": ["青色"], "orange": ["橘色", "橘的"]}
EN = {"red": "red", "yellow": "yellow", "blue": "blue", "dark_green": "dark green", "light_green": "light green",
      "purple": "purple", "cyan": "cyan", "orange": "orange"}
NUM = {1: "一", 2: "兩", 3: "三"}
ENUM = {1: "one", 2: "two", 3: "three"}
PLUSH_ZH = ["狗狗", "柴犬", "柴犬玩偶", "玩偶"]
PLUSH_EN = ["dog", "shiba", "plush"]
colors = list(ZH)
storage = {c: 3 for c in colors} | {"plush": 1}
preset = {"active": False, "colors_in_scene": colors + ["plush"], "storage": storage,
          "ledger": {"revision": 0, "target": {}, "delivered": {}, "need": {}, "over": {}}}
cases, firsts = [], {}
for i in range(int(sys.argv[1]) if len(sys.argv) > 1 else 60):
    k = rng.choice([1, 2, 2, 3, 3, 4])
    cs = rng.sample(colors, k)
    counts = {c: rng.choice([1, 1, 2, 3]) for c in cs}
    plush = rng.random() < 0.3
    english = rng.random() < 0.25
    first = rng.choice(cs + ["plush"] if plush else cs) if rng.random() < 0.35 else None
    if english:
        parts = [f"{ENUM[n]} {EN[c]}" for c, n in counts.items()]
        if plush:
            parts.insert(rng.randrange(len(parts) + 1), f"one {rng.choice(PLUSH_EN)}")
        text = rng.choice(["{}", "I want {}", "give me {}", "please bring {}"]).format(
            ", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0])
        if first:
            text += f", {EN.get(first, 'the dog') if first != 'plush' else 'the dog'} first"
    else:
        unit = rng.choice(["顆", "個"])
        parts = [f"{NUM[n]}{unit}{rng.choice(ZH[c])}" for c, n in counts.items()]
        if plush:
            parts.insert(rng.randrange(len(parts) + 1), f"一隻{rng.choice(PLUSH_ZH)}")
        sep = rng.choice(["、", "和", "，", "跟"])
        body = sep.join(parts)
        text = rng.choice(["我要{}", "{}", "給我{}", "幫我拿{}", "請送{}"]).format(body)
        if first:
            text += f"，{rng.choice(ZH[first]) if first != 'plush' else '狗狗'}先放"
    want = dict(counts) | ({"plush": 1} if plush else {})
    cases.append({"group": "combo", "preset": "allc", "text": text, "expect": "send",
                  "command": {"cmd": "task_order", "mode": "total", "counts": want}})
    if first:
        firsts[text] = first
yaml.safe_dump({"presets": {"allc": preset}, "cases": cases}, open(sys.argv[3], "w"), allow_unicode=True, sort_keys=False)
json.dump(firsts, open(sys.argv[3] + ".first.json", "w"), ensure_ascii=False, indent=1)
print(len(cases), "cases,", len(firsts), "with a first colour")
