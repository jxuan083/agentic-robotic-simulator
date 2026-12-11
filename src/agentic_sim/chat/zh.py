"""Traditional Chinese wording: colour names, counts, questions and executor event reports (fixed templates)."""

from __future__ import annotations

from agentic_sim.task.pick_ref import REF_ZH

NUM = {0: "零", 1: "一", 2: "兩", 3: "三", 4: "四", 5: "五", 6: "六", 7: "七", 8: "八", 9: "九", 10: "十"}
ORD = {**NUM, 2: "二"}   # ordinals: 第二顆, not 第兩顆
CHOICE_ZH = {"return": "放回原位", "place_at": "放到指定位置", "deliver": "照樣送出", "substitute": "換成其他顏色",
             "reduce": "減少數量", "wait": "等補料", "hold": "停住等你取下", "removed": "已取下",
             "cleared": "不是手，繼續"}


def report_line(line: str) -> str:
    """A report as shown: progress lines keep their own [進度] prefix, everything else is a [系統] report."""
    return line if line.startswith("[進度]") else f"[系統] {line}"


class Words:
    def __init__(self, colors_cfg: dict):
        self.cfg = colors_cfg

    def color(self, c: str) -> str:
        return self.cfg.get(c, {}).get("zh", c)

    def item(self, c: str) -> str:
        """'紅色積木'; an object entry (configs/chat.yaml `object: true`, the plush toy) is named by itself."""
        return self.color(c) if self.cfg.get(c, {}).get("object") else f"{self.color(c)}積木"

    def counts(self, d: dict, empty: str = "無") -> str:
        """{'red': 1, 'blue': 2} -> '紅色 1、藍色 2'."""
        items = [(c, n) for c, n in (d or {}).items() if n]
        # the one plush toy is named by itself (12/07: 「柴犬玩偶 1在夾不到的位置」)
        return "、".join(self.color(c) if n == 1 and self.cfg.get(c, {}).get("object") else f"{self.color(c)} {n}"
                         for c, n in items) if items else empty

    def short(self, c: str) -> str:
        """'紅色' -> '紅' (finals wording: 一藍一紅)."""
        z = self.color(c)
        return z[:-1] if z.endswith("色") and len(z) > 1 else z

    def choice(self, q: dict, choice: str, color: str | None = None) -> str:
        if choice == "substitute" and color:
            return f"換成{self.color(color)}"
        return CHOICE_ZH.get(choice, choice)

    # ---- questions -------------------------------------------------------------------------------
    def question(self, q: dict) -> str:
        k = q.get("qkind") or q.get("kind")     # an event carries the question kind as qkind
        if k == "held_item" and "hold" in q.get("options", []):
            return (f"手上的{self.item(q['color'])}，新的需求用不到。手臂不會放回粉盤：要照樣送出，"
                    f"還是停在這裡等你取下？（問題 {q['id']}）")
        if k == "occluded":            # 12/04: a plush at the tray edge, read as a hand, kept the arm waiting
            w = q.get("where") or {}
            tray = {"pink": "粉盤", "beige": "米盤"}.get(w.get("tray"), "托盤")
            at = f"約 ({round(w['xy'][0] * 1000)}, {round(w['xy'][1] * 1000)}) mm、高 {w.get('height_mm')} mm" if w else ""
            return (f"{tray}上方一直有東西擋住（{at}），手臂停著等。是手的話請移開，手臂會自己繼續；"
                    f"如果是倒下的玩偶或其他東西，按「不是手，繼續」。（問題 {q['id']}）")
        if k == "removal":
            return (f"手臂夾著{self.item(q['color'])}停住了，請從夾爪取下，取下後跟我說「取下了」。"
                    f"（問題 {q['id']}）")
        if k == "held_item":
            if "deliver" in q.get("options", []):
                return (f"手上的{self.item(q['color'])}，新的需求用不到。要放回原位、放到其他位置，還是照樣送出？"
                        f"（問題 {q['id']}）")
            return f"放置盤沒有空位放手上的{self.item(q['color'])}。要放回原位，還是放到其他位置？（問題 {q['id']}）"
        cands = q.get("substitute_candidates") or []
        if k == "shortage" and set(q.get("missing") or {}) == {"plush"}:   # 12/07: no colour stands in for the toy
            return (f"還缺{self.item('plush')}。{self.far(q) or '來源盤上沒有看到玩偶。'}"
                    f"補好後選等補料；不要玩偶了就說「不要玩偶了」。（問題 {q['id']}）")
        if k == "shortage" and set(q.get("options", [])) == {"substitute", "wait"} and len(cands) == 1:
            done = "".join(NUM.get(1, "一") + self.short(c) for c in q.get("delivery_sequence") or [])
            missing = "、".join(f"{NUM.get(n, n)}{self.short(c)}" for c, n in (q.get("missing") or {}).items())
            refill = "、".join(self.short(c) for c in (q.get("missing") or {}))
            head = f"{done}已放好，" if done else ""
            return (f"{head}還缺{missing}。{self.far(q)}要換成{self.short(cands[0])}的，還是等你補{refill}？（問題 {q['id']}）")
        if k == "shortage":       # the choices the question really has (the finals: substitute / wait only)
            ways = [w for o, w in (("substitute", "換成其他顏色"), ("reduce", "減少數量"), ("wait", "等補料"))
                    if o in q.get("options", [])]
            gone = self.far(q) or "來源盤已經沒有了。"
            return (f"已交付 {self.counts(q.get('delivered'))}，還缺 {self.counts(q.get('missing'))}，{gone}"
                    f"來源盤剩下：{self.counts(q.get('available'))}。要{'、'.join(ways[:-1]) + '，還是' if len(ways) > 1 else ''}"
                    f"{ways[-1] if ways else '怎麼處理'}？（問題 {q['id']}）")
        return f"{q.get('text', '')}（問題 {q.get('id')}）"

    def far(self, q: dict) -> str:
        """The real arm: blocks of a missing colour outside the safe grasp zone (not tried; 12/02)."""
        far, missed = q.get("out_of_reach") or {}, q.get("missed") or {}
        out = ""
        if far:
            out += f"來源盤的{self.counts(far)}，在夾不到的位置（橘色線外），移到線內再選等補料就會接著夾。"
        if missed:
            out += f"來源盤的{self.counts(missed)}，夾了兩次沒夾到，還在粉盤上；擺正後選等補料會再試。"
        return out

    @staticmethod
    def failure(e: dict) -> str:
        """A failed or unsure skill, said plainly."""
        why = str(e.get("failure_reason") or "")
        skill = e.get("skill")
        if skill == "pick" and why == "missed":
            return "沒夾到（夾爪是空的），重看後再試。"
        if "IK" in why:
            return "手臂到不了這個位置（算不出姿勢）。"   # 12/07: 「換別顆」 for the only plush
        if skill == "observe" and ("Frame" in why or "frame" in why):
            return "相機這次沒拿到畫面，再看一次。"
        name = {"pick": "夾取", "place": "放置", "home": "回停放位", "observe": "看桌面", "hold": "等待取下"}.get(skill, skill)
        state = "沒有完成" if e.get("status") == "failed" else "結果不確定"
        return f"{name}{state}" + (f"（{why}）。" if why else "。")

    # ---- executor events -> reports (None = not reported in the chat) ---------------------------------
    def event(self, e: dict) -> str | None:
        k = e["kind"]
        if k == "baseline":              # 12/11: what lay in the beige tray before the first order counts toward it
            return f"米盤上原本就有 {self.counts(e['counts'])}，算進這次的需求（當作已送達）。"
        if k == "order":
            return f"需求已生效（第 {e['rev']} 版）：{self.counts(e['ledger']['target'])}。"
        if k == "question":
            return self.question(e)
        if k == "observation_unclear":
            return f"看不清來源盤（{e.get('reason') or '視野受遮擋或身分不明'}），先繼續觀測，不提問。"
        if k == "delivered_removed":     # 12/04: taken from the beige tray: the order shows it at once
            return (f"米盤的{self.item(e['color'])}不見了（被拿走），已從送達數扣掉，"
                    f"{'手臂會再補送。' if e.get('need') else '需求不受影響。'}")
        if k == "slot_busy":             # 12/07: blocks on the plush spot; the arm used to pick it and then hold it
            what = "、".join(self.item(c) for c in e.get("colors") or [])
            return f"米盤放{what}的位置上有東西，先不夾。請把那裡清空，手臂會自己再看一次、接著夾。"
        if k == "late_verified":
            return f"再看一次確認了：{self.item(e['color'])}有在米盤，算送達。"
        if k == "not_delivered":
            return f"{self.item(e['color'])}沒有送到（還在備料區），會再夾一次。"
        if k == "block_removed":
            return f"好，{self.item(e['color'])}已取下，手臂放開夾爪繼續。"
        if k == "question_dropped":
            return f"問題 {e['id']} 已取消：新的需求已經用得到手上的積木，會直接送出。"
        if k == "over_delivery":
            if e.get("over", 0) > 0 and e.get("action") == "left_for_operator":
                return (f"放置盤的{self.color(e['color'])}比需求多 {e['over']} 顆，手臂不會夾回。"
                        f"請把多的取走，或改需求把它算進去。")
            if e.get("over", 0) > 0:
                return f"{self.color(e['color'])}多交了 {e['over']} 顆，會從放置盤取回來源盤。"
            return f"{self.color(e['color'])}比需求多 {e['delivered'] - e['target']} 顆（你同意送出的），不取回。"
        if k == "round_time" and e.get("delivered"):
            arm = e["seconds"] - e.get("waited", 0.0)
            mmss = lambda s: f"{int(s // 60)} 分 {round(s % 60)} 秒" if s >= 60 else f"{round(s)} 秒"   # noqa: E731
            return (f"計時：這一輪交付 {e['delivered']} 顆，共 {mmss(e['seconds'])}" +
                    (f"（含待命 {mmss(e['waited'])}）" if e.get("waited") else "") +
                    f"，手臂平均每顆 {round(arm / e['delivered'])} 秒。")
        if k == "waiting_operator":
            return (f"已送出 {e.get('delivered')} 顆，手臂回停放位待命。處理完（例如取走缺料的方塊）後，"
                    f"說「好了，繼續」，或在伺服器終端按 c。")
        if k == "operator_continue":
            return "收到，手臂重新看備料盤後繼續。"
        if k == "task_done":
            seen, led = e.get("placement") or {}, e["ledger"]["delivered"]
            unseen = {c: n - seen.get(c, 0) for c, n in led.items() if n > seen.get(c, 0)}
            return (f"完成：放置盤有 {self.counts(seen)}，確認送達 {self.counts(led)}。"
                    + (f"相機在米盤沒看到：{self.counts(unseen)}（被拿走了，或認不出來）。" if unseen else ""))
        if k == "order_rejected":
            return f"異常：需求沒有套用，帳本維持原樣（{e.get('reason', '')}）。"
        if k == "answer_rejected":
            return "⚠ 這個回答沒有被接受，請從上方問題的選項選一個。"
        if k == "uncertain":
            return f"[進度] ⚠ {self.item(e['color'])}放好了沒有，相機確認不了（{e.get('reason', '')}）。"
        if k == "dropped":
            return "[進度] ⚠ 搬運中積木掉了，重看後再處理。"
        if k == "pick_rejected":
            more = f"另外還有 {e['reachable_left']} 顆夾得到。" if e.get("reachable_left") else ""
            return (f"{REF_ZH.get(e.get('ref'), '')}那顆{self.item(e['color'])}在手臂範圍外，夾不到，"
                    f"已從需求拿掉這一顆。{more}")
        if k == "retrieve_given_up":     # 12/08: the arm kept gripping at the old beige spot; now it stops once
            if e.get("reason") == "not_verified":
                return (f"{self.item(e['color'])}放回粉盤後相機確認不到，不會再從米盤夾它。"
                        f"米盤上如果還有多的{self.item(e['color'])}，請拿走。")
            return (f"{self.item(e['color'])}從米盤取回沒夾到，不再試。"
                    f"米盤上多的{self.item(e['color'])}請拿走，或改需求把它算進去。")
        if k == "block_skipped":
            return (f"[進度] ⚠ {self.item(e['color'])}夾了 {e.get('attempts')} 次都沒夾到，先跳過、改夾別顆"
                    f"（它還在粉盤，俯視圖橘框；擺正後說「看一下桌面」會再試）。")
        if k == "skill_done":      # 12/02: one short line in the motion timeline instead of 「異常：pick 動作失敗（missed）」
            return "[進度] ⚠ " + self.failure(e)
        return None

    # ---- skill progress (what the arm starts doing now; shown with the [進度] prefix) ------------------------
    def progress(self, e: dict) -> str | None:
        """skill_start -> one line about the motion that starts now (fixed templates; None = not shown)."""
        if e.get("kind") == "pick_target":
            where = REF_ZH.get(e.get("ref"), "")
            if e.get("instead_of") is not None:
                return f"{where}那顆{self.item(e['color'])}在手臂範圍外，改夾範圍內{where}那顆，準備夾取…"
            return f"找到{where}那顆{self.item(e['color'])}，準備夾取…"
        if e.get("kind") != "skill_start":
            return None
        sk, why, c = e.get("skill"), e.get("purpose"), e.get("color")
        zc = self.item(c) if c else "積木"
        if sk == "pick":
            if why == "retrieve":
                return f"正在把多交的{zc}從放置盤取回…"
            nth = e.get("nth")
            how = {"act": "用 ACT 模型", "program": "用程式"}.get(e.get("method"), "")   # real arm: which skill
            return f"正在{how}夾取{f'第{ORD.get(nth, nth)}顆' if nth else ''}{zc}…"
        if sk == "place":
            return {"return": f"把{zc}放回原位…", "place_at": f"把{zc}放到指定位置…",
                    "deliver_extra": f"照你的意思，把{zc}送進放置盤…"}.get(why, f"把{zc}放進放置盤…")
        if sk == "observe":
            if why == "watch":           # the idle look every few seconds after the order is done: not shown
                return None
            return "正在觀察備料盤，確認還有哪些積木…"
        if sk == "hold":
            return f"先拿著{zc}，等你決定…"
        if sk == "home":
            return "回到待命位置…"
        return None

    def trays(self, st: dict) -> str:
        """What the D455 saw at the last look: the beige (placement) and pink (storage) trays."""
        if "placement" not in st and "storage" not in st:
            return ""
        return f"相機最近一次看到：米盤 {self.counts(st.get('placement'))}，粉盤 {self.counts(st.get('storage'))}。"

    def status(self, st: dict) -> str:
        """Progress from the ledger (what the executor has verified), then what the camera saw."""
        if not st.get("active"):
            return "目前沒有任務。可以直接說要什麼，例如「我要三顆紅色」。"
        led = st["ledger"]
        parts = [f"訂單 {self.counts(led['target'])}", f"已送達 {self.counts(led['delivered'])}"]
        if led.get("need"):
            parts.append(f"還差 {self.counts(led['need'])}")
        if led.get("over"):
            parts.append(f"多送的要夾回 {self.counts(led['over'])}")
        h = st.get("holding")
        if h:
            parts.append(f"手上拿著{self.color(h['color'])}")
        text = "；".join(parts) + ("。已完成。" if st.get("state") == "done" else "。")
        if st.get("waiting_operator"):
            text += " 手臂在停放位待命，處理完請說「好了，繼續」。"
        elif st.get("state") == "waiting" and led.get("need") and not st.get("question"):
            # 12/11 lab: after 等補料 the arm waited at park in silence, and 「繼續」 said only that it was not on standby
            text += f" 手臂在停放位等補料（{self.counts(led['need'])}），每隔幾秒看一次備料盤，補上就會自己接著夾。"
        if st.get("question"):
            text += " 待回答：" + self.question(st["question"])
        return text + self.trays(st)
