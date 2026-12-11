"""Intent schema, prompt and the checks between the model and the task executor (pure Python).

The model returns one intent (JSON, constrained by INTENT schema):
  order_total  items = the complete new order                    "總共一紅兩藍"
  order_add    items = added to the current order                 "再加一藍"
  order_set    items = only these colours change, others stay     "藍色改成兩顆"
  order_pick   one block named by position (pick_ref)             "我要左上角那顆紅色"
  order_select blocks chosen by a rule over the pink tray (select)  "最左邊那顆" "全部夾完" "除了紅色都要"
  answer       reply to the open question (question_id, choice, substitute_color / xy)
  status       progress question: answered from the ledger only
  clarify      ambiguous: ask back (reply), nothing is sent
  reject       not a task request the system can do (reply)
  stop         emergency stop / halt: pointed to the stop controls (the chat never drives the arm)

plan(intent, state) checks it against the live task state (colours, counts, question id and options) and turns it into
one Action: send a task command, or say something. Nothing the model writes reaches the executor unchecked.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from agentic_sim.task.pick_ref import REF_ZH, REFS, resolve

INTENTS = ("order_total", "order_add", "order_set", "order_pick", "order_select", "answer", "status", "clarify",
           "reject", "stop", "chat")
CHOICES = ("return", "place_at", "deliver", "substitute", "reduce", "wait")
NO_RETURN_CHOICES = ("hold", "removed")     # configs/chat.yaml no_return (the executor's task.yaml no_return)


PICK_RULE = """- order_pick：用位置指定某一顆積木（「我要左上角那顆紅色」「拿最左邊的藍色」「離手臂最近的那顆黃的」）。items 一定要有一項：說到的顏色、數量 1；pick_ref 填位置。沒有說位置（例如「拿兩個藍色積木給我」）就不是 order_pick。
  例：「拿最左邊的藍色」→ {"intent": "order_pick", "items": [{"color": "blue", "count": 1}], "pick_ref": "leftmost", …}。顏色不在色票裡就 reject。位置代號：
  top_left＝左上角，top_right＝右上角，bottom_left＝左下角，bottom_right＝右下角，leftmost＝最左邊，rightmost＝最右邊，farthest＝最遠／最上面／上面那顆，nearest＝最近／離手臂最近／最下面／下面那顆（上下左右照聊天頁的桌面俯視圖：站在手臂後方往前看）。
  位置說法對不上這些（例如「中間那顆」「第三顆」）就 clarify。其他 intent 的 pick_ref 是 null。
- order_select：沒說顏色的挑法，或一次挑好幾顆：「最左邊那顆」「離手臂最近的兩顆」「全部夾完」「粉盤的都要」「除了紅色都要」「隨便兩顆」「藍色全部」。
  select = {"colors": 限定的顏色（沒說就 []）, "except": 不要的顏色, "count": 顆數（「全部／都」填 null）, "ref": 位置代號或 null}。
  例：「最左邊那顆」→ {"intent": "order_select", "select": {"colors": [], "except": [], "count": 1, "ref": "leftmost"}}。
  程式照粉盤上實際的積木挑，米盤放不下也由程式處理，不要自己猜顏色。
"""


CHAT_RULE = """- chat：打招呼、問你是誰、問能做什麼、問桌上或盤子裡有什麼等，不用改需求也不用回答系統問題的話。reply 依目前狀態用一到兩句繁體中文回答，
  數字照「米盤」「粉盤」（相機最近一次看到的）回答，不要編。chat 不能答應任何動作；使用者要手臂做事就用 order_*，看不懂就 clarify。
  「幫我夾紅色」「夾兩顆黃的」是下單（order_total，沒說數量就是 1 顆），不是直接控制手臂。
  目前需求已經完成（還要是空的）時，新說的顏色直接 order_total，不用問原本的要不要保留：米盤上已經有的系統會照算。
  「場景中的顏色」「粉盤」是相機上次看到的，可能已經過時：色票裡的顏色就照樣下單，不要因為沒看到而拒絕或反問（系統取料前會再看一次，沒有就回報缺料）。
"""


NO_RETURN_RULE = """  hold＝停住等人取下／先拿著不要動，removed＝已經取下／拿走了。
"""


def schema(palette: list, max_count: int, pick: bool = False, no_return: bool = False, free_chat: bool = False) -> dict:
    """pick: also the order_pick intent and its pick_ref field (configs/chat.yaml pick_by_position). no_return: also
    the hold / removed answers. free_chat: also the chat intent. All off, the schema is the one the utterance table
    was measured with."""
    s = _schema(palette, max_count)
    if not free_chat:
        s["properties"]["intent"]["enum"].remove("chat")
    if no_return:
        s["properties"]["choice"]["anyOf"][0]["enum"] += list(NO_RETURN_CHOICES)
    if not pick:
        for i, f in (("order_pick", "pick_ref"), ("order_select", "select")):
            s["properties"]["intent"]["enum"].remove(i)
            del s["properties"][f]
            s["required"].remove(f)
    return s


def _schema(palette: list, max_count: int) -> dict:
    nullable_color = {"anyOf": [{"type": "string", "enum": list(palette)}, {"type": "null"}]}
    return {
        "type": "object",
        "properties": {
            "intent": {"type": "string", "enum": list(INTENTS)},
            "items": {"type": "array", "items": {
                "type": "object",
                "properties": {"color": {"type": "string", "enum": list(palette)},
                               # the model may write what was said (e.g. 10); plan() rejects counts above max_count
                               "count": {"type": "integer", "minimum": 0, "maximum": 99}},
                "required": ["color", "count"], "additionalProperties": False}},
            "question_id": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
            "choice": {"anyOf": [{"type": "string", "enum": list(CHOICES)}, {"type": "null"}]},
            "substitute_color": nullable_color,
            "xy": {"anyOf": [{"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                             {"type": "null"}]},
            "pick_ref": {"anyOf": [{"type": "string", "enum": list(REFS)}, {"type": "null"}]},
            "select": {"anyOf": [{"type": "null"}, {
                "type": "object",
                "properties": {"colors": {"type": "array", "items": {"type": "string", "enum": list(palette)}},
                               "except": {"type": "array", "items": {"type": "string", "enum": list(palette)}},
                               "count": {"anyOf": [{"type": "integer", "minimum": 1, "maximum": 99}, {"type": "null"}]},
                               "ref": {"anyOf": [{"type": "string", "enum": list(REFS)}, {"type": "null"}]}},
                "required": ["colors", "except", "count", "ref"], "additionalProperties": False}]},
            "reply": {"type": "string"},
        },
        "required": ["intent", "items", "question_id", "choice", "substitute_color", "xy", "pick_ref", "select",
                     "reply"],
        "additionalProperties": False,
    }


def system_prompt(colors_cfg: dict, max_count: int, pick: bool = False, no_return: bool = False,
                  free_chat: bool = False) -> str:
    """pick: add the order_pick rule (configs/chat.yaml pick_by_position); no_return: the hold / removed answers;
    free_chat: the chat intent. All off, the prompt is the measured one."""
    p = _system_prompt(colors_cfg, max_count)
    if not free_chat:
        p = p.replace(CHAT_RULE, "")
    if not pick:
        p = p.replace(PICK_RULE, "")
    if not no_return:
        p = p.replace(NO_RETURN_RULE, "")
    return p


def _system_prompt(colors_cfg: dict, max_count: int) -> str:
    vocab = "\n".join(f"- {c}: {'、'.join(v['words'])}" for c, v in colors_cfg.items())
    return f"""你是積木分揀機械臂的任務助理。使用者用繁體中文下單、改單、回答問題或詢問進度。
你只負責判斷使用者的意圖，輸出一個 JSON 物件，不控制手臂，也不判斷是否完成（完成與否由系統核對）。

顏色只能用下列代號（左邊）；右邊是使用者可能的說法：
{vocab}
只說「綠」或「綠色」時無法分辨淺綠或深綠，要用 clarify 反問。

intent 規則：
- order_total：使用者給出完整的新需求（「總共…」「我要…」「只要…」「全部改成…」「幫我放…到放置盤」「拿…給我」）。items 列出每個顏色與數量；沒列到的顏色就是不要。把某顏色的積木放進放置盤就是下單，不是直接控制手臂。
- order_add：在原需求上追加（「再加…」「多…」「另外再…」）。items 是追加的數量。
- order_set：只改某些顏色的數量，其他顏色維持（「藍色改成兩顆」「紅的只要一顆」「不要黃色」=黃色 0）。items 只列被改的顏色。
{PICK_RULE}- 「改成兩藍」這類沒說清楚其他顏色是否保留的話：如果目前需求裡還有其他顏色，用 clarify 反問「原本的X色要保留嗎？」；如果目前沒有其他顏色或沒有需求，當作 order_total。
- 使用者回答你的反問時，結合前面的對話決定最後的 order_total／order_set。
- answer：回答系統目前的問題。question_id 填目前問題的 id，choice 從該問題的 options 選：
  return＝放回原位／放回去，place_at＝放到指定位置（要有座標 xy，單位公尺；沒有座標就 clarify），deliver＝照樣送出／還是放進去，
  substitute＝換成別的顏色（substitute_color 填顏色），reduce＝減少數量／不用補了，wait＝等補料。
{NO_RETURN_RULE}- status：詢問進度、數量、狀態（「現在做到哪」「還差幾顆」）。
- clarify：意思不清楚、顏色或數量不確定時反問，reply 寫一句繁體中文的問題。「幾顆」「一些」「多一點」沒有說數字，就是數量不確定。數量照使用者說的填，不要自己改小。
- reject：不是任務需求或系統做不到（例如直接控制手臂往哪裡移動、不在色票裡的顏色、超過 {max_count} 顆），reply 寫一句繁體中文的說明。
- stop：要求立刻停止、急停、暫停手臂。
{CHAT_RULE}數字「一／二／兩／三…」與阿拉伯數字相同。items 在 answer、status、clarify、reject、stop 時是空陣列。
items 依使用者要的放置先後排列；說了「藍色先放」「先放藍色」就把藍色排第一，其他照說的順序。
reply 在 order 與 answer 時可留空字串。只寫用得到的欄位（null、空陣列、空字串可以省略），只輸出 JSON。"""


def state_for_prompt(st: dict, words, trays: bool = False) -> str:
    """The part of the task state the model needs (ledger, holding, open question, colours in the scene); trays
    (free_chat): also the counts the camera saw in the beige (米盤) and pink (粉盤) trays and the standby."""
    led = st.get("ledger") or {}
    q = st.get("question")
    d = {"目前需求": led.get("target", {}), "已核對交付": led.get("delivered", {}), "還要": led.get("need", {}),
         "手上": (st.get("holding") or {}).get("color"), "場景中的顏色": st.get("colors_in_scene", []),
         "目前問題": None if not q else {"id": q["id"], "kind": q["kind"], "options": q["options"],
                                         "說明": words.question(q)}}
    if trays:
        d.update({"米盤": st.get("placement", {}), "粉盤": st.get("storage", {}),
                  "手臂待命等操作者": bool(st.get("waiting_operator"))})
    return json.dumps(d, ensure_ascii=False)


@dataclass
class Action:
    kind: str                          # send / say
    text: str = ""                     # what the chat shows (say) or confirms (send)
    cmd: str | None = None
    args: dict = field(default_factory=dict)
    intent: str = ""
    reply: str = ""                    # for say: ask (asks back, waits for more) / reject (cannot do it) / info
                                       # (status, stop, no open question) / error (could not understand the model)
    followup: str = ""                 # ask for a missing parameter of a chosen disposal: "xy" (place_at) / "color"
    then: list = field(default_factory=list)   # more (cmd, args) sent after this one: 「最左邊那顆藍色和最右邊那顆黃色」


def _items(intent: dict) -> dict:
    out = {}
    for it in intent.get("items") or []:
        out[str(it["color"])] = int(it["count"])
    return out


COLOR_CHARS = "紅藍黃綠橘橙青紫"
NUM_CHARS = "一二兩三四五六七八九十0-9０-９"
VAGUE_COUNT = re.compile(r"幾[顆個]|一些|一點|多一點|若干|些許|幾")
WHOLE_ORDER = re.compile(r"總共|全部|只要|都要|其他|其餘|保留|不要|就好|一共|合計")
CHANGE_TO = re.compile(rf"(^|[^{COLOR_CHARS}色的])改成\s*[{NUM_CHARS}]")
# At the finals standby (real arm, STANDBY_AFTER) these words go on, whatever intent the model picked (not an order)
CONTINUE = re.compile(r"繼續|好了|好囉|可以了|[拿取]走了|處理[好完]|弄好|開始|夾取|完成|ok|OK|go")
# a chat reply promising a motion: the chat never moves the arm, an order does
PROMISE = re.compile(r"(好的|沒問題|馬上|立刻|正在|我來|我會|這就).{0,8}(夾|拿|放|送|搬|移|加快|放慢|減慢|轉|開|關|停|調)")
# a reply claiming a look the program did not take (「我重新確認桌面」): only the 看桌面 tool looks
LOOK_CLAIM = re.compile(r"(重新|再次|已經|幫你|我來|正在).{0,4}(確認|看|掃|檢查|觀察)")
# 12/04 finals semantic test, Q4 both runs: 「把米盤上的藍色拿回來」 became a pick from the pink tray; on the real arm
# nothing comes back out of the beige tray (no_return)
RETRIEVE = re.compile(r"(米盤|放置盤|placement|beige)[^，。,.]{0,10}(拿回|取回|拿出來|收回|退回|放回|拿走|take|bring|put)"
                      r"|(取回|收回|退回)|\b(take|bring|put)\b.{0,20}\bback\b.{0,30}\b(beige|placement)\b",
                      re.IGNORECASE)
# 「幫我泡一杯咖啡」: a request for something else, read as chat and answered politely, never refused (12/04 Q4)
REQUEST = re.compile(r"^\s*(請|麻煩)?\s*(你)?\s*(幫我|幫忙|替我|給我去|去幫|可以幫我|能不能幫我)")
# Program-side guards for phrasings the Q4 model got wrong every time in the finals semantic test (11/30)
ORDINAL = re.compile(rf"第\s*[{NUM_CHARS}]+\s*[顆個]")          # 「第二顆藍色」: not a position the program knows
WHOLE_SET = re.compile(r"全部(都)?(改|換)成|整張|總共|^\s*(我|那)?(就)?只要(?!再|加)")   # 「全部改成一顆紅色」, 「只要兩顆黃色就好」 (「紅色只要兩顆」: red only)
CORRECTION = re.compile(r"^\s*(不對|不是|錯了|搞錯|更正)")
REPLACES_ORDER = re.compile(r"改|換|取消|少")    # 「紅色改成黃色」「藍色換掉」: a change, not 「再送」        # 「不對，是兩顆藍色」: replaces what was just said
MORE = re.compile(rf"[{NUM_CHARS}]\s*[顆個]|再|加|多")
# 「每種顏色各一顆」「各來兩顆」: every colour, said so (the model lists the colours in the scene)
EACH_COLOR = re.compile(rf"每一?[種個樣色]|各[{NUM_CHARS}來拿要放]")
# 「我要四顆，順序都可以」 while the tray holds four, 「全部都要」: everything in the storage tray (take_all)
ALL_WORDS = re.compile(r"全部|全都|全要|全拿|所有|通通|統統|整盤|都要|都拿|都給我")
NOT_ALL = re.compile(r"不要|不用|不拿|取消|別|嗎|[?？]")           # 「全部都不要了」, a question
COUNT_SAID = re.compile(rf"([{NUM_CHARS}]+)\s*[顆個塊]")
ANY_COLOR = re.compile(rf"[{COLOR_CHARS}粉黑白灰棕褐金銀咖]")       # any colour word, also one outside the palette
ASKS_COLOR = re.compile(r"顏色|哪一?種|哪些")
KEEP_Q = "要保留嗎？"       # the program's question about the order's other colours (ambiguity); see asked_context
# While the shortage question is open, an order naming one substitute colour is the answer (answers_shortage)
ADDS = re.compile(r"再|加|多|另外")                              # 「再加一顆黃色」: an order of its own
REPLACES = re.compile(r"剩下|剩餘|缺的|那[顆個]|[改換]成|換|代替|替代|改用")
ZH_NUM = {"一": 1, "二": 2, "兩": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
# position words for a follow-up that only names the colour (「我要最左邊那顆」 → 「藍色」)
REF_WORDS = (("top_left", "左上"), ("top_right", "右上"), ("bottom_left", "左下"), ("bottom_right", "右下"),
             ("leftmost", "最左|左邊"), ("rightmost", "最右|右邊"), ("farthest", "最遠|遠遠|上面|上方"),
             ("nearest", "最近|靠近|下面|下方"))


WAIT_WORDS = re.compile(r"等|補料|wait", re.I)
REDUCE_WORDS = re.compile(r"不用了|不要了|算了|減少|少送|reduce", re.I)
SWAP_WORDS = re.compile(r"換|改|好了|就好|吧|instead|switch|change|use", re.I)
DIGIT = re.compile(r"\d")
REMOVED_WORDS = re.compile(r"取下|拿走|拿下|拿掉|拿開|removed", re.I)


def quick_turn(text: str, st: dict, words, shown=None):
    """What the program can take without the model (12/03 rehearsal: 「換藍色」「黃色好了」 got a status report or a
    refusal). A shortage question on screen: one colour named = substitute it, 「等」 = wait, 「不用了」 = reduce. No
    question, one colour still missing after 「等補料」: 「換成黃色」 swaps it. Returns the model's intent dict (planned
    and checked as usual), a ready Action, or None (the model reads the sentence)."""
    said = said_colors(text, words) - {"plush"}
    if "cyan" in said and "藍綠" in text:
        said -= {"blue"}
    if COUNT_SAID.search(text) or DIGIT.search(text) or ref_in(text) or len(said) > 1:
        return None                      # counts, positions, several colours: an order, the model reads it
    q = st.get("question")
    if q and q.get("kind") == "removal" and REMOVED_WORDS.search(text):   # 12/07: 「取下了」 waited on the model
        return {"intent": "answer", "items": [], "question_id": q["id"], "choice": "removed",
                "substitute_color": None, "xy": None, "reply": ""}
    if q and q.get("kind") == "occluded":     # 「不是手，繼續」「繼續」「好了」: the program answers, not the model
        if CONTINUE.search(text) or "不是手" in text:
            return {"intent": "answer", "items": [], "question_id": q["id"], "choice": "cleared",
                    "substitute_color": None, "xy": None, "reply": ""}
        return None
    if q:
        if q.get("kind") != "shortage" or shown != q["id"]:
            return None
        opts = q.get("options") or []
        base = {"intent": "answer", "items": [], "question_id": q["id"], "choice": None, "substitute_color": None,
                "xy": None, "reply": ""}
        if not said:
            for choice, pat in (("wait", WAIT_WORDS), ("reduce", REDUCE_WORDS)):
                if choice in opts and pat.search(text):
                    return {**base, "choice": choice}
            return None
        c = next(iter(said))
        if "substitute" in opts and c not in (q.get("missing") or {}):
            return {**base, "choice": "substitute", "substitute_color": c}
        return None
    led = st.get("ledger") or {}
    need = {c: n for c, n in (led.get("need") or {}).items() if n}
    waiting = st.get("state") == "waiting" or (st.get("skill") or {}).get("name") == "observe"
    if st.get("active") and len(said) == 1 and len(need) == 1 and waiting and not st.get("holding") \
            and SWAP_WORDS.search(text) and next(iter(said)) not in need:
        c, (m, n) = next(iter(said)), next(iter(need.items()))
        target = dict(led.get("target") or {})
        return Action("send", f"好的，還差的{words.color(m)} {n} 顆改成{words.color(c)}。", "task_order",
                      {"counts": {m: target.get(m, 0) - n, c: target.get(c, 0) + n}, "mode": "set"}, "order_set")
    return None


def refs_in(text: str) -> list:
    """Every position said, in the order said: [(index, ref)]. 「最左邊那顆藍色和最右邊那顆黃色」 -> leftmost, rightmost."""
    found = []
    for ref, w in REF_WORDS:
        for m in re.finditer(w, text):
            if not any(i <= m.start() < j for i, _, j in found):
                found.append((m.start(), ref, m.end()))
    return [(i, r) for i, r, _ in sorted(found)]


def ref_in(text: str) -> str | None:
    for ref, words in REF_WORDS:
        if re.search(words, text):
            return ref
    return None


def carry_pick_ref(intent: dict, text: str, prev: str, words) -> dict:
    """「我要最左邊那顆」 (no colour) then 「藍色」: the model drops the position; the program carries it over when this
    turn names one colour and no position and the previous one named a position and no colour."""
    if not prev or not intent.get("intent", "").startswith("order") or ref_in(text) or said_colors(prev, words):
        return intent
    ref, said = ref_in(prev), said_colors(text, words)
    if ref is None or len(said) != 1:
        return intent
    return {**intent, "intent": "order_pick", "items": [{"color": next(iter(said)), "count": 1}], "pick_ref": ref}


def said_colors(text: str, words) -> set:
    """Colours the user actually said (not the model's items)."""
    low = text.lower()       # English words in lower case: "Red first"
    return {c for c, v in words.cfg.items() if any(w in low for w in v.get("words", []))}


SIMPLE_VERB = re.compile(r"^(請|麻煩)?(你)?(幫我|幫忙|給我|我要|我想要)?(夾|拿|要|來)?(一|1)?[顆個]?$")
SIMPLE_TAIL = re.compile(r"^(的|色)?(積木|方塊)?(給我|過來)?(好了|吧)?[。!！]?$")


def simple_order(text: str, words, context: str = "") -> str | None:
    """The one colour of an order too plain to misread, for when the model refused or asked back anyway: a verb and
    one colour (「幫我夾紅色」「我要一顆藍的」), or just the colour (「深綠」) as the answer to an ask-back whose
    words named no single colour and no count (「幫我夾綠色」 -> 「哪種綠色？」). None otherwise."""
    said = said_colors(text, words)
    if len(said) != 1:
        return None
    c = next(iter(said))
    t = re.sub(r"\s", "", text)
    w = max((w for w in words.cfg[c].get("words", []) if w in t), key=len)
    head, _, tail = t.partition(w)
    if not SIMPLE_VERB.match(head) or not SIMPLE_TAIL.match(tail):
        return None
    if head:
        return c
    asked = re.sub(r"\s", "", context or "")
    return c if asked and len(said_colors(asked, words)) != 1 and not COUNT_SAID.search(asked) else None


def guessed_colors(text: str, intent: dict, st: dict, words, context: str = "") -> set:
    """Colours in the model's order (count > 0) that the user never named: not in this turn, nor in the turns it
    completes (context, see asked_context). 「我要四顆，順序都可以」 came back as one blue, one red and one yellow,
    「我要最左邊那顆」 as a blue one. Not a guess: 「每種顏色各一顆」, and 「再加一顆」 / 「改成兩顆」 while the order has a
    single colour. No text (a caller without the user's words): not judged."""
    if not text:
        return set()
    said = said_colors(text, words)
    got = {c for c, n in _items(intent).items() if n > 0} - said - said_colors(context, words)
    if not got or (EACH_COLOR.search(text) and not said):    # 「紅的跟藍的各來兩顆」 names its colours: only those
        return set()
    in_order = {c for c, n in ((st.get("ledger") or {}).get("target") or {}).items() if n > 0}
    if intent.get("intent") in ("order_add", "order_set") and len(in_order) == 1 and got == in_order:
        return set()
    return got


def said_count(text: str) -> int | None:
    """The one count in the text (「四顆」「4 個」「十二顆」); None when there is none, more than one, or it is not read."""
    found = COUNT_SAID.findall(text)
    if len(found) != 1:
        return None
    n = found[0].translate(str.maketrans("０１２３４５６７８９", "0123456789"))
    if n.isdigit():
        return int(n)
    if len(n) == 2 and n[0] == "十" and n[1] in ZH_NUM:
        return 10 + ZH_NUM[n[1]]
    return ZH_NUM.get(n)


def take_all(text: str, intent: dict, st: dict, words, context: str = "") -> dict | None:
    """The whole storage tray as an order ({colour: count} as last seen there), or None. For a sentence that names no
    colour but still says which blocks: a count equal to everything in the tray (「我要四顆，順序都可以」 with four
    in it), or 「全部都要」. The model cannot do this, it is told the colours in the scene and not the counts: it
    guesses (one of each) or asks which colours. Only when the model read the sentence as a new order, or asked back
    about the colours; never with a question open, a colour or position named, 「不要」, or a follow-up of an ask-back
    that named colours (「紅色還是藍色？」→「都要」 is those two)."""
    k = intent.get("intent")
    tray = {c: int(n) for c, n in (st.get("storage") or {}).items() if n}
    if not text or not tray or st.get("question"):
        return None
    if k != "order_total" and not (k == "clarify" and ASKS_COLOR.search(intent.get("reply") or "")):
        return None
    if said_colors(text, words) or ANY_COLOR.search(text) or "色" in text.replace("顏色", "") \
            or said_colors(context, words) or ref_in(text) or NOT_ALL.search(text) or EACH_COLOR.search(text) \
            or ORDINAL.search(text) or VAGUE_COUNT.search(text):
        return None
    if COUNT_SAID.search(text):
        return tray if said_count(text) == sum(tray.values()) else None
    return tray if ALL_WORDS.search(text) else None


def stock_gap(new: dict, st: dict) -> dict:
    """{colour: (in the storage tray, still to deliver)} for the colours of an order the tray cannot cover, counted
    from the tray as last seen. That is the simulator's truth, or the camera's last look, which may be out of date
    (a restock nobody looked at yet): so this only adds a note to the confirmation and never holds the order back;
    the executor still looks again before it picks and asks when something is really missing. What is delivered and
    what is in the hand count toward the order. Nothing seen in either tray yet: {} (not judged)."""
    tray, placed = st.get("storage") or {}, st.get("placement") or {}
    if not tray and not placed:
        return {}
    delivered = (st.get("ledger") or {}).get("delivered") or {}
    held = (st.get("holding") or {}).get("color")
    out = {}
    for c, n in new.items():
        want = int(n) - int(delivered.get(c, 0))
        have = int(tray.get(c, 0)) + (1 if c == held else 0)
        if want > have:
            out[c] = (have, want)
    return out


def answers_shortage(text: str, q: dict) -> bool:
    """While the shortage question is open, are these words its answer (substitute) and not an order of their own?
    「用黃的」「換成黃色」: yes. 「再加一顆黃色」: no, an addition. With a count, only when it is the missing count and
    the words say it replaces what is missing: 「剩下一顆改成深綠色」 with one block short (as an order it dropped
    the delivered colour and the arm took that block back out of the tray); 「我要一顆黃色」「換成兩顆黃色」 stay orders,
    and so does a change of the whole order (「全部改成一顆深綠色」)."""
    if ADDS.search(text):
        return False
    if not COUNT_SAID.search(text):
        return True
    missing = sum(int(n) for n in (q.get("missing") or {}).values())
    return said_count(text) == missing and bool(REPLACES.search(text)) and not WHOLE_SET.search(text)


def asked_context(prev: str, text: str, intent: str, reply: str, words) -> str:
    """Kept while the system asks back, for the turn that completes this one (「再來幾顆藍色」→「兩顆」): the user's
    words so far and the question itself when it names the colours the answer is about: the model's own either / or
    (「淺綠色還是深綠色？」→「深的」), or the program's 「原本的紅色要保留嗎？」 (→「保留」, which the model may give back
    as the whole order, red included). Any other question the program wrote, or one listing more colours (the palette,
    the tray), names nothing: 「全部都要」 after it is still a guess."""
    either_or = intent == "clarify" and 0 < len(said_colors(reply, words)) <= 2
    own = reply if either_or or (intent == "clarify(guard)" and KEEP_Q in reply) else ""
    return "\n".join(x for x in (prev, text, own) if x)


def plain_reply(reply: str, words) -> str:
    """A model reply shown to the user: colour codes in Chinese; one naming the intents or fields is dropped (the
    caller then shows its own fixed text)."""
    for c in sorted(words.cfg, key=len, reverse=True):
        reply = reply.replace(f"（{c}）", "").replace(f"({c})", "").replace(c, words.color(c))
    return "" if re.search(r"order_|pick_ref|question_id|intent|items", reply) else reply


def ambiguity(text: str, intent: dict, st: dict, words, context: str = "") -> str | None:
    """Program-side guard for the order phrasings the model cannot be trusted with (it guessed in the utterance
    table, or in use): a vague count ("再來幾顆藍色"), "改成兩藍" while the order has other colours (keep them or
    not?), and an order with colours the user never named ("我要四顆，順序都可以": guessed_colors; context is what
    was said while the system was asking back). Returns the question to ask back, or None."""
    if intent.get("intent") not in ("order_total", "order_add", "order_set"):
        return None
    if VAGUE_COUNT.search(text) and not re.search(rf"[{NUM_CHARS}]\s*[顆個]", text.replace("幾", "")):
        return "要幾顆？請說數字，例如「再加兩顆藍色」。"
    target = (st.get("ledger") or {}).get("target") or {}
    # colours the user actually said (not the model's items: it may have filled the others in by guessing)
    named = said_colors(text, words)
    others = [c for c, n in target.items() if n > 0 and c not in named]
    if CHANGE_TO.search(text) and others and not WHOLE_ORDER.search(text) and not WHOLE_SET.search(text):
        keep = "、".join(words.color(c) for c in others)
        return f"原本的{keep}{KEEP_Q}請說「保留{keep}」或「只要…」。"
    if guessed_colors(text, intent, st, words, context):
        seen = words.counts(st.get("storage"), "")       # what the camera (or the simulator) last saw in the tray
        total = sum((st.get("storage") or {}).values())
        return ("要追加哪個顏色、幾顆？" if intent.get("intent") == "order_add" else "要哪些顏色、各幾顆？") + \
            (f"目前看到備料盤有 {seen}（共 {total} 顆）。" if seen else "")
    return None


FIRST = re.compile(r"先(?:放|送|拿|交)?\s*(?P<a>[^，。,\s]{1,4}?)(?:色|的)?(?=[，。,\s]|$)"
                   r"|(?P<b>[^，。,\s]{1,4}?)(?:色|的)?\s*先(?:放|送|拿|交|(?=[，。,\s]|$))"
                   r"|(?P<c>[a-z]+(?: green)?)(?: ones?| blocks?)? first\b|\bfirst (?:the )?(?P<d>[a-z]+(?: green)?)", re.I)


def first_color(text: str, words) -> str | None:
    """The colour the user wants placed first ("藍色先放", "先放藍色", "紅色先", "red first"), from the text itself."""
    for m in FIRST.finditer(text):
        said = (m.group("a") or m.group("b") or m.group("c") or m.group("d") or "").strip().lower()
        for c, v in words.cfg.items():
            if said and any(said == w or said == w.rstrip("色的") for w in v.get("words", [])):
                return c
    return None


EN_NUM = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8}
CLAUSE_SPLIT = re.compile(r"[、，,；;。]|和|跟|與|及|還有|\band\b|\bplus\b", re.I)
NOT_PLAIN = re.compile(r"改|再|加|多|少|不要|另外|總共|共|各|剩|換|只|全部|都|除了|instead|more|less|only|each|all|"
                       r"except|change|remove|another|again", re.I)
ZH_COUNT = re.compile(rf"([{NUM_CHARS}]+)\s*[顆個隻塊]?\s*$")


def _zh_num(n: str) -> int | None:
    n = n.translate(str.maketrans("０１２３４５６７８９", "0123456789"))
    if n.isdigit():
        return int(n)
    if len(n) == 2 and n[0] == "十" and n[1] in ZH_NUM:
        return 10 + ZH_NUM[n[1]]
    return ZH_NUM.get(n)


def explicit_counts(text: str, words) -> dict | None:
    """The order spelled out clause by clause, each one count and one colour (「一隻柴犬，三個深綠，一個紫色」
    「two red and one blue」), in the order said; None when any clause is not that plain, or words that change an
    order are in it (改／再／不要／各…: left to the model and the other guards). 12/04 finals combinations, Q4: in a
    five-part order the plush was dropped, and 「…兩個黃色，黃色先放」 became three yellow."""
    if not text or NOT_PLAIN.search(text):
        return None
    t = FIRST.sub("", text)
    out = {}
    for clause in CLAUSE_SPLIT.split(t):
        low = clause.strip().lower()
        if not low:
            continue
        hits = [(low.find(w), low.find(w) + len(w), c) for c, v in words.cfg.items() for w in v.get("words", [])
                if w and w in low]
        hits = [h for h in hits if not any(o[0] <= h[0] and h[1] <= o[1] and o[1] - o[0] > h[1] - h[0] for o in hits)]
        colors = {c for _, _, c in hits}
        if not colors:
            if re.search(r"[a-z\u4e00-\u9fff]", low) and re.search(rf"[{NUM_CHARS}]|\b(one|two|three)\b", low):
                return None         # a count with no colour (「再一顆」 is caught above): not plain
            continue
        if len(colors) != 1:
            return None
        c = next(iter(colors))
        start = min(h[0] for h in hits)
        head = re.sub(r"^(請|麻煩)?(你)?(幫我|給我|我要|我想要|要|拿|送|夾|i want|give me|please bring|bring)\s*", "",
                      low[:start].strip())
        m = ZH_COUNT.search(head)
        en = re.search(r"\b(a|an|one|two|three|four|five|six|seven|eight|\d+)\s*$", head)
        n = _zh_num(m.group(1)) if m else (EN_NUM.get(en.group(1), None) if en and not en.group(1).isdigit()
                                          else int(en.group(1)) if en else None)
        if n is None:
            tail = ZH_COUNT.search(low[start:]) if re.search(r"[顆個隻塊]", low[start:]) else None
            n = _zh_num(tail.group(1)) if tail else None
        if n is None or c in out:
            return None
        out[c] = n
    return out or None


# ---- the program's own reading of plain sentences (no model: 0 s instead of ~2 s) ----------------------------------
FILLER = re.compile(r"請|麻煩|你|幫我|幫忙|給我|我要|我想要|想要|我還要|要|拿|送|夾|來|放|一下|好了|就好|吧|謝謝|的|"
                    r"積木|方塊|\bi want\b|\bgive me\b|\bplease\b|\bbring\b|\bget me\b|\bi need\b|\band\b|\bplus\b|"
                    r"[、，,；;。.!！\s]|和|跟|與|及|還有|然後")
ADD_HEAD = re.compile(r"^\s*(再來|再加|再給|再|另外再|另外|多來|多加|追加|加)|\b(another|one more|more|also)\b", re.I)
EN_COUNT = r"a|an|one|two|three|four|five|six|seven|eight"


def plain_order(text: str, words) -> tuple | None:
    """("total" / "add", {colour: count}) for a sentence that is nothing but counts and colours (「one blue one red one
    dog」「兩顆藍色一隻狗」「再一隻玩偶」「黃色兩顆」), read by the program; None for anything else (the model reads it).
    12/11 lab: every such order waited ~2 s on the model."""
    if not text or FIRST.search(text) or re.search(r"[?？]|嗎|不|改|換|少|只|全|都|各|剩|除|總|共|位置|那顆|那個|那隻",
                                                     text):
        return None
    low = text.lower().strip()
    mode = "total"
    m = ADD_HEAD.search(low)
    if m:
        mode, low = "add", (low[:m.start()] + " " + low[m.end():])
    alts = sorted(((w.lower(), c) for c, v in words.cfg.items() for w in v.get("words", []) if w), key=lambda x: -len(x[0]))
    color_re = "|".join(re.escape(w) for w, _ in alts)
    num = rf"[{NUM_CHARS}]+|{EN_COUNT}|\d+"
    pair = re.compile(rf"(?P<n1>{num})\s*[顆個隻塊]?\s*(?P<c1>{color_re})(?:色|的)?"
                      rf"|(?P<c2>{color_re})(?:色|的)?\s*(?P<n2>{num})\s*[顆個隻塊]", re.I)
    out, rest, pos = {}, [], 0
    lookup = dict(alts)
    for mm in pair.finditer(low):
        rest.append(low[pos:mm.start()])
        pos = mm.end()
        w, n = (mm.group("c1"), mm.group("n1")) if mm.group("c1") else (mm.group("c2"), mm.group("n2"))
        c = lookup[w.lower()]
        k = EN_NUM.get(n) if n in EN_NUM else _zh_num(n)
        if k is None or c in out:
            return None
        out[c] = k
    rest.append(low[pos:])
    left = FILLER.sub("", "".join(rest))
    return (mode, out) if out and not left else None


ALL_TAKE = re.compile(r"全部|全都|全要|全拿|所有|通通|統統|整盤|都要|都拿|都給我|夾完|拿完|搬完|清空粉盤|全夾|\ball\b|everything",
                      re.I)
ANY_N = re.compile(rf"(隨便|任意|任選|隨意|any)\s*(?P<n>[{NUM_CHARS}]+|{EN_COUNT}|\d+)?", re.I)
DISTINCT = re.compile(r"不同(的)?顏色|不一樣的顏色|顏色不(同|一樣)|各種顏色|different colou?rs?", re.I)
EXCEPT = re.compile(r"除了(?P<x>[^，。,]*?)(以外|之外)?(?=[，。,]|都|全|其他|其餘|$)|(?P<y>[^，。,]*?)以外|\bexcept\b(?P<z>.*)",
                    re.I)


def select_rule(text: str, words) -> dict | None:
    """The select of a sentence the program reads by itself: a position with no colour (「最左邊那顆」「離手臂最近的兩顆」),
    everything (「全部夾完」「粉盤的都要」), everything but some colours (「除了紅色都要」), any n (「隨便兩顆」); None
    for anything else (questions, 不要, an ordinal, a colour with a position: order_pick)."""
    if not text or re.search(r"[?？]|嗎|不要|不用|別|取消|中間|正中|米盤|放置盤|拿回|取回|放回", text) or ORDINAL.search(text):
        return None
    ref, said = ref_in(text), said_colors(text, words)
    m = EXCEPT.search(text)
    exc = said_colors(next(g for g in (m.group("x"), m.group("y"), m.group("z"), "") if g is not None), words) if m else set()
    colors = said - exc
    n = said_count(text)
    anyn = ANY_N.search(text)
    if anyn and anyn.group("n"):
        n = EN_NUM.get(anyn.group("n").lower()) or _zh_num(anyn.group("n"))
    every = bool(ALL_TAKE.search(text)) or bool(exc)
    if DISTINCT.search(text) and not colors and not ref:     # 「給我三顆不同顏色的」: one per colour
        return {"colors": [], "except": sorted(exc), "count": n, "ref": None, "distinct": True}
    if ref and not colors:
        return {"colors": [], "except": sorted(exc), "count": None if every and not n else (n or 1), "ref": ref}
    if every and not ref and (not n or not colors):
        return {"colors": sorted(colors), "except": sorted(exc), "count": n, "ref": None}
    if anyn and n and not colors:
        return {"colors": [], "except": sorted(exc), "count": n, "ref": None}
    return None


def retrieve_rule(text: str, st: dict, words) -> "Action | None":
    """「把米盤的藍色拿回去」 with returns on: one less of that colour in the order (the arm takes it back to the pink
    tray); 「全部拿回去」: every delivered one of it. No colour: what is extra goes back by itself, or ask which."""
    if not RETRIEVE.search(text):
        return None
    led = st.get("ledger") or {}
    target, delivered = dict(led.get("target") or {}), {c: n for c, n in (led.get("delivered") or {}).items() if n}
    said = said_colors(text, words)
    if not said:
        if led.get("over"):
            return Action("say", f"多送的 {words.counts(led['over'])} 手臂會自己夾回粉盤。", intent="order_set",
                          reply="info")
        if not delivered:
            return Action("say", "米盤上目前沒有這次送的東西。", intent="order_set", reply="info")
        return Action("say", f"要把米盤上的哪個拿回粉盤？目前送達 {words.counts(delivered)}。", intent="order_set",
                      reply="ask")
    gone = [c for c in said if not delivered.get(c)]
    if gone:
        return Action("say", f"米盤上沒有這次送的{words.item(gone[0])}。", intent="order_set", reply="info")
    n = said_count(text)
    every = bool(ALL_TAKE.search(text))
    items = {c: max(0, target.get(c, 0) - (delivered[c] if every or n is None and len(said) > 1 else (n or 1)))
             for c in said}
    back = {c: target.get(c, 0) - items[c] for c in said}
    return Action("send", f"好的，把米盤的 {words.counts(back)} 夾回粉盤。", "task_order",
                  {"counts": items, "mode": "set"}, "order_set")


def fast_intent(text: str, st: dict, words) -> "dict | Action | None":
    """What the program reads without the model while no question is open: plain counts and colours, a select rule,
    a take-back with returns on. The result is planned and checked like the model's."""
    if st.get("question"):
        return None
    if not st.get("no_return"):
        act = retrieve_rule(text, st, words)
        if act is not None:
            return act
    sel = select_rule(text, words)
    if sel is not None:
        return {"intent": "order_select", "select": sel, "items": [], "reply": ""}
    one = simple_order(text, words)          # 「我要紅色」「幫我夾藍的」: one of it
    if one is not None:
        return {"intent": "order_total", "items": [{"color": one, "count": 1}], "reply": ""}
    po = plain_order(text, words)
    if po is not None:
        mode, items = po
        return {"intent": "order_add" if mode == "add" else "order_total",
                "items": [{"color": c, "count": n} for c, n in items.items()], "reply": ""}
    return None


def nonplush(counts: dict) -> int:
    return sum(int(n) for c, n in (counts or {}).items() if c != "plush" and n > 0)


def capacity_note(new: dict, st: dict, words) -> str | None:
    """The beige tray holds `capacity` blocks (P1-P4; the plush has its own P0): an order needing more is refused."""
    cap = st.get("capacity")
    if cap and nonplush(new) > cap:
        return (f"米盤只放得下 {cap} 顆積木（柴犬玩偶另有位置），這樣要 {nonplush(new)} 顆，需求沒有改。"
                f"可以先說「把米盤的藍色拿回去」空出位置。")
    return None


def plan_select(sel: dict, st: dict, words, max_count: int, text: str = "") -> Action:
    """Blocks chosen by a rule over the pink tray as the last look saw it: colours / except, a position (ranked the
    way pick_ref resolves it), a count or all; capped to what the beige tray still holds. Positions go out as one pin
    per block (the executor resolves each when it picks); the rest as colour counts."""
    from agentic_sim.task.ledger import Ledger
    from agentic_sim.task.pick_ref import DEFAULT_FRAME, score
    import numpy as np
    k = "order_select"
    sel = sel if isinstance(sel, dict) else {}
    colors = set(sel.get("colors") or []) - {None}
    exc = set(sel.get("except") or [])
    ref = sel.get("ref") if sel.get("ref") in REFS else None
    count = sel.get("count")
    count = int(count) if isinstance(count, (int, float)) and count > 0 else None
    blocks = st.get("storage_blocks")
    if blocks is None:
        return Action("say", "場景裡沒有看過粉盤，先說「看一下桌面」再挑。", intent=k, reply="reject")
    led = st.get("ledger") or {}
    target = dict(led.get("target") or {})
    pool = [b for b in blocks if (not colors or b["color"] in colors) and b["color"] not in exc]
    far = [b for b in pool if not b.get("reachable", True)]
    pool = [b for b in pool if b.get("reachable", True)]
    what = "、".join(words.color(c) for c in sorted(colors)) or "積木"
    if not pool:
        tail = f"（{len(far)} 顆在手臂範圍外）" if far else ""
        return Action("say", f"備料盤裡已經沒有符合的{what}{tail}。", intent=k, reply="reject")
    pan = st.get("pan_xy") or (0.0, 0.0)
    if ref:
        frame = {**DEFAULT_FRAME, **(st.get("pick_frame") or {})}
        centre = np.mean([np.asarray(b["xy"], float) for b in pool], axis=0)
        pool.sort(key=lambda b: -score(b["xy"], ref, frame, pan, centre))
    else:
        pool.sort(key=lambda b: float(np.hypot(b["xy"][0] - pan[0], b["xy"][1] - pan[1])))
    notes = []
    n = len(pool) if count is None else count
    if n > len(pool):
        notes.append(f"粉盤只有 {len(pool)} 顆符合")
        n = len(pool)
    if sel.get("distinct"):          # one per colour, nearest first; the toy is not a colour
        seen_c, uniq = set(), []
        for b in pool:
            if b["color"] != "plush" and b["color"] not in seen_c:
                seen_c.add(b["color"])
                uniq.append(b)
        if n > len(uniq):
            notes.append(f"粉盤只有 {len(uniq)} 種顏色")
        pool, n = uniq, min(n, len(uniq))
    chosen = pool[:n]
    if ref and (target.get("plush") or (led.get("delivered") or {}).get("plush")):   # one toy, in the order already
        chosen = [b for b in chosen if b["color"] != "plush"]
        if not chosen:
            return Action("say", f"{words.color('plush')}已經在需求裡了。", intent=k, reply="info")
    # what is on its way already: delivered, in the hand, being set down (in neither the hand nor the ledger until it
    # is verified: left out, it became an over-delivery and was taken back)
    held = (st.get("holding") or {}).get("color")
    sk = st.get("skill") or {}
    landing = sk.get("color") if (sk.get("name") == "place" and sk.get("purpose") in ("deliver", "deliver_extra")
                                  and not held) else None
    on_way = {}
    for c, m in [(x, 1) for x in (held, landing) if x] + [(c, m) for c, m in (led.get("delivered") or {}).items() if m > 0]:
        on_way[c] = on_way.get(c, 0) + m
    # a position: these blocks on top of the order (one pin each). Otherwise these colours become what is on its way
    # plus what was chosen: everything (no colour said) is the whole order, some colours only change those.
    add = bool(ref) or count is not None
    whole = not add and not colors and not exc
    picked = {b["color"] for b in pool}
    if add:
        base = target
    elif whole:
        base = on_way
    else:
        base = {**{c: m for c, m in target.items() if c not in picked}, **{c: on_way.get(c, 0) for c in picked}}
    cap = st.get("capacity")
    if cap:
        room = cap - nonplush(base)
        keep, used = [], 0
        for b in chosen:
            if b["color"] == "plush":
                keep.append(b)
            elif used < room:
                keep.append(b)
                used += 1
        if len(keep) < len(chosen):
            if not keep:
                return Action("say", f"米盤的 {cap} 格都排滿了，放不下更多積木。可以先說「把米盤的藍色拿回去」空出位置。",
                              intent=k, reply="reject")
            notes.append(f"米盤只放得下 {cap} 顆積木，先送 {len([b for b in keep if b['color'] != 'plush'])} 顆")
        chosen = keep
    counts = {}
    for b in chosen:
        counts[b["color"]] = counts.get(b["color"], 0) + 1
    if add:
        new = Ledger.compose(target, counts, "add")
    else:
        new = {**base}
        for c, m in counts.items():
            new[c] = new.get(c, 0) + m
        if new.get("plush", 0) > 1:       # one toy: on its way already
            new["plush"] = 1
            counts.pop("plush", None)
    over = {c: v for c, v in new.items() if v > max_count}
    if over:
        c = next(iter(over))
        return Action("say", f"一個顏色最多 {max_count} 顆，{words.color(c)}會變成 {over[c]} 顆，需求沒有改。", intent=k,
                      reply="reject")
    note = "（" + "，".join(notes) + "）" if notes else ""
    if ref:
        where = said_where(ref, text)
        acts = [("task_order", {"counts": {b["color"]: 1}, "mode": "add", "pick": {"color": b["color"], "ref": ref}})
                for b in chosen]
        what = f"那顆{words.item(chosen[0]['color'])}" if len(chosen) == 1 else f"的 {words.counts(counts)}"
        act = Action("send", f"好的，夾{where}{what}。{note}", *acts[0], intent=k)
        act.then = acts[1:]
        return act
    head = f"好的，備料盤的 {len(chosen)} 顆都要" if whole and not notes else "好的，從粉盤送"
    if add:
        return Action("send", f"好的，從粉盤送 {words.counts(counts)}。{note}", "task_order",
                      {"counts": counts, "mode": "add"}, k)
    if whole:
        return Action("send", f"{head}{'：' if not notes else ' '}{words.counts(counts)}。{note}", "task_order",
                      {"counts": new, "mode": "total"}, k)
    return Action("send", f"{head} {words.counts(counts)}。{note}", "task_order",
                  {"counts": {c: new[c] for c in picked | set(counts)}, "mode": "set"}, k)


def plan(intent: dict, st: dict, words, max_count: int, text: str = "", keep_delivered: bool = False,
         context: str = "") -> Action:
    """keep_delivered (no_return): once an order is complete, a new full order (「深綠」「要黃藍深綠」) only sets the
    colours it names; what is already in the beige tray still counts instead of becoming an over-delivery that
    nobody takes back. 「總共／全部／只要…」 still replaces the whole order. context: the user's words while the
    system was asking back (asked_context), for guessed_colors."""
    from agentic_sim.task.ledger import Ledger
    # the executor's own no_return (the real arm, always on) as well: 12/04 practice field, configs/chat.yaml no_return
    # off, 「purple one」「one dog」 after a finished order replaced it and every delivered colour was "over"
    keep_delivered = keep_delivered or bool(st.get("no_return"))
    if "intent" not in intent and isinstance(intent.get("chat"), str):
        # 12/11 lab, qwen3.5: 「what are you doing」 came back as {"chat": "<the answer>"}, outside the schema, and the
        # right answer was dropped for 「抱歉，我沒有理解」: read it as the chat intent
        intent = {"intent": "chat", "reply": intent["chat"]}
    k = intent.get("intent")
    reply = (intent.get("reply") or "").strip()[:200]
    led = st.get("ledger") or {}
    target = dict(led.get("target") or {})
    scene = set(st.get("colors_in_scene") or [])
    q = st.get("question")
    ask = lambda t, i=k: Action("say", t, intent=i, reply="ask")          # noqa: E731
    rej = lambda t, i=k: Action("say", t, intent=i, reply="reject")       # noqa: E731
    info = lambda t, i=k: Action("say", t, intent=i, reply="info")        # noqa: E731
    if k not in INTENTS:
        return Action("say", "抱歉，我沒有理解，請換個說法。", intent=str(k), reply="error")
    # 「繼續夾藍色」 at the standby goes on (it is not 「再加一顆」): only a count / 再 / 加 makes it an order
    if st.get("waiting_operator") and CONTINUE.search(text) and \
            (not k.startswith("order") or not said_colors(text, words) or not MORE.search(text)):
        return Action("send", "好的，手臂重新看備料盤後繼續。", "task_continue", {}, "continue")
    reply = plain_reply(reply, words)
    if keep_delivered and RETRIEVE.search(text) and not q:
        return rej("送進米盤的不會再拿回來（實機規則：送出的不收回）。要拿走請直接用手拿，"
                   "下次看桌面時送達數會自動扣掉，需要的話手臂會補送。", "reject(retrieve)")
    if k == "order_select":
        return plan_select(intent.get("select"), st, words, max_count, text)
    tray = take_all(text, intent, st, words, context)
    if tray and "storage_blocks" in st:     # 「全部都要」: every block of the tray, capped to what the beige tray holds
        return plan_select({"colors": [], "except": [], "count": None, "ref": None}, st, words, max_count, text)
    if tray:       # target = the tray, plus what is in the hand, being set down, or delivered (so the need is the tray)
        counts = dict(tray)
        held = (st.get("holding") or {}).get("color")
        # A block just set down is in neither the hand nor the ledger until it is verified: left out, it became an
        # over-delivery and was taken back. Only that one: any other block lying in the placement tray is never
        # entered in the ledger, and an order counting it could not be completed.
        sk = st.get("skill") or {}      # into the placement tray: deliver, or deliver_extra (「照樣送出」 for a held block)
        landing = sk.get("color") if (sk.get("name") == "place" and sk.get("purpose") in ("deliver", "deliver_extra")
                                      and not held) else None
        for c, n in [(x, 1) for x in (held, landing) if x] + [(c, n) for c, n in (led.get("delivered") or {}).items() if n > 0]:
            counts[c] = counts.get(c, 0) + n
        over = [c for c, n in counts.items() if n > max_count]
        if over:
            return rej(f"一個顏色最多 {max_count} 顆，備料盤的{words.color(over[0])}全拿會超過，需求沒有改。",
                       "order_total")
        return Action("send", f"好的，備料盤的 {sum(tray.values())} 顆都要：{words.counts(tray)}。", "task_order",
                      {"counts": counts, "mode": "total"}, "order_total")
    if k in ("order_pick", "clarify") and re.search(r"中間|正中", text) and said_colors(text, words):
        return ask("位置請說左上角、右上角、左下角、右下角、最左邊、最右邊、最遠（最上面）或最近（最下面），"
                   "例如「最左邊那顆藍色」。", "clarify(guard)")
    simple = simple_order(text, words, context) if k in ("reject", "clarify") and not q else None
    if simple:     # 「幫我夾紅色」 after a finished order, 「深綠」 to 「哪種綠色？」: refused / asked again every time (12/02)
        k, intent = "order_set", {**intent, "intent": "order_set", "items": [{"color": simple, "count": 1}]}
    if k == "order_pick" and set(_items(intent)) == {"plush"}:   # one plush: no position to choose (「拿狗狗給我」)
        k, intent = "order_total", {**intent, "intent": "order_total", "items": [{"color": "plush", "count": 1}],
                                    "pick_ref": None}
    said_ref = ref_in(text)          # 「下面那顆」 (no 左／右): the bottom of the map, not a corner
    if k == "order_pick" and said_ref in ("farthest", "nearest") and not re.search(r"左|右", text):
        intent = {**intent, "pick_ref": said_ref}
    if k == "order_pick" and ORDINAL.search(text):
        return ask("位置請說左上角、右上角、左下角、右下角、最左邊、最右邊、最遠或最近，例如「最左邊那顆藍色」。",
                   "clarify(guard)")
    if k == "order_set" and (WHOLE_SET.search(text) or CORRECTION.search(text)):
        k, intent = "order_total", {**intent, "intent": "order_total"}
    if q and q.get("kind") == "shortage" and "substitute" in q.get("options", []) and k.startswith("order") \
            and answers_shortage(text, q):   # 「用黃的」 while the shortage question is open: the answer, not an order
        named = {c for c, n in _items(intent).items() if n > 0}
        cands = q.get("substitute_candidates") or list(q.get("available") or {})
        if len(named) == 1 and next(iter(named)) in cands and next(iter(named)) not in (q.get("missing") or {}):
            k = "answer"
            intent = {**intent, "intent": "answer", "question_id": q["id"], "choice": "substitute",
                      "substitute_color": next(iter(named)), "items": []}
    delivered = {c: n for c, n in (led.get("delivered") or {}).items() if n > 0}
    # 12/02: after a finished order, 「黃藍各1」「藍2」 mean "send these too" (they were read as the whole order:
    # the blue already in the tray counted, only yellow was fetched). 「改成／總共／只要／不要…」 still replace.
    again = (keep_delivered and k in ("order_total", "order_set") and delivered and not led.get("need")
             and not (WHOLE_ORDER.search(text) or WHOLE_SET.search(text) or REPLACES_ORDER.search(text)
                      or CORRECTION.search(text)))
    if again:
        k, intent = "order_add", {**intent, "intent": "order_add"}
    if k in ("order_total", "order_add", "order_set"):
        guard = ambiguity(text, intent, st, words, context)
        if guard:
            return ask(guard, "clarify(guard)")
        items = _items(intent)
        spelled = explicit_counts(text, words) if k in ("order_total", "order_set") else None
        if spelled and spelled != {c: n for c, n in items.items() if n > 0}:
            items = spelled             # the counts as said, not as the model added them up
        if not items:
            return ask(reply or "要哪些顏色、各幾顆？")
        if any(n < 0 or n > max_count for n in items.values()):
            return rej(f"一個顏色最多 {max_count} 顆。")
        if k == "order_add":
            items = {c: n for c, n in items.items() if n > 0}
            if not items:
                return ask("要追加哪個顏色、幾顆？")
            mode, confirm = "add", (f"好的，再送 {words.counts(items)}。" if again else f"好的，追加 {words.counts(items)}。")
        elif k == "order_set":   # only the named colours: sent as mode set, so an order arriving first is kept
            mode = "set"
        else:
            items = {c: n for c, n in items.items() if n > 0}
            mode = "total"
            kept = keep_delivered and delivered and not led.get("need") and not WHOLE_ORDER.search(text)
            if kept:
                mode = "set"
        new = Ledger.compose(target, items, mode)
        if new.get("plush", 0) > 1:
            # one toy on the table (12/04: its delivery was not verified, 「one dog」 again was read as one more and
            # the order wanted two): the order keeps one; the executor settles the unverified one by its next look
            items = dict(items)
            items["plush"] = max(0, items.get("plush", 0) - (new["plush"] - 1))
            if not items["plush"]:
                del items["plush"]
            if (led.get("delivered") or {}).get("plush"):
                note = f"{words.color('plush')}只有一隻，已經送到米盤了。"
            elif target.get("plush"):
                note = f"{words.color('plush')}只有一隻，已經在需求裡，手臂會繼續送（上一次沒確認到的，下次看桌面會再核對）。"
            else:
                note = f"{words.color('plush')}只有一隻，只送一隻。"
            if not any(n > 0 for n in items.values()) and mode == "add":
                return info(note)
            new = Ledger.compose(target, items, mode)
        else:
            note = ""
        over = {c: n for c, n in new.items() if n > max_count}
        if over:
            c = next(iter(over))
            return rej(f"一個顏色最多 {max_count} 顆：{words.color(c)}目前要 {target.get(c, 0)} 顆，"
                       f"這樣會變成 {over[c]} 顆，需求沒有改。")
        full = capacity_note(new, st, words)
        if full:
            return rej(full)
        if mode != "add" and not new:
            return ask("這樣需求就是空的了。要哪些顏色、各幾顆？")
        first = first_color(text, words) if mode == "total" else None
        if first in items:      # placement order follows the ledger's colour order: the named colour goes first
            items = {first: items[first], **{c: n for c, n in items.items() if c != first}}
            new = Ledger.compose(target, items, mode)
        if mode == "total":
            head = "好的，需求改為" if any(target.values()) else "好的，要"    # the first order is not a change
            confirm = f"{head} {words.counts(new)}" + (f"，{words.color(first)}先放。" if first in items else "。")
        elif mode == "set":   # only the change: the order it applies to may differ from what was read (reported later)
            parts = [f"{words.color(c)}改為 {n} 顆" if n else f"不要{words.color(c)}" for c, n in items.items()]
            confirm = f"好的，{'、'.join(parts)}，其他顏色不變。"
            if k == "order_total":     # kept (keep_delivered)
                confirm = f"好的，需求改為 {words.counts(new)}（米盤上已經有的照算）。"
        if note:
            confirm += note
        if keep_delivered:
            dropped = {c: d - new.get(c, 0) for c, d in (led.get("delivered") or {}).items() if d > new.get(c, 0)}
            if dropped:
                confirm += (f"（{words.counts(dropped)} 已經在米盤，手臂不會夾回，請你拿走，"
                            f"或改需求把它算進去。）")
        missing = [c for c, n in items.items() if n > 0 and c not in scene]
        gap = {c: hw for c, hw in stock_gap(new, st).items() if c not in missing}
        if gap:    # said before the arm starts; the order goes out as it is (the tray may have changed since)
            have = "、".join(f"{words.color(c)} {h} 顆" for c, (h, w) in gap.items())
            # 12/08: the red put out after that look was there. One note: with a colour not seen at all as well,
            # 「（取料前會再看一次桌面。）」 before it said the same twice.
            confirm += f"（上次看桌面時備料盤只有{have}，取料前會再看一次桌面；不夠會再問你。）"
        elif missing:
            confirm += "（取料前會再看一次桌面。）"
        return Action("send", confirm, "task_order", {"counts": items, "mode": mode}, k)
    if k == "order_pick":
        if guessed_colors(text, intent, st, words, context):     # 「我要最左邊那顆」: any colour, the one there
            if intent.get("pick_ref") in REFS and "storage_blocks" in st:
                return plan_select({"colors": [], "except": [], "count": said_count(text) or 1,
                                    "ref": intent["pick_ref"]}, st, words, max_count, text)
            return ask("要哪個顏色的那一顆？例如「最左邊那顆藍色」。", "clarify(guard)")
        items = {c: n for c, n in _items(intent).items() if n > 0}
        pc = pick_color(text, items, words) if len(items) > 1 and intent.get("pick_ref") in REFS else None
        if pc:     # 「上面那顆藍色和一顆紫色」 (12/02): that blue by position, the purple as a plain order
            first = refs_in(text)
            ref1 = first[0][1] if first else intent.get("pick_ref")
            act = plan_pick({**intent, "pick_ref": ref1, "items": [{"color": pc, "count": 1}]}, st, words, max_count,
                            target, scene, text)
            if act.kind != "send":
                return act
            rest = {c: n for c, n in items.items() if c != pc}
            # a pick order adds that one block only (the executor refuses more, 12/03): the rest is its own command
            tail = text[first[1][0]:] if len(first) > 1 else ""
            if tail and len(rest) == 1 and sum(rest.values()) == 1:   # 「最左邊那顆藍色和最右邊那顆黃色」: two picks
                c2 = next(iter(rest))
                act2 = plan_pick({**intent, "pick_ref": first[1][1], "items": [{"color": c2, "count": 1}]}, st, words,
                                 max_count, Ledger.compose(target, {pc: 1}, "add"), scene, tail)
                if act2.kind != "send":
                    act.text = act.text.rstrip("。") + f"。{act2.text}"
                    return act
                act.then = [(act2.cmd, act2.args)]
                act.text = act.text.rstrip("。") + "，再" + act2.text.removeprefix("好的，")
                return act
            act.then = [("task_order", {"counts": rest, "mode": "add"})]
            act.text = act.text.rstrip("。") + f"，再加 {words.counts(rest)}。"
            return act
        return plan_pick(intent, st, words, max_count, target, scene, text)
    if k == "answer":
        if not q:
            if st.get("waiting_operator"):
                return info("目前沒有待回答的問題。手臂在停放位待命，處理完請說「好了，繼續」。")
            need = (st.get("ledger") or {}).get("need") or {}
            return info("目前沒有要回答的問題。" + (f"還差 {words.counts(need)}；要換顏色請說「{words.color(next(iter(need)))}改成黃色」"
                                                  f"這樣的句子。" if need else "要改訂單，直接說新的數量。"))
        qid = intent.get("question_id")
        if qid is not None and int(qid) != int(q["id"]):
            return ask(f"問題 {qid} 已經過期，目前的問題是：{words.question(q)}")
        choice = intent.get("choice")
        if choice not in q["options"]:
            return ask("沒有這個選項。" + words.question(q))
        args = {"id": int(q["id"]), "choice": choice}
        if choice == "substitute":
            c = intent.get("substitute_color")
            if not c:
                return Action("say", "要換成哪個顏色？", intent=k, reply="ask", followup="color")
            if c not in scene:
                return rej(f"場景中沒有{words.item(c)}，請換別的顏色。")
            cands = q.get("substitute_candidates")
            if cands is not None and c not in cands:     # the executor would refuse it after a 「好的」 (12/03)
                ok = "、".join(words.color(x) for x in cands) or "沒有"
                return ask(f"{words.item(c)}不能拿來替代（備料盤沒有可以夾的）。可以換：{ok}；或選「等補料」。")
            args["color"] = c
        if choice == "place_at":
            xy = intent.get("xy")
            pa = intent.get("place_at")      # 12/04 Q4: {"place_at": {"x": 0.3, "y": 0.05}} instead of xy
            if not xy and isinstance(pa, dict) and {"x", "y"} <= set(pa):
                xy = [pa["x"], pa["y"]]
            elif not xy and isinstance(pa, (list, tuple)):
                xy = list(pa)
            if not xy or len(xy) != 2:       # the two numbers said (「放到 0.30, 0.05 的位置」)
                nums = re.findall(r"-?\d+(?:\.\d+)?", text)
                xy = nums if len(nums) == 2 else xy
            try:
                xy = [float(xy[0]), float(xy[1])] if xy and len(xy) == 2 else None
            except (TypeError, ValueError):
                xy = None
            if not xy or len(xy) != 2:
                return Action("say", "要放到哪裡？請給桌面座標（公尺），例如 0.30 0.05。", intent=k, reply="ask",
                              followup="xy")
            args["xy"] = [float(xy[0]), float(xy[1])]
        return Action("send", f"好的，{words.choice(q, choice, args.get('color'))}。", "task_answer", args, k)
    if k == "status":
        return info(words.status(st))
    if k == "stop":
        return info("聊天不負責停止手臂。要立刻停下請按模擬器面板的 Pause（或 P 鍵），"
                    "要結束任務請執行 tools/task.py stop。")
    if k == "clarify":
        return ask(reply or "可以再說清楚一點嗎？")
    if k == "chat":
        if REQUEST.search(text) and not said_colors(text, words):      # the plush counts as said too
            return rej("這個我做不到：我只能分揀桌上的積木和柴犬玩偶。要手臂做事請直接下單，例如「我要一顆紅色」。")
        if not reply or PROMISE.search(reply) or LOOK_CLAIM.search(reply):
            return rej("這個我做不到。要手臂做事請直接下單，例如「我要一顆紅色」；問進度可以說「現在做到哪？」。")
        return info(reply)
    return rej(reply or "這個要求我做不到。")


def pick_color(text: str, items: dict, words) -> str | None:
    """The colour the position words point at: the one named first after them (「上面那顆藍色和一顆紫色」 -> blue)."""
    t = re.sub(r"\s", "", text)
    m = next((re.search(w, t) for _, w in REF_WORDS if re.search(w, t)), None)
    if not m:
        return None
    at = {}
    for c in items:
        for w in words.cfg[c].get("words", []):
            i = t.find(w, m.end())
            if i >= 0:
                at[c] = min(at.get(c, i), i)
    return min(at, key=at.get) if at else None


def said_where(ref: str, text: str) -> str:
    """The position as the user said it: 「最上面」 stays 最上面 (it is the farthest on the map) — 12/02 「最上面那顆
    藍色」 was confirmed as 「最遠那顆」 and sounded misheard."""
    for r, w in (("farthest", r"最上面|上面|上方"), ("nearest", r"最下面|下面|下方")):
        m = re.search(w, text or "")
        if ref == r and m:
            return m.group(0)
    return REF_ZH[ref]


def plan_pick(intent: dict, st: dict, words, max_count: int, target: dict, scene: set, text: str = "") -> Action:
    """One block named by position. Answered early from the task's block list when the task exposes one (missing
    colour, out of reach, words that fit two blocks); the executor checks again when it picks (pick_rejected)."""
    from agentic_sim.task.ledger import Ledger
    k = "order_pick"
    items = {c: n for c, n in _items(intent).items() if n > 0}
    ref = intent.get("pick_ref")
    if len(items) != 1 or ref not in REFS:
        return Action("say", "要哪個顏色、哪個位置的那一顆？例如「左上角那顆紅色」。", intent=k, reply="ask")
    c = next(iter(items))
    name, where = words.color(c), said_where(ref, text)
    if c not in scene:
        return Action("say", f"場景裡沒有{words.item(c)}。", intent=k, reply="reject")
    ok_text = f"好的，夾{where}那顆{name}。"
    if "storage_blocks" in st:
        blocks = [b for b in st["storage_blocks"] if b["color"] == c]
        if not blocks:
            return Action("say", f"備料盤裡已經沒有{words.item(c)}了。", intent=k, reply="reject")
        # 12/04 practice field: two blues level on the left were asked back (「說清楚一點好嗎？例如『最左邊那顆藍色』」,
        # the words just said) and the out-of-reach one was dropped. Now a near-tie takes the best-scoring block (the
        # executor does the same) and an out-of-reach block gives way to the one the words mean among the reachable.
        best, _ = resolve(blocks, ref, st.get("pick_frame"), st.get("pan_xy") or (0.0, 0.0))
        if not best["reachable"]:
            if not any(b["reachable"] for b in blocks):
                return Action("say", f"{where}那顆{name}在手臂範圍外，夾不到，其他{name}也都夾不到。", intent=k,
                              reply="reject")
            ok_text = f"好的。{where}那顆{name}在手臂範圍外，改夾手臂範圍內{where}那顆{name}。"
    new = Ledger.compose(target, {c: 1}, "add")
    full = capacity_note(new, st, words)
    if full:
        return Action("say", full, intent=k, reply="reject")
    if new.get(c, 0) > max_count:
        return Action("say", f"一個顏色最多 {max_count} 顆，{name}已經要 {target.get(c, 0)} 顆，需求沒有改。",
                      intent=k, reply="reject")
    return Action("send", ok_text, "task_order",
                  {"counts": {c: 1}, "mode": "add", "pick": {"color": c, "ref": ref}}, k)
