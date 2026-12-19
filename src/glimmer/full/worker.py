"""Line protocol for the Muse frontend. One Metal thread, fair scheduling."""

import codecs
import json
import os
import queue
import sys
import threading
import time
import traceback
from collections import OrderedDict, deque
from pathlib import Path

from engine import Engine, State, mx, sample, step
from tokenizers import Tokenizer

args = dict(arg[2:].split("=", 1) for arg in sys.argv[1:] if "=" in arg)
root = Path(args["pte"]).parent
limit = int(args["max_session_tokens"])
capacity = int(args.get("prefix_cache_entries", 0))
draft = (
    (int(args.get("dflash_n_draft", 7)) or 15) if args.get("dflash") == "true" else 0
)
vision = os.environ.get("SUSHI_VISION") == "1"
mx.set_cache_limit(2**30)
model = Engine(root, draft, os.environ["SUSHI_STORAGE"])
tok = Tokenizer.from_file(str(root / "tokenizer.json"))
prefixes = OrderedDict()
sessions = {}
cancelled = set()


def send(**data):
    print(json.dumps(data), flush=True)


def prepare(r):
    ids = []
    images = []
    for seg in r.get("prompt_segments", [{"text": r.get("prompt", "")}]):
        if "text" in seg:
            ids.extend(tok.encode(seg["text"], add_special_tokens=False).ids)
        elif "ids" in seg:
            ids.extend(seg["ids"])
        elif "image" in seg and vision:
            from vision import encode

            image = encode(root, seg["image"])
            ids.append(tok.token_to_id("<|image_start|>"))
            images.append((len(ids), image))
            ids.extend([200092] * len(image))
            ids.append(tok.token_to_id("<|image_end|>"))
        elif "video" in seg and vision:
            from vision import video

            for index, (timestamp, features) in enumerate(video(root, seg["video"])):
                ids.append(
                    tok.token_to_id(
                        "<|vid_frame_separator|>" if index else "<|vid_start|>"
                    )
                )
                ids.extend(
                    tok.encode(f"Time: {timestamp:.1f}s", add_special_tokens=False).ids
                )
                images.append((len(ids), features))
                ids.extend([200091] * len(features))
                if len(ids) > limit:
                    raise ValueError("video exceeds context")
            ids.append(tok.token_to_id("<|vid_end|>"))
        else:
            raise ValueError("unsupported prompt segment")
    if not ids or ids[0] != 200000:
        ids.insert(0, 200000)
        images = [(i + 1, x) for i, x in images]
    if min(ids) < 0 or max(ids) >= 202048:
        raise ValueError("token outside vocabulary")
    return ids, images


def generate(r):
    rid = r["request_id"]
    sid = r.get("session_id")

    def emit(**kw):
        send(request_id=rid, **kw)

    start = time.monotonic()
    ids, images = prepare(r)
    budget = r["max_new_tokens"]
    if budget < 0 or r.get("max_new_tokens_is_default"):
        budget = min(limit - len(ids), budget if budget > 0 else limit)
    if len(ids) >= limit or len(ids) + budget > limit:
        emit(
            error="Context length exceeded",
            code="context_length_exceeded",
            context_overflow={
                "prompt_tokens": len(ids),
                "context_length": limit,
                "completion_tokens": max(budget, 0),
            },
        )
        return
    s = State()
    key = tuple(ids)
    if not images:
        for prefix in reversed(prefixes):
            if len(prefix) > s.offset and key[: len(prefix)] == prefix:
                s = prefixes[prefix]
        if sid and sessions.get(sid):
            prefix, last = sessions[sid]
            if key[: len(prefix)] == prefix and last.offset > s.offset:
                s = last
    reused = s.offset
    for i in range(reused, len(ids), 512):
        if rid in cancelled:
            break
        part = ids[i : i + 512]
        emb = None
        for pos, image in images:
            lo = max(pos, i)
            hi = min(pos + len(image), i + len(part))
            if hi > lo:
                if emb is None:
                    emb = mx.fast.rms_norm(model.embedding(mx.array(part)), None, 1e-5)
                emb[lo - i : hi - i] = image[lo - pos : hi - pos]
        s = model.prefill(s, part, emb)
        yield
    if rid not in cancelled and not images:
        if capacity and (
            not sid
            or not sessions.get(sid)
            or args.get("prefix_checkpoint_prompt_end") == "every"
        ):
            prefixes[key] = s
            prefixes.move_to_end(key)
            while len(prefixes) > capacity:
                prefixes.popitem(last=False)
        if sid:
            sessions[sid] = (key, s)
    pre = time.monotonic()
    out = []
    pending = ""
    matched = None
    finish = "length"
    rounds = 0
    rng = mx.random.key(r["seed"])
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    while len(out) < budget and rid not in cancelled:
        rng, k = mx.random.split(rng)
        if not out:
            chunk = [sample(s.scores, r, k).item()]
        else:
            n = min(draft, budget - len(out) - 1)
            s, chunk = step(model, s, out[-1], r, k, n)
            rounds += 1
        for token in chunk:
            out.append(token)
            if token in (200001, 200008) and not r.get("ignore_eos"):
                finish = "stop"
                break
            pending += decoder.decode(bytes_for(token))
            hits = [(pending.find(x), x) for x in r["stop"] if x and x in pending]
            if hits:
                i, matched = min(hits)
                pending = pending[:i]
                finish = "stop"
                break
            hold = max(
                (
                    j
                    for x in r["stop"]
                    for j in range(1, min(len(pending) + 1, len(x)))
                    if pending.endswith(x[:j])
                ),
                default=0,
            )
            if len(pending) > hold:
                emit(token=pending[: len(pending) - hold])
                pending = pending[len(pending) - hold :]
        if finish == "stop":
            break
        yield
    if pending and rid not in cancelled:
        emit(token=pending)
    end = time.monotonic()
    if (
        sid
        and not images
        and rid not in cancelled
        and not matched
        and out
        and s.offset == len(ids) + len(out) - 1
    ):
        sessions[sid] = (key + tuple(out[:-1]), s)
    print(
        f"prefill={len(ids) - reused} cached={reused} output={len(out)} verification_rounds={rounds}",
        file=sys.stderr,
        flush=True,
    )
    emit(
        done=True,
        finish_reason="stop" if rid in cancelled else finish,
        cancelled=rid in cancelled,
        matched_stop=matched,
        generated_token_ids=out,
        prompt_tokens=len(ids),
        completion_tokens=len(out),
        reused_prompt_tokens=reused,
        prefilled_prompt_tokens=len(ids) - reused,
        prefill_ms=(pre - start) * 1000,
        decode_ms=(end - pre) * 1000,
        total_ms=(end - start) * 1000,
    )


alphabet = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
byte_map = {chr(i): i for i in alphabet}
byte_map.update(
    {chr(256 + i): b for i, b in enumerate(x for x in range(256) if x not in alphabet)}
)


def bytes_for(token):
    value = tok.id_to_token(token)
    return value.encode() if token >= 200000 else bytes(byte_map[c] for c in value)


requests = queue.Queue()


def reader():
    for line in sys.stdin:
        requests.put(json.loads(line))
    requests.put(None)


send(
    ready=True,
    multiplexed=True,
    max_named_sessions=int(args["max_sessions"]),
    supports_ignore_eos=True,
    supports_image=vision,
    supports_video=vision,
)
threading.Thread(target=reader, daemon=True).start()
active = deque()
while True:
    if not active or not requests.empty():
        req = requests.get()
        if req is None:
            break
        rid = req["request_id"]
        op = req["op"]
        sid = req.get("session_id")
        if op == "generate":
            active.append((rid, generate(req)))
        elif op == "cancel":
            target = req["target_request_id"]
            if any(i == target for i, _ in active):
                cancelled.add(target)
            send(request_id=rid, cancelled=True)
        elif op == "close":
            existed = sid in sessions
            sessions.pop(sid, None)
            send(request_id=rid, closed=True, existed=existed)
        elif op in ("open", "reset"):
            sessions[sid] = None
            send(request_id=rid, **{"opened" if op == "open" else "reset": True})
        else:
            send(request_id=rid, error="unknown operation")
    if active:
        rid, g = active.popleft()
        try:
            next(g)
            active.append((rid, g))
        except StopIteration:
            cancelled.discard(rid)
        except Exception as e:  # noqa: BLE001 - one failed request must not terminate other sessions
            traceback.print_exc()
            send(request_id=rid, error=str(e))
            cancelled.discard(rid)
