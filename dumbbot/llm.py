"""A minimal, fast CPU runtime for Qwen2-family chat models (streaming, prompt-prefix reuse).

Only torch, safetensors and tokenizers are needed. Nothing here touches the network.

Full precision on purpose: dynamic int8 was about 1.4x faster but wrecked the model (KL 3.1 against fp32, refusing
harmless questions), and skipping the sensitive layers gave the speed back.
"""
import json
import os
import sys
import threading
from pathlib import Path

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_LEN = 2048


def find_model():
    """Model folder: $DUMB_MODEL, a "model" folder next to the app, then the Hugging Face cache."""
    home = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent.parent
    hub = Path(os.environ.get("HF_HUB_CACHE") or
               Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface") / "hub")
    places = [Path(os.environ["DUMB_MODEL"])] if os.environ.get("DUMB_MODEL") else []
    places.append(home / "model")
    places += sorted((hub / ("models--" + MODEL_ID.replace("/", "--")) / "snapshots").glob("*"))
    need = ("config.json", "tokenizer.json", "model.safetensors")
    return next((p for p in places if all((p / f).exists() for f in need)), None)


def _build(cfg):
    import torch
    import torch.nn.functional as F
    from torch import nn

    dim, heads = cfg["hidden_size"], cfg["num_attention_heads"]
    kv_heads, hd = cfg["num_key_value_heads"], dim // heads

    class Norm(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x):
            return F.rms_norm(x, (dim,), self.weight, cfg["rms_norm_eps"])

    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(dim, heads * hd, bias=True)
            self.k_proj = nn.Linear(dim, kv_heads * hd, bias=True)
            self.v_proj = nn.Linear(dim, kv_heads * hd, bias=True)
            self.o_proj = nn.Linear(heads * hd, dim, bias=False)

        def forward(self, x, pos, cos, sin, mask):
            n = x.shape[1]

            def split(t, count):
                return t.view(1, n, count, hd).transpose(1, 2)

            def rotate(t):
                a, b = t.chunk(2, -1)
                return t * cos + torch.cat((-b, a), -1) * sin

            q = rotate(split(self.q_proj(x), heads))
            self.k[:, :, pos:pos + n] = rotate(split(self.k_proj(x), kv_heads))
            self.v[:, :, pos:pos + n] = split(self.v_proj(x), kv_heads)
            shape = (1, heads, pos + n, hd)
            rep = heads // kv_heads
            k = self.k[:, :, None, :pos + n].expand(1, kv_heads, rep, pos + n, hd).reshape(shape)
            v = self.v[:, :, None, :pos + n].expand(1, kv_heads, rep, pos + n, hd).reshape(shape)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            return self.o_proj(y.transpose(1, 2).reshape(1, n, heads * hd))

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            wide = cfg["intermediate_size"]
            self.gate_proj = nn.Linear(dim, wide, bias=False)
            self.up_proj = nn.Linear(dim, wide, bias=False)
            self.down_proj = nn.Linear(wide, dim, bias=False)

        def forward(self, x):
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn, self.mlp = Attention(), MLP()
            self.input_layernorm, self.post_attention_layernorm = Norm(), Norm()

        def forward(self, x, *a):
            x = x + self.self_attn(self.input_layernorm(x), *a)
            return x + self.mlp(self.post_attention_layernorm(x))

    class Qwen2(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(cfg["vocab_size"], dim)
            self.layers = nn.ModuleList(Block() for _ in range(cfg["num_hidden_layers"]))
            self.norm = Norm()
            self.lm_head = nn.Linear(dim, cfg["vocab_size"], bias=False)

        def forward(self, ids, pos):
            n = ids.shape[1]
            mask = None
            if n > 1:
                mask = torch.ones(n, pos + n, dtype=torch.bool).tril(pos)
            x = self.embed_tokens(ids)
            for layer in self.layers:
                x = layer(x, pos, self.cos[pos:pos + n], self.sin[pos:pos + n], mask)
            return self.lm_head(self.norm(x[:, -1:]))[0, -1]

    return Qwen2()


class LLM:
    def __init__(self, path=None, threads=None):
        path = Path(path) if path else find_model()
        if path is None:
            raise FileNotFoundError(f"{MODEL_ID} was not found on this PC")
        import torch
        from safetensors.torch import load_file
        from tokenizers import Tokenizer

        self.torch = torch
        # Physical cores minus one or two keeps the UI and speech smooth while generating.
        torch.set_num_threads(threads or max(2, min(6, (os.cpu_count() or 4) // 2)))
        cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
        if cfg.get("model_type") != "qwen2":
            raise ValueError(f"unsupported model type {cfg.get('model_type')!r}; this app runs qwen2 models")
        self.tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        with torch.device("meta"):
            model = _build(cfg)
        state = {k.removeprefix("model."): v.float() for k, v in load_file(str(path / "model.safetensors")).items()}
        state.setdefault("lm_head.weight", state["embed_tokens.weight"])
        model.load_state_dict(state, strict=True, assign=True)
        # Rotary tables and key/value caches are not in the checkpoint.
        hd = cfg["hidden_size"] // cfg["num_attention_heads"]
        freq = 1.0 / cfg["rope_theta"] ** (torch.arange(0, hd, 2).float() / hd)
        ang = torch.outer(torch.arange(MAX_LEN).float(), freq)
        ang = torch.cat((ang, ang), -1)
        model.cos, model.sin = ang.cos(), ang.sin()
        for layer in model.layers:
            shape = (1, cfg["num_key_value_heads"], MAX_LEN, hd)
            layer.self_attn.k, layer.self_attn.v = torch.zeros(shape), torch.zeros(shape)
        model.eval()
        self.model = model
        self.stops = {self.tok.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")}
        self._cached = []
        self._lock = threading.Lock()

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def _feed(self, ids):
        """Run only the tokens that differ from what is already in the key/value cache."""
        keep = 0
        for a, b in zip(self._cached, ids[:-1]):
            if a != b:
                break
            keep += 1
        logits = self.model(self.torch.tensor([ids[keep:]]), keep)
        self._cached = list(ids)
        return logits

    def warm(self, prompt):
        with self._lock, self.torch.inference_mode():
            self._feed(self.encode(prompt))

    def stream(self, prompt, max_tokens=48, temperature=0.9, top_k=40, top_p=0.92, repeat=1.12, stop=None):
        """Yield text pieces. Set the optional threading.Event `stop` to cancel."""
        torch = self.torch
        with self._lock:
            ids = self.encode(prompt)
            if len(ids) + max_tokens >= MAX_LEN:
                raise ValueError("prompt is too long")
            out, shown = [], ""
            for _ in range(max_tokens):
                if stop is not None and stop.is_set():
                    break
                with torch.inference_mode():
                    logits = self._feed(ids).clone()
                    if out:
                        seen = torch.tensor(sorted(set(out)))
                        vals = logits[seen]
                        logits[seen] = torch.where(vals > 0, vals / repeat, vals * repeat)
                    if temperature <= 0:
                        nxt = int(logits.argmax())
                    else:
                        vals, where = torch.topk(logits / temperature, top_k)
                        probs = torch.softmax(vals, -1)
                        probs[(probs.cumsum(-1) - probs) > top_p] = 0
                        nxt = int(where[torch.multinomial(probs, 1)])
                if nxt in self.stops:
                    break
                out.append(nxt)
                ids.append(nxt)
                text = self.tok.decode(out)
                # A trailing replacement char means a multi-byte symbol is only half generated.
                if text.endswith("�"):
                    continue
                if "\n" in text:
                    piece = text[len(shown):].split("\n", 1)[0]
                    if piece:
                        yield piece
                    break
                if len(text) > len(shown):
                    yield text[len(shown):]
                    shown = text
