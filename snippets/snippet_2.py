"""
Pre-entrenamiento de un LLM decoder-only a escala "Chinchilla-friendly".

Conceptos ilustrados:
  - Construcción automática de pares (contexto -> siguiente token) sin
    anotación humana: el propio corpus provee la "pregunta" y la "respuesta".
  - Decoder-only Transformer causal (masked self-attention).
  - Bucle de pre-entrenamiento con tracking de loss y perplexity.
  - Relación parámetros <-> tokens al estilo Chinchilla (≈20 tokens/param).

Ejecutar: python chinchilla_pretrain.py
Requisitos: torch>=2.1
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, Dataset


# ---------------------------------------------------------------------------
# 1. Tokenización mínima (whitespace + puntuación básica).
# ---------------------------------------------------------------------------
def simple_tokenize(text: str) -> list[str]:
    """Tokenizer didáctico. En producción se usa BPE/SentencePiece (Hugging Face
    tokenizers o SentencePiece). Aquí basta para que el ejemplo sea autocontenido.
    """
    out, buf = [], []
    for ch in text:
        if ch.isalnum():
            buf.append(ch)
        else:
            if buf:
                out.append("".join(buf).lower())
                buf.clear()
            if ch.strip():
                out.append(ch)
    if buf:
        out.append("".join(buf).lower())
    return out


@dataclass
class Vocab:
    itos: list[str]

    @classmethod
    def build(cls, texts: list[str], min_freq: int = 1) -> "Vocab":
        from collections import Counter
        cnt = Counter(tok for t in texts for tok in simple_tokenize(t))
        toks = ["<pad>", "<bos>", "<eos>", "<unk>"] + [
            t for t, c in cnt.most_common() if c >= min_freq
        ]
        return cls(toks)

    @property
    def stoi(self) -> dict[str, int]:
        return {t: i for i, t in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> list[int]:
        unk = self.stoi["<unk>"]
        return [self.stoi.get(tok, unk) for tok in simple_tokenize(text)]

    def decode(self, ids: list[int]) -> str:
        return " ".join(self.itos[i] for i in ids)


# ---------------------------------------------------------------------------
# 2. Dataset: crea automáticamente los pares (input -> target) desplazando
#    la ventana una posición. Aquí está la magia del pre-entrenamiento:
#    la "pregunta" y la "respuesta" salen del propio corpus.
# ---------------------------------------------------------------------------
class CausalLMDataset(Dataset):
    def __init__(self, ids: list[int], block_size: int) -> None:
        if len(ids) < block_size + 1:
            raise ValueError(
                f"Corpus demasiado pequeño ({len(ids)} tokens) para block_size={block_size}"
            )
        self.ids = torch.tensor(ids, dtype=torch.long)
        self.block_size = block_size

    def __len__(self) -> int:
        return len(self.ids) - self.block_size

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        chunk = self.ids[idx : idx + self.block_size + 1]
        x = chunk[:-1]   # contexto
        y = chunk[1:]    # siguiente token (la "respuesta" que el modelo aprende)
        return x, y


# ---------------------------------------------------------------------------
# 3. Decoder-only Transformer minimal (estilo GPT).
# ---------------------------------------------------------------------------
class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_len: int, dropout: float) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model debe ser divisible por n_heads")
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.dropout = nn.Dropout(dropout)
        # Máscara causal registrada como buffer (no es parámetro).
        mask = torch.triu(torch.ones(max_len, max_len), diagonal=1).bool()
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        # (B, H, T, D)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        att = att.masked_fill(self.causal_mask[:T, :T], float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.dropout(att)
        out = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(out)


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_len: int, dropout: float) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, max_len, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.ln1(x))   # Pre-LN (más estable)
        x = x + self.mlp(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        max_len: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList(
            [Block(d_model, n_heads, max_len, dropout) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        # Weight tying: compartir embedding de entrada y salida.
        self.head.weight = self.tok_emb.weight
        self.max_len = max_len

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx: Tensor, targets: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
        B, T = idx.shape
        if T > self.max_len:
            raise ValueError(f"Secuencia {T} > max_len {self.max_len}")
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x)
        logits = self.head(x)  # (B, T, V)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1)
            )
        return logits, loss


# ---------------------------------------------------------------------------
# 4. Estimación de Chinchilla-optimal: tokens ≈ 20 * parámetros.
# ---------------------------------------------------------------------------
def chinchilla_tokens(n_params: int, ratio: float = 20.0) -> int:
    """Devuelve el número de tokens 'compute-óptimo' para n_params."""
    return int(ratio * n_params)


# ---------------------------------------------------------------------------
# 5. Bucle de pre-entrenamiento.
# ---------------------------------------------------------------------------
@dataclass
class TrainConfig:
    block_size: int = 64
    batch_size: int = 16
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    lr: float = 3e-4
    max_steps: int = 400
    eval_every: int = 50
    seed: int = 0


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model: TinyGPT, loader: DataLoader, device: str) -> tuple[float, float]:
    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            _, loss = model(x, y)
            if loss is not None:
                losses.append(loss.item())
    model.train()
    mean = sum(losses) / max(1, len(losses))
    return mean, math.exp(mean)  # perplexity


def train(corpus: list[str], cfg: TrainConfig = TrainConfig()) -> dict:
    set_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    vocab = Vocab.build(corpus)
    ids: list[int] = []
    for txt in corpus:
        ids.extend(vocab.encode(txt))

    ds = CausalLMDataset(ids, cfg.block_size)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True)

    model = TinyGPT(
        vocab_size=len(vocab),
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
        max_len=cfg.block_size,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    optimal_tokens = chinchilla_tokens(n_params)
    print(f"[info] device={device} | vocab={len(vocab)} | params={n_params:,} "
          f"| Chinchilla-optimal tokens≈{optimal_tokens:,} | "
          f"tokens disponibles={len(ids):,}")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=(0.9, 0.95))
    history: list[tuple[int, float, float]] = []
    step = 0
    t0 = time.time()
    running = 0.0

    while step < cfg.max_steps:
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            _, loss = model(x, y)
            if loss is None:
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # gradient clipping
            opt.step()
            running += loss.item()
            step += 1

            if step % cfg.eval_every == 0:
                tr_loss = running / cfg.eval_every
                running = 0.0
                val_loss, ppl = evaluate(model, loader, device)
                history.append((step, tr_loss, val_loss))
                print(f"  step {step:4d} | train_loss={tr_loss:.3f} "
                      f"| val_loss={val_loss:.3f} | perplexity={ppl:.1f}")

            if step >= cfg.max_steps:
                break

    elapsed = time.time() - t0
    print(f"[done] {step} pasos en {elapsed:.1f}s "
          f"({step / max(elapsed, 1e-6):.1f} step/s)")
    return {
        "model": model,
        "vocab": vocab,
        "history": history,
        "params": n_params,
        "chinchilla_tokens": optimal_tokens,
        "seen_tokens": len(ids),
    }


# ---------------------------------------------------------------------------
# 6. Generación autorregresiva sencilla (top-k sampling).
# ---------------------------------------------------------------------------
@torch.no_grad()
def generate(
    model: TinyGPT,
    vocab: Vocab,
    prompt: str,
    max_new_tokens: int = 30,
    temperature: float = 1.0,
    top_k: int = 20,
    device: str | None = None,
) -> str:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    ctx = torch.tensor([vocab.encode(prompt)], dtype=torch.long, device=device)
    for _ in range(max_new_tokens):
        ctx_cond = ctx[:, -model.max_len:]
        logits, _ = model(ctx_cond)
        logits = logits[:, -1, :] / max(temperature, 1e-5)
        if top_k:
            k = min(top_k, logits.size(-1))
            v, _ = torch.topk(logits, k)
            logits[logits < v[:, [-1]]] = float("-inf")
        probs = F.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1)
        ctx = torch.cat([ctx, nxt], dim=1)
    return vocab.decode(ctx[0].tolist())


# ---------------------------------------------------------------------------
# 7. Demo ejecutable.
# ---------------------------------------------------------------------------
def demo_corpus() -> list[str]:
    return [
        "El cielo es azul y el sol brilla en las tardes claras.",
        "El mar suena fuerte cuando el viento sopla del norte.",
        "Un buen libro abre puertas a mundos desconocidos.",
        "La música acompaña los ratos largos de silencio.",
        "Los pájaros cantan al amanecer entre los árboles del parque.",
        "Aprender transformer requiere práctica y paciencia.",
    ]


if __name__ == "__main__":
    texts = demo_corpus()
    out = train(texts)
    sample = generate(out["model"], out["vocab"], prompt="El cielo es")
    print("\n[generate]", sample)