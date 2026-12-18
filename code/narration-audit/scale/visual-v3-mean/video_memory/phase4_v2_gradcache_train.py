"""Phase 4 v2 Trainer: Video-Grouped Batching + Exact GradCache + FSDP (2xA100-80GB).

Key upgrades over phase4_a100_train.py:
- Video-Grouped Batching: 1 video (up to max_chunks=64) + K QAs sharing the full video memory bank.
- Variable-length all_gather_varlen_kv: zero fake negatives (pad -> all_gather -> slice by true M_local).
- Exact GradCache: Step 1 no_grad Writer -> Reader backward -> Step 2 micro-chunk Writer backward
  with FSDP lockstep (all_reduce MAX iters + 1-chunk dummy for shorter videos) and no_sync().
- Stage 0 speedup: cache writer tokens in Step 1 when train_writer=False, skip redundant Writer pass.
- Narrow-annotation Ignore Buffer: mask ±1 adjacent chunks around gold_chunk_ids in access_loss softmax
  with explicit `ignore_mask = ignore_mask & (~positives)` NaN protection.
- Standard PyTorch FP32 AdamW (fused=True) with BF16 mixed precision (FP32 master weights & states).
- 4-Stage SFT (Stage 0: mem_*+embed_conv -> Stage 1: +Writer -> Stage 2: +CE -> Stage 3: +Reader),
  strictly keeping ce=1.0, access=0.1 in Stages 2-3.
"""

import argparse
import hashlib
from functools import partial
from itertools import islice
import random
from collections import defaultdict
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
from datetime import timedelta
from importlib.metadata import version
import time

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoModel, AutoProcessor, Qwen3VLForConditionalGeneration
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLTextDecoderLayer,
    Qwen3VLVisionAttention,
    Qwen3VLVisionBlock,
    Qwen3VLVisionPatchEmbed,
    apply_rotary_pos_emb_vision,
)

if __package__:
    from .phase4_checkpoint import bind_optimizer_layout, load_weights, restore_training, save_checkpoint, validate_launch
    from .phase4_model_compat import remove_reader_visual
    from .phase4_video_inputs import chunk_video_metadata, resize_chunk, writer_grid, writer_slots, WRITER_SIZES
    from .phase4_training_ops import DecoderLayers, checked_optimizer_step, offload_saved_tensors, response_cross_entropy
else:
    from phase4_checkpoint import bind_optimizer_layout, load_weights, restore_training, save_checkpoint, validate_launch
    from phase4_model_compat import remove_reader_visual
    from phase4_video_inputs import chunk_video_metadata, resize_chunk, writer_grid, writer_slots, WRITER_SIZES
    from phase4_training_ops import DecoderLayers, checked_optimizer_step, offload_saved_tensors, response_cross_entropy

BUCKET = "YOUR_BUCKET"
PREFIX = "video_phase4/20261204/"
WRITER_ID = "Qwen/Qwen3-VL-Embedding-2B"
READER_ID = "Qwen/Qwen3-VL-2B-Thinking"
LENGTH = 1024
RESOLUTION = (448, 256)
VISUAL_TOKENS_PER_CHUNK = 4 * (448 // 32) * (256 // 32)  # 448
SLOTS_PER_CHUNK = VISUAL_TOKENS_PER_CHUNK // 8  # 56
READ_TILE_BYTES = 64 << 20


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],), weight.to(x.dtype), eps)


def prepare_reader_tokens(row: dict, tokenizer, max_len: int = LENGTH):
    if row.get("passed") is not True or not isinstance(row.get("question"), str) or not row["question"].strip():
        raise ValueError("Expected a passed Stage-2 QA with a nonempty question")
    think, ans = row.get("reader_think"), row.get("reader_answer")
    if not all(isinstance(value, str) and value.strip() for value in (think, ans)):
        raise ValueError("Missing Stage-2 reasoning/answer. Use the cleaned training JSONL.")
    if any(marker in value for value in (think, ans, row["question"])
           for marker in ("<think>", "</think>", "<|im_", "<|endoftext|>")):
        raise ValueError("Embedded chat delimiter in Stage-2 training example")
    think, ans = think.strip(), ans.strip()
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": row["question"]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    if not prompt.rstrip().endswith("<think>"):
        prompt += "<think>\n"
    continuation = f"{think}\n</think>\n\n{ans}<|im_end|>"
    p_ids = tokenizer.encode(prompt, add_special_tokens=False)
    c_ids = tokenizer.encode(continuation, add_special_tokens=False)
    full = p_ids + c_ids
    if len(full) > max_len:
        return None
    input_ids = np.array(full, dtype=np.int64)
    labels = np.full(len(full), -100, dtype=np.int64)
    labels[len(p_ids) :] = c_ids
    attn_mask = np.ones(len(full), dtype=np.bool_)
    loss_mask = np.zeros(len(full), dtype=np.float32)
    loss_mask[len(p_ids) :] = 1.0
    return input_ids, labels, attn_mask, loss_mask


class VideoGroupedJpegDataset(Dataset):
    """Groups Stage 2 QAs by clip_uid; each item returns 1 video (<=max_chunks) + K QAs."""

    def __init__(
        self,
        jsonl_path: Path,
        chunk_dirs: list[Path],
        tokenizer,
        writer_processor,
        qas_per_video: int = 4,
        max_chunks: int = 64,
        seed: int = 0,
        writer_size: str = "448x256",
    ):
        self.writer_size = writer_size
        self.seed = seed
        self.qas_per_video = qas_per_video
        self.max_chunks = max_chunks

        uid_to_dir = {}
        for d in chunk_dirs:
            for p in Path(d).glob("*.idx.npy"):
                uid = p.name.removesuffix(".idx.npy")
                if uid in uid_to_dir:
                    raise ValueError(f"Duplicate clip index: {uid}")
                uid_to_dir[uid] = Path(d)

        grouped = defaultdict(list)
        self.parents = {}
        self.evidence_bounds = defaultdict(dict)
        digest = hashlib.sha256()
        with open(jsonl_path, "rb") as f:
            for line_number, line in enumerate(f, 1):
                digest.update(line)
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                    uid = r["clip_uid"]
                    parent = r["video_uid"]
                    if not parent or self.parents.setdefault(uid, parent) != parent:
                        raise ValueError(f"{uid}: missing or inconsistent video_uid")
                    if uid not in uid_to_dir:
                        raise ValueError(f"Missing JPEG index for {uid}")
                    if not r.get("gold_chunk_ids") or not all(type(c) is int and c >= 0 for c in r["gold_chunk_ids"]):
                        raise ValueError(f"Invalid gold_chunk_ids for {uid}")
                    spans = r.get("spans")
                    if not isinstance(spans, list) or len(spans) != len(r["gold_chunk_ids"]):
                        raise ValueError(f"{uid}: evidence IDs and spans disagree")
                    for cid, span in zip(r["gold_chunk_ids"], spans):
                        if (not isinstance(span, list) or len(span) != 2 or
                                not all(isinstance(t, (int, float)) and math.isfinite(t) for t in span)):
                            raise ValueError(f"{uid}: malformed interval for {cid}")
                        if self.evidence_bounds[uid].setdefault(cid, span) != span:
                            raise ValueError(f"{uid}: conflicting intervals for {cid}")
                    gids = sorted(set(r["gold_chunk_ids"]))
                    toks = prepare_reader_tokens(r, tokenizer, LENGTH)
                    if toks is not None:
                        grouped[uid].append((gids, toks))
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{jsonl_path}:{line_number}: {exc}") from exc

        self.videos = [(uid, uid_to_dir[uid], qas) for uid, qas in sorted(grouped.items())]
        # Bind exact continuation to the actual supervision, tokenizer and cache bytes.
        parent_indices = {p: i for i, p in enumerate(sorted(set(self.parents.values())))}
        self.parents = {uid: parent_indices[parent] for uid, parent in self.parents.items()}
        self.json_digest = digest.hexdigest()
        self.tokenizer_digest = hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest()
        self.template_digest = hashlib.sha256(repr(tokenizer.chat_template).encode()).hexdigest()
        self.video_prompt = writer_processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": "Represent this video clip for retrieval."}]}],
            tokenize=False,
            add_generation_prompt=True,
        )

    def __len__(self):
        return len(self.videos)

    def cache_fingerprint(self, rank=0, world_size=1):
        # Hash each selected clip once across the node, independent of worker prefetch.
        local = hashlib.sha256()
        for uid, directory, qas in self.videos[rank::world_size]:
            index = np.load(directory / f"{uid}.idx.npy")
            bounds = np.load(directory / f"{uid}.bounds.npy")
            count = len(index)
            if count == 0 or index.shape != (count, 8, 2) or index.dtype.kind not in "iu":
                raise ValueError(f"{uid}: invalid JPEG index shape/dtype")
            if bounds.shape != (count, 2) or not np.isfinite(bounds).all() or not (bounds[:, 1] > bounds[:, 0]).all():
                raise ValueError(f"{uid}: invalid chunk intervals")
            if any(max(gids) >= count or len(gids) > self.max_chunks for gids, _ in qas):
                raise ValueError(f"{uid}: evidence outside clip or exceeds chunk budget")
            for cid, labeled in self.evidence_bounds[uid].items():
                if cid >= count or not np.allclose(bounds[cid], labeled, rtol=0, atol=1e-3):
                    raise ValueError(f"{uid}: gold chunk {cid} does not match its cached bounds")
            bin_path = directory / f"{uid}.jpegs.bin"
            offsets, sizes = index.reshape(-1, 2).T
            if (offsets[0] != 0 or np.any(sizes <= 0) or np.any(offsets[1:] != offsets[:-1] + sizes[:-1])
                    or offsets[-1] + sizes[-1] != bin_path.stat().st_size):
                raise ValueError(f"{uid}: corrupt JPEG index")
            local.update(uid.encode())
            local.update(index.tobytes())
            local.update(bounds.tobytes())
            with bin_path.open("rb") as frames:
                for block in iter(lambda: frames.read(4 << 20), b""):
                    local.update(block)
        return local.hexdigest()

    def __getitem__(self, key):
        epoch, idx = key if isinstance(key, tuple) else (0, key)
        uid, cdir, qas = self.videos[idx]
        idx_arr = np.load(cdir / f"{uid}.idx.npy")
        bounds = np.load(cdir / f"{uid}.bounds.npy")
        n_total = len(idx_arr)
        rng = np.random.default_rng([self.seed, epoch, idx])
        # Use each question at most once. Only include complete evidence sets.
        chosen_qas, all_gold = [], set()
        for i in rng.permutation(len(qas)):
            gids, toks = qas[i]
            if not gids or min(gids) < 0 or max(gids) >= n_total:
                raise ValueError(f"{uid}: invalid evidence {gids}")
            required = all_gold.union(gids)
            if len(required) <= self.max_chunks:
                chosen_qas.append((gids, toks))
                all_gold = required
            if len(chosen_qas) == self.qas_per_video:
                break
        if not chosen_qas:
            raise ValueError(f"{uid}: no QA fits the evidence budget")
        neg_pool = sorted(set(range(n_total)) - all_gold)
        remaining = min(self.max_chunks - len(all_gold), len(neg_pool))
        chosen_chunks = sorted(all_gold.union(rng.choice(neg_pool, size=remaining, replace=False).tolist()))

        # Decode JPEG frames for chosen_chunks
        chunk_frames = []
        with open(cdir / f"{uid}.jpegs.bin", "rb") as f:
            for cid in chosen_chunks:
                frames = []
                for fs in range(8):
                    off, length = int(idx_arr[cid, fs, 0]), int(idx_arr[cid, fs, 1])
                    if length > 0:
                        f.seek(off)
                        buf = np.frombuffer(f.read(length), dtype=np.uint8)
                        img = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size == length else None
                        if img is not None and img.shape == (RESOLUTION[1], RESOLUTION[0], 3):
                            frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                            continue
                    raise ValueError(f"{uid}: corrupt JPEG at chunk {cid}, frame {fs}")
                chunk_frames.append(resize_chunk(np.stack(frames), self.writer_size))

        # Build per-QA pos_slots and ±1 ignore_slots over chosen_chunks
        slots = writer_slots(self.writer_size)
        m_local = len(chosen_chunks) * slots
        cid_to_pos = {cid: i for i, cid in enumerate(chosen_chunks)}
        pos_slots_list = []
        ignore_slots_list = []
        toks_list = []

        for gids, toks in chosen_qas:
            pos_slots = np.zeros(m_local, dtype=np.bool_)
            ign_slots = np.zeros(m_local, dtype=np.bool_)
            for c in gids:
                p = cid_to_pos[c]
                pos_slots[p * slots : (p + 1) * slots] = True
                for adj in (c - 1, c + 1):
                    if adj in cid_to_pos:
                        ap = cid_to_pos[adj]
                        ign_slots[ap * slots : (ap + 1) * slots] = True
            # Explicit NaN guard: never ignore a positive slot
            ign_slots &= ~pos_slots
            pos_slots_list.append(pos_slots)
            ignore_slots_list.append(ign_slots)
            toks_list.append(toks)

        return (
            chunk_frames, bounds[chosen_chunks],
            np.stack(pos_slots_list),
            np.stack(ignore_slots_list),
            toks_list, self.parents[uid],
        )


class EpochCursorSampler(DistributedSampler):
    """Epoch travels in the index so persistent workers see the exact restored draw."""
    start = 0

    def __iter__(self):
        return ((self.epoch, idx) for idx in islice(super().__iter__(), self.start, None))


@torch.no_grad()
def broadcast_module(module):
    for tensor in (*module.parameters(), *module.buffers()):
        dist.broadcast(tensor, src=0)


def collate_video_group(batch, writer_processor, video_prompt, pad_token_id: int, writer_size="448x256"):
    # batch_size=1 video per rank; dynamically pad QAs to multiple of 64 for TensorCore efficiency
    assert len(batch) == 1
    chunk_frames, bounds, pos_slots, ignore_slots, toks_list, parent = batch[0]
    mm_inputs = writer_processor(
        text=[video_prompt] * len(chunk_frames),
        videos=chunk_frames,
        video_metadata=chunk_video_metadata(bounds),
        padding=True,
        return_tensors="pt",
        do_sample_frames=False,
        do_resize=False,
    )
    grid = mm_inputs["video_grid_thw"]
    expected_grid = torch.tensor(writer_grid(writer_size), dtype=grid.dtype)
    tokens = writer_slots(writer_size) * 8
    pad_id = writer_processor.tokenizer.convert_tokens_to_ids("<|video_pad|>")
    counts = (mm_inputs["input_ids"] == pad_id).sum(-1)
    if (grid.shape != (len(chunk_frames), 3) or not torch.all(grid == expected_grid)
            or not torch.all(counts == tokens)
            or mm_inputs["pixel_values_videos"].shape != (len(chunk_frames) * tokens * 4, 1536)):
        raise ValueError("Unexpected Qwen Writer patch grid, feature width or per-chunk placeholder count")
    max_t = max(len(t[0]) for t in toks_list)
    pad_t = min(LENGTH, ((max_t + 63) // 64) * 64)
    bsz = len(toks_list)
    input_ids = torch.full((bsz, pad_t), pad_token_id, dtype=torch.long)
    labels = torch.full((bsz, pad_t), -100, dtype=torch.long)
    attn_mask = torch.zeros((bsz, pad_t), dtype=torch.bool)
    loss_mask = torch.zeros((bsz, pad_t), dtype=torch.float32)
    for i, (ids, lbl, am, lm) in enumerate(toks_list):
        n = len(ids)
        input_ids[i, :n] = torch.from_numpy(ids)
        labels[i, :n] = torch.from_numpy(lbl)
        attn_mask[i, :n] = torch.from_numpy(am)
        loss_mask[i, :n] = torch.from_numpy(lm)
    return (
        mm_inputs,
        input_ids,
        labels,
        attn_mask,
        loss_mask,
        torch.from_numpy(pos_slots),
        torch.from_numpy(ignore_slots), parent,
    )


class VideoMemoryModule(nn.Module):
    def __init__(self, d_model=2048, heads=4, k_dim=1024, v_dim=1024, top_k=64):
        super().__init__()
        self.d_model = d_model
        self.heads = heads
        self.k_dim = k_dim
        self.v_dim = v_dim
        self.top_k = top_k
        self.embed_conv = nn.Conv1d(d_model, d_model, kernel_size=8, stride=8, bias=True)
        self.mem_layernorm = nn.Parameter(torch.ones(d_model))
        self.q_proj = nn.Linear(d_model, heads * k_dim, bias=False)
        self.k_proj = nn.Linear(d_model, k_dim, bias=False)
        self.v_proj = nn.Linear(d_model, v_dim, bias=False)
        self.o_proj = nn.Linear(heads * v_dim, d_model, bias=False)
        self.mem_q_norm = nn.Parameter(torch.ones(k_dim))
        self.mem_k_norm = nn.Parameter(torch.ones(k_dim))
        nn.init.zeros_(self.o_proj.weight)

    def project_chunks(self, chunk_tokens: torch.Tensor):
        # chunk_tokens: [n_chunks, visual_tokens, 2048]
        pooled = self.embed_conv(chunk_tokens.transpose(1, 2)).transpose(1, 2)  # [n_chunks, slots, 2048]
        slots = pooled.reshape(-1, self.d_model)
        k = rms_norm(self.k_proj(slots), self.mem_k_norm)
        v = self.v_proj(slots)
        return k, v

    def score_slots(self, queries, keys):
        q = self.q_proj(rms_norm(queries, self.mem_layernorm)).unflatten(-1, (self.heads, self.k_dim))
        q = rms_norm(q, self.mem_q_norm)
        return F.linear(q * (1.0 / math.sqrt(self.k_dim)), keys)

    def read_values(self, scores, values, read_temperature=1.0):
        top_scores, idx = torch.topk(scores, k=min(self.top_k, values.shape[0]), dim=-1)
        probs = F.softmax(top_scores.float() / read_temperature, dim=-1).to(values.dtype)
        read = torch.einsum("bthk,bthkv->bthv", probs, values[idx]).flatten(-2)
        return read, idx, probs

    def read_scores(self, scores, values, read_temperature=1.0):
        read, idx, probs = self.read_values(scores, values, read_temperature)
        return self.o_proj(read), idx, probs

    def access_from_scores(self, scores, positives, valid_positions, ignore_mask):
        b, t = valid_positions
        logits = scores[b, t].float()
        pos = positives[b]
        if ignore_mask is not None:
            logits = logits.masked_fill((ignore_mask[b] & ~pos)[:, None, :], -torch.inf)
        gold = F.log_softmax(logits, dim=-1).masked_fill(~pos[:, None, :], -torch.inf)
        return -torch.logsumexp(gold, dim=-1).mean(dim=-1).mean()

    def access_only(self, queries, keys, positives, valid_positions, ignore_mask):
        return self.access_from_scores(self.score_slots(queries, keys), positives, valid_positions, ignore_mask)

    def read_and_access(self, queries, keys, values, positives, valid_positions, ignore_mask):
        scores = self.score_slots(queries, keys)
        # Limit the largest [B,T,H,K,Dv] selected-value tensor to ~64 MiB.
        # Each tile still ranks the full bank, preserving the exact top-k.
        bytes_per_position = (scores.shape[0] * self.heads * min(self.top_k, values.size(0))
                              * self.v_dim * values.element_size())
        tile = max(1, READ_TILE_BYTES // bytes_per_position)

        def value_mix(tile_scores, bank_values):
            return self.read_values(tile_scores, bank_values)[0]

        if scores.size(1) <= tile:
            read = value_mix(scores, values)
        else:
            read = torch.cat([
                torch.utils.checkpoint.checkpoint(value_mix, block, values, use_reentrant=False)
                for block in scores.split(tile, dim=1)
            ], dim=1)
        return self.o_proj(read), self.access_from_scores(scores, positives, valid_positions, ignore_mask)

    def read_memory(self, queries, keys, values, positives=None, query_mask=None, ignore_mask=None, read_temperature=1.0):
        scores = self.score_slots(queries, keys)
        delta, _, _ = self.read_scores(scores, values, read_temperature)
        loss = scores.new_zeros((), dtype=torch.float32)
        if positives is not None and query_mask is not None:
            indices = torch.where(query_mask > 0)
            if len(indices[0]):
                loss = self.access_from_scores(scores, positives, indices, ignore_mask)
        return delta, loss


def _gather_bank(k_local, v_local, rank, world_size, parent):
    """Differentiable variable-length all_gather: pad -> all_gather -> slice by true lengths."""
    m_local = torch.tensor([k_local.shape[0], parent], device=k_local.device, dtype=torch.long)
    m_list = [torch.zeros_like(m_local) for _ in range(world_size)]
    dist.all_gather(m_list, m_local)
    descriptors = torch.stack(m_list).tolist()
    lengths = [length for length, _ in descriptors]
    max_m = max(lengths)

    pad = max_m - k_local.shape[0]
    def gather(t):
        padded = F.pad(t, (0, 0, 0, pad)) if pad else t.contiguous()
        return torch.cat([part[:length] for part, length in zip(dist_nn.all_gather(padded), lengths)])

    k_all = gather(k_local)
    v_all = gather(v_local) if v_local is not None else None
    offset = sum(lengths[:rank])
    return k_all, v_all, offset, descriptors


def all_gather_varlen_kv(k_local, v_local, rank, world_size):
    keys, values, offset, descriptors = _gather_bank(k_local, v_local, rank, world_size, 0)
    return keys, values, offset, sum(length for length, _ in descriptors)


def gather_labeled_bank(keys, values, rank, world_size, parent, positives, ignored):
    keys, values, offset, parts = _gather_bank(keys, values, rank, world_size, parent)
    pos = positives.new_zeros((positives.size(0), keys.size(0)))
    ignore = torch.zeros_like(pos)
    end = offset + positives.size(1)
    pos[:, offset:end] = positives
    ignore[:, offset:end] = ignored
    # The corpus has clip-relative labels. Remote sibling clips can overlap the
    # same parent footage, so their unlabelled slots cannot be assumed negative.
    start = 0
    for owner_rank, (length, owner_parent) in enumerate(parts):
        if owner_rank != rank and owner_parent == parent:
            ignore[:, start:start + length] = True
        start += length
    return keys, values, pos, ignore


def encode_writer_microbatch(writer, mm_inputs: dict, start: int, mc: int, patches_per_chunk: int, video_pad_id: int):
    n_chunks = mm_inputs["input_ids"].shape[0]
    end = min(n_chunks, start + mc)
    sub = {
        "input_ids": mm_inputs["input_ids"][start:end],
        "attention_mask": mm_inputs["attention_mask"][start:end],
        "pixel_values_videos": mm_inputs["pixel_values_videos"][start * patches_per_chunk : end * patches_per_chunk],
        "video_grid_thw": mm_inputs["video_grid_thw"][start:end],
    }
    if "mm_token_type_ids" in mm_inputs:
        sub["mm_token_type_ids"] = mm_inputs["mm_token_type_ids"][start:end]
    w_out = writer(**sub, use_cache=False).last_hidden_state
    v_mask = sub["input_ids"] == video_pad_id
    return w_out[v_mask].view(end - start, patches_per_chunk // 4, 2048)


def next_rank_batch(iterator, micro_chunk, device):
    # A decoder/worker exception must reach every rank before anyone enters the
    # Writer collectives. Fold this check into the normal max-microbatches reduction.
    try:
        batch = next(iterator)
        count = math.ceil(batch[0]["input_ids"].size(0) / micro_chunk)
        error = None
    except Exception as exc:
        batch, count, error = None, 0, f"{type(exc).__name__}: {exc}"
    status = torch.tensor([count, int(error is not None)], device=device)
    dist.all_reduce(status, op=dist.ReduceOp.MAX)
    max_iters, failed = status.tolist()
    if failed:
        errors = [None] * dist.get_world_size()
        dist.all_gather_object(errors, error)
        raise RuntimeError(f"Failed to load aligned training batch: {errors}")
    return batch, max_iters


def reader_backward(reader, layer, mem, k_all, v_all, v_local, pos, ignore, batch, use_ce, train_reader,
                    is_last_accum, grad_accum, dummy_zero=None):
    input_ids, labels, attn_mask, loss_mask = batch
    valid = torch.where(loss_mask > 0)
    aux = {}

    def after_attention(h):
        if not use_ce:
            aux["queries"] = h
            return h
        h_in = h if train_reader else h.detach()
        delta, aux["loss"] = torch.utils.checkpoint.checkpoint(
            mem.read_and_access, h_in, k_all, v_all, pos, valid, ignore, use_reentrant=False)
        return h_in + delta

    layer._mem_after_attn_fn = after_attention
    reader_ctx = nullcontext() if is_last_accum or not train_reader else reader.no_sync()
    try:
        with reader_ctx:
            if use_ce:
                ce = reader(input_ids=input_ids, attention_mask=attn_mask, use_cache=False, labels=labels)
            else:
                # No FSDP backward on the frozen tower. Capture the same pre-MLP queries.
                with torch.no_grad():
                    reader(input_ids=input_ids, attention_mask=attn_mask, use_cache=False, skip_lm_head=True)
                aux["loss"] = torch.utils.checkpoint.checkpoint(
                    mem.access_only, aux["queries"], k_all, pos, valid, ignore, use_reentrant=False)
                # Preserve the previous zero V gradient, including its Adam step/decay.
                ce = v_local.reshape(-1)[:0].sum(dtype=torch.float32)
            total = ce + 0.1 * aux["loss"]
            backward_loss = total / grad_accum
            if dummy_zero is not None:
                backward_loss = backward_loss + dummy_zero
            backward_loss.backward()
            return torch.stack((total.detach(), ce.detach(), aux["loss"].detach())) / grad_accum
    finally:
        layer._mem_after_attn_fn = None


def configure_training_reader(reader, layer_index=26):
    """Install the after-attention tap before FSDP wrapping, preserving state-dict names."""
    language_model = reader.model.language_model
    language_model.layers = DecoderLayers(language_model.layers)
    layers = language_model.layers
    layer26 = layers[layer_index]

    def _l26_fwd(
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        use_cache=False,
        cache_position=None,
        position_embeddings=None,
        **kwargs,
    ):
        residual = hidden_states
        hidden_states = layer26.input_layernorm(hidden_states)
        hidden_states, _ = layer26.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual + hidden_states
        if getattr(layer26, "_mem_after_attn_fn", None) is not None:
            hidden_states = layer26._mem_after_attn_fn(hidden_states)
            if layers.stop_after is not None:
                return hidden_states
        residual = hidden_states
        hidden_states = layer26.post_attention_layernorm(hidden_states)
        hidden_states = layer26.mlp(hidden_states)
        return residual + hidden_states

    layer26.forward = _l26_fwd
    reader.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    reader_core = reader.model
    lm_head = reader.lm_head

    def reader_forward(*, labels=None, skip_lm_head=False, **kwargs):
        if skip_lm_head:
            return language_model(**kwargs)
        hidden = reader_core(**kwargs).last_hidden_state
        return response_cross_entropy(hidden, labels, lm_head)

    reader.forward = reader_forward

    return layers, layer26


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jsonl", type=Path, required=True)
    parser.add_argument("--chunk-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--gcs-prefix", type=str, default="")
    recovery_args = parser.add_mutually_exclusive_group()
    recovery_args.add_argument("--resume", type=Path, help="Resume an exact checkpoint, including optimizer and data cursor.")
    recovery_args.add_argument("--warm-start", type=Path, help="Start a new run at step zero from compatible v2 weights.")
    parser.add_argument("--qas-per-video", type=int, default=4)
    parser.add_argument("--max-chunks", type=int, default=64)
    parser.add_argument("--writer-size", choices=WRITER_SIZES, default="448x256")
    parser.add_argument("--micro-chunk", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--stage0-steps", type=int, default=2000)
    parser.add_argument("--stage1-steps", type=int, default=2000)
    parser.add_argument("--stage2-steps", type=int, default=1000)
    parser.add_argument("--total-steps", type=int, default=12000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--writer-lr", type=float, default=1e-5)
    parser.add_argument("--reader-lr", type=float, default=1e-5)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--direct-writer", action="store_true", help="Skip GradCache; run Writer directly with AC (2x instead of 3x Writer forwards, exact gradients)")
    parser.add_argument("--save-on-cpu", action="store_true", help="Offload Writer saved activations to pinned CPU RAM in direct-writer mode with saved tensor strides preserved")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile(dynamic=True) kernel fusion on MLPs, RMSNorms, and VideoMemoryModule")
    parser.add_argument("--zero2-writer", action="store_true", help="Use FSDP SHARD_GRAD_OP (ZeRO-2) on Writer to halve all_gather comms")
    parser.add_argument("--outer-ckpt", action="store_true", help="Reserved legacy switch; rejected until a supported outer FSDP checkpoint is available.")
    args = parser.parse_args()
    if min(args.qas_per_video, args.max_chunks, args.micro_chunk, args.grad_accum,
           args.total_steps, args.log_every, args.save_every) < 1:
        parser.error("Batch sizes and run/log/save intervals must be positive")
    if min(args.seed, args.stage0_steps, args.stage1_steps, args.stage2_steps, args.num_workers) < 0:
        parser.error("Seed, stage lengths and worker count must be non-negative")
    if args.outer_ckpt:
        parser.error("--outer-ckpt has no verified outer FSDP checkpoint implementation. Use inner activation checkpointing.")
    if args.save_on_cpu and not args.direct_writer:
        parser.error("--save-on-cpu requires --direct-writer")

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda", local_rank)
    dist.init_process_group(backend="nccl", device_id=device)
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    # Cache verification and checkpoint transfers can outlast the NCCL watchdog.
    checkpoint_group = dist.new_group(backend="gloo", timeout=timedelta(hours=2))

    random.seed(args.seed + rank)
    np.random.seed((args.seed + rank) % 2**32)
    torch.manual_seed(args.seed + rank)

    # Fast vision patch embed + SDPA vision attention
    def _fast_pe(self, hidden_states):
        w = self.proj.weight.view(self.proj.out_channels, -1)
        return F.linear(hidden_states.to(w.dtype), w, self.proj.bias)

    def _fast_va(self, hidden_states, cu_seqlens, position_embeddings=None, max_seqlen=None, **kwargs):
        seq_length = hidden_states.shape[0]
        q, k, v = self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
        n_seg = cu_seqlens.numel() - 1
        seg_len = seq_length // n_seg
        q = q.view(n_seg, seg_len, self.num_heads, -1).transpose(1, 2)
        k = k.view(n_seg, seg_len, self.num_heads, -1).transpose(1, 2)
        v = v.view(n_seg, seg_len, self.num_heads, -1).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        return self.proj(out.transpose(1, 2).reshape(seq_length, -1))

    Qwen3VLVisionPatchEmbed.forward = _fast_pe
    Qwen3VLVisionAttention.forward = _fast_va

    writer_proc = AutoProcessor.from_pretrained(WRITER_ID)
    reader_proc = AutoProcessor.from_pretrained(READER_ID)
    tok = reader_proc.tokenizer
    video_pad_id = writer_proc.tokenizer.convert_tokens_to_ids("<|video_pad|>")

    try:
        ds = VideoGroupedJpegDataset(args.jsonl, args.chunk_dirs, tok, writer_proc,
                                     qas_per_video=args.qas_per_video, max_chunks=args.max_chunks, seed=args.seed,
                                     writer_size=args.writer_size)
        identity = (ds.json_digest, ds.tokenizer_digest, ds.template_digest, len(ds))
        load_status = (identity, None)
    except Exception as exc:
        load_status = (None, f"{type(exc).__name__}: {exc}")
    statuses = [None] * world_size
    dist.all_gather_object(statuses, load_status, group=checkpoint_group)
    if any(err for _, err in statuses) or len({identity for identity, _ in statuses}) != 1:
        raise ValueError(f"Training input differs or failed to load across ranks: {statuses}")
    fingerprint_parts = [None] * world_size
    try:
        part = (ds.cache_fingerprint(rank, world_size), None)
    except (OSError, ValueError) as exc:
        part = (None, str(exc))
    dist.all_gather_object(fingerprint_parts, part, group=checkpoint_group)
    errors = [err for _, err in fingerprint_parts if err]
    if errors:
        raise ValueError(f"Invalid training cache: {errors}")
    ds.fingerprint = hashlib.sha256(repr((
        ds.json_digest, ds.tokenizer_digest, ds.template_digest, ds.video_prompt, fingerprint_parts,
    )).encode()).hexdigest()
    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[init] Loaded {len(ds)} unique videos, qas_per_video={args.qas_per_video}, max_chunks={args.max_chunks}", flush=True)

    # Load models in FP32 so FSDP keeps FP32 master weights + BF16 mixed precision compute
    writer = AutoModel.from_pretrained(WRITER_ID, dtype=torch.float32, attn_implementation="sdpa")
    reader = Qwen3VLForConditionalGeneration.from_pretrained(READER_ID, dtype=torch.float32, attn_implementation="sdpa")
    remove_reader_visual(reader)
    mem = VideoMemoryModule().to(device=device, dtype=torch.float32)
    broadcast_module(mem)

    recipe = {key: getattr(args, key) for key in (
        "writer_size", "seed", "qas_per_video", "max_chunks", "micro_chunk", "grad_accum",
        "stage0_steps", "stage1_steps", "stage2_steps", "lr", "writer_lr", "reader_lr",
        "direct_writer", "save_on_cpu", "compile", "zero2_writer", "outer_ckpt",
    )}
    recipe.update(
        data=ds.fingerprint, batches_per_epoch=len(ds) // world_size,
        writer_id=WRITER_ID, reader_id=READER_ID,
        writer_revision=getattr(writer.config, "_commit_hash", None),
        reader_revision=getattr(reader.config, "_commit_hash", None),
        writer_tokenizer_revision=writer_proc.tokenizer.init_kwargs.get("_commit_hash"),
        reader_tokenizer_revision=tok.init_kwargs.get("_commit_hash"),
        writer_processor=writer_proc.video_processor.to_json_string(),
        reader_tokenizer_sha256=ds.tokenizer_digest,
        writer_tokenizer_sha256=hashlib.sha256(writer_proc.tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
        reader_template=tok.chat_template, writer_template=writer_proc.chat_template,
        torch=str(torch.__version__), transformers=version("transformers"), cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(device), compute_capability=torch.cuda.get_device_capability(device),
        cudnn=torch.backends.cudnn.version(), nccl=torch.cuda.nccl.version(),
        opencv=cv2.__version__, numpy=np.__version__,
        input_adapter_sha256=hashlib.sha256(Path(__file__).with_name("phase4_video_inputs.py").read_bytes()).hexdigest(),
        precision="fp32-master/bf16-params-grads-buffers/tf32", optimizer="AdamW.fused-0.9-0.95-0.01",
        training_ops_sha256=hashlib.sha256(Path(__file__).with_name("phase4_training_ops.py").read_bytes()).hexdigest(),
        trainer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    validate_launch(recipe, {
        "total_steps": args.total_steps, "log_every": args.log_every, "save_every": args.save_every,
        "resume": bool(args.resume), "warm_start": bool(args.warm_start),
        "out_dir": str(args.out_dir), "gcs_prefix": args.gcs_prefix,
    }, checkpoint_group)
    if recipe["batches_per_epoch"] < 1:
        raise ValueError("training requires at least one eligible video per rank")
    recovery = None
    start_step = restored_batches = 0
    if args.resume or args.warm_start:
        recovery = load_weights(args.resume or args.warm_start, writer, reader, mem, recipe,
                                warm_start=bool(args.warm_start), group=checkpoint_group)
        if args.warm_start and rank == 0:
            print(f"[warm-start] Loaded {args.warm_start}. Starting a new optimizer, data stream and stage schedule.", flush=True)

    layers, layer26 = configure_training_reader(reader)
    writer.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    writer.train()
    # The two-pass VJP requires a deterministic Writer between cache and replay.
    if not args.direct_writer and any(float(getattr(c, "attention_dropout", 0)) for c in (
        writer.config, writer.config.text_config, writer.config.vision_config)):
        raise ValueError("GradCache requires zero Writer attention dropout. Use --direct-writer for stochastic models.")

    if args.compile:
        # Fuse SwiGLU MLPs, RMSNorms, and MemoryModule with dynamic=True (100% mechanism-exact, FSDP-safe)
        for m in (writer, reader):
            for name, mod in m.named_modules():
                cls_name = mod.__class__.__name__
                if cls_name in ("Qwen3VLTextMLP", "Qwen3VLVisionMLP", "Qwen3VLTextRMSNorm"):
                    mod.forward = torch.compile(mod.forward, dynamic=True)
        mem.project_chunks = torch.compile(mem.project_chunks, dynamic=True)
        # Keep shape-dependent tiling and nonzero outside compiled regions.
        mem.score_slots = torch.compile(mem.score_slots, dynamic=True)
        mem.read_values = torch.compile(mem.read_values, dynamic=True)
        mem.access_from_scores = torch.compile(mem.access_from_scores, dynamic=True)
        if rank == 0:
            print("[compile] Enabled torch.compile(dynamic=True) on MLPs, RMSNorms, and VideoMemoryModule", flush=True)

    # FSDP wrap Writer & Reader with FP32 master weights + BF16 compute
    mp_policy = MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16, buffer_dtype=torch.bfloat16)
    auto_wrap = lambda module, recurse, nonwrapped_numel: transformer_auto_wrap_policy(
        module, recurse, nonwrapped_numel, transformer_layer_cls={Qwen3VLTextDecoderLayer, Qwen3VLVisionBlock}
    )
    writer = FSDP(
        writer,
        sharding_strategy=ShardingStrategy.SHARD_GRAD_OP if args.zero2_writer else ShardingStrategy.FULL_SHARD,
        mixed_precision=mp_policy,
        auto_wrap_policy=auto_wrap,
        device_id=device,
        use_orig_params=True,
        sync_module_states=True,
        forward_prefetch=True,
        limit_all_gathers=True,
    )
    reader = FSDP(
        reader,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        mixed_precision=mp_policy,
        auto_wrap_policy=auto_wrap,
        device_id=device,
        use_orig_params=True,
        sync_module_states=True,
        forward_prefetch=False,
        limit_all_gathers=True,
    )

    # Standard PyTorch FP32 AdamW (fused=True)
    optimizer = torch.optim.AdamW(
        [
            {"params": list(mem.parameters()), "lr": args.lr},
            {"params": list(writer.parameters()), "lr": args.writer_lr},
            {"params": list(reader.parameters()), "lr": args.reader_lr},
        ],
        betas=(0.9, 0.95),
        weight_decay=0.01,
        fused=True,
    )

    bind_optimizer_layout(writer, reader, mem, optimizer)
    if recovery is not None:
        start_step, restored_batches = restore_training(
            args.resume, recovery, writer, reader, mem, optimizer, device, group=checkpoint_group
        )
        if start_step > args.total_steps:
            raise ValueError(f"checkpoint step {start_step} exceeds --total-steps {args.total_steps}")
        if rank == 0:
            print(f"[resume] Restored {args.resume} at step {start_step}, local batches {restored_batches}", flush=True)

    s1_start = args.stage0_steps
    s2_start = s1_start + args.stage1_steps
    s3_start = s2_start + args.stage2_steps

    def get_stage(step: int):
        if step < s1_start:
            return 0, False, False, False  # stage, train_writer, use_ce, train_reader
        if step < s2_start:
            return 1, True, False, False
        if step < s3_start:
            return 2, True, True, False
        return 3, True, True, True

    sampler = EpochCursorSampler(ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed, drop_last=True)
    if len(sampler) == 0:
        raise ValueError("Training requires at least one distinct clip per rank")
    consumed_batches = restored_batches
    epoch, sampler.start = divmod(consumed_batches, len(sampler))
    sampler.set_epoch(epoch)
    loader = DataLoader(
        ds,
        batch_size=1,
        sampler=sampler,
        generator=torch.Generator().manual_seed(args.seed + rank),
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=2 if args.num_workers > 0 else None,
        collate_fn=partial(collate_video_group, writer_processor=writer_proc, video_prompt=ds.video_prompt,
                           writer_size=args.writer_size,
                           pad_token_id=tok.pad_token_id),
    )

    data_iter = iter(loader)
    t_log = time.perf_counter()
    loss_acc = torch.zeros(3, device=device)
    logged_steps = 0
    prev_stage = -1

    for step in range(start_step, args.total_steps):
        stage, train_writer, use_ce, train_reader = get_stage(step)
        if stage != prev_stage:
            for p in optimizer.param_groups[1]["params"]:
                p.requires_grad_(train_writer)
            for p in optimizer.param_groups[2]["params"]:
                p.requires_grad_(train_reader)
            reader.train(train_reader)
            layers.stop_after = None if use_ce else 27
            prev_stage = stage
            if rank == 0:
                print(
                    f"[stage {stage}] step={step} train_writer={train_writer} use_ce={use_ce} train_reader={train_reader}",
                    flush=True,
                )

        optimizer.zero_grad(set_to_none=True)
        step_loss = torch.zeros(3, device=device)

        for accum_idx in range(args.grad_accum):
            is_last_accum = accum_idx == args.grad_accum - 1
            next_epoch = consumed_batches // len(sampler)
            if epoch != next_epoch:
                epoch = next_epoch
                sampler.start = 0
                sampler.set_epoch(epoch)
                data_iter = iter(loader)
            batch, max_iters = next_rank_batch(data_iter, args.micro_chunk, device)
            consumed_batches += 1
            mm_inputs, input_ids, labels, attn_mask, loss_mask, pos_slots, ignore_slots, parent = batch
            mm_inputs = {k: v.to(device, non_blocking=True) for k, v in mm_inputs.items()}
            input_ids = input_ids.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            attn_mask = attn_mask.to(device, non_blocking=True)
            loss_mask = loss_mask.to(device, non_blocking=True)
            pos_slots = pos_slots.to(device, non_blocking=True)
            ignore_slots = ignore_slots.to(device, non_blocking=True)

            n_chunks = mm_inputs["input_ids"].shape[0]
            slots = writer_slots(args.writer_size)
            patches_per_chunk = slots * 8 * 4
            mc = args.micro_chunk

            use_direct = args.direct_writer and train_writer
            if use_direct:
                # -------- Direct Writer forward (no GradCache, 2x Writer fwd instead of 3x, exact gradients) --------
                k_chunks, v_chunks = [], []
                dummy_zero = None
                writer_ctx = nullcontext() if is_last_accum else writer.no_sync()
                cpu_offload_ctx = offload_saved_tensors() if args.save_on_cpu else nullcontext()
                with writer_ctx, torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    with cpu_offload_ctx:
                        for it in range(max_iters):
                            start = it * mc
                            if start < n_chunks:
                                toks = encode_writer_microbatch(writer, mm_inputs, start, mc, patches_per_chunk, video_pad_id)
                                k_c, v_c = mem.project_chunks(toks)
                                k_chunks.append(k_c)
                                v_chunks.append(v_c)
                            else:
                                # 1-chunk dummy forward for FSDP lockstep with zero gradient contribution
                                toks = encode_writer_microbatch(writer, mm_inputs, 0, 1, patches_per_chunk, video_pad_id)
                                z = toks.reshape(-1)[:0].sum()
                                dummy_zero = z if dummy_zero is None else (dummy_zero + z)

                    k_local = torch.cat(k_chunks, dim=0)
                    v_local = torch.cat(v_chunks, dim=0)
                    k_all, v_all, pos_global, ign_global = gather_labeled_bank(
                        k_local, v_local if use_ce else None, rank, world_size, parent, pos_slots, ignore_slots)

                    step_loss += reader_backward(
                        reader, layer26, mem, k_all, v_all, v_local, pos_global, ign_global,
                        (input_ids, labels, attn_mask, loss_mask), use_ce, train_reader,
                        is_last_accum, args.grad_accum, dummy_zero)
            else:
                # -------- Step 1: Writer no_grad forward (single full-video pass, 0 saved activations, 1 FSDP pass) --------
                cached_toks = None
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    toks = encode_writer_microbatch(writer, mm_inputs, 0, n_chunks, patches_per_chunk, video_pad_id)
                    if not train_writer:
                        cached_toks = toks
                    k_local, v_local = mem.project_chunks(toks)

                k_local = k_local.detach().requires_grad_(True)
                v_local = v_local.detach().requires_grad_(True)

                # Variable-length differentiable all_gather (0 fake negatives)
                k_all, v_all, pos_global, ign_global = gather_labeled_bank(
                    k_local, v_local if use_ce else None, rank, world_size, parent, pos_slots, ignore_slots)

                # -------- Step 1b: Reader forward + backward --------
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    step_loss += reader_backward(
                        reader, layer26, mem, k_all, v_all, v_local, pos_global, ign_global,
                        (input_ids, labels, attn_mask, loss_mask), use_ce, train_reader,
                        is_last_accum, args.grad_accum)

                # -------- Step 2: GradCache backward into mem.project & Writer --------
                k_grad, v_grad = k_local.grad, v_local.grad
                if not train_writer:
                    # Stage 0 speedup: reuse cached_toks, skip redundant Writer forward!
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        k_c, v_c = mem.project_chunks(cached_toks)
                        torch.autograd.backward([k_c, v_c], [k_grad, v_grad])
                else:
                    for it in range(max_iters):
                        start = it * mc
                        is_last_it = it == max_iters - 1
                        writer_ctx = nullcontext() if (is_last_accum and is_last_it) else writer.no_sync()
                        with writer_ctx, torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            if start < n_chunks:
                                toks = encode_writer_microbatch(writer, mm_inputs, start, mc, patches_per_chunk, video_pad_id)
                                k_c, v_c = mem.project_chunks(toks)
                                s0 = start * slots
                                s1 = min(n_chunks, start + mc) * slots
                                torch.autograd.backward([k_c, v_c], [k_grad[s0:s1], v_grad[s0:s1]])
                            else:
                                # 1-chunk dummy backward with zero grad for FSDP lockstep (zero grad pollution)
                                toks = encode_writer_microbatch(writer, mm_inputs, 0, 1, patches_per_chunk, video_pad_id)
                                torch.autograd.backward([toks], [torch.zeros_like(toks)])

        checked_optimizer_step(optimizer, mem, writer, reader, train_writer, train_reader, step_loss)
        loss_acc += step_loss
        logged_steps += 1

        if (step + 1) % args.log_every == 0:
            dist.all_reduce(loss_acc, op=dist.ReduceOp.AVG)
            peak = torch.tensor(torch.cuda.max_memory_allocated(device), device=device)
            dist.all_reduce(peak, op=dist.ReduceOp.MAX)
            peak_gb = peak.item() / (1024**3)
            torch.cuda.reset_peak_memory_stats(device)
            if rank == 0:
                dt = time.perf_counter() - t_log
                vals = (loss_acc / logged_steps).tolist()
                print(
                    f"[step {step+1}/{args.total_steps}] stage={stage} "
                    f"loss={vals[0]:.4f} ce={vals[1]:.4f} access={vals[2]:.4f} "
                    f"({dt/logged_steps:.2f}s/step, peak={peak_gb:.1f}GiB)",
                    flush=True,
                )
            loss_acc.zero_()
            logged_steps = 0
            t_log = time.perf_counter()

        if (step + 1) % args.save_every == 0 or (step + 1) == args.total_steps:
            checkpoint = save_checkpoint(
                args.out_dir, step + 1, consumed_batches, recipe, writer, reader, mem, optimizer, device,
                group=checkpoint_group, bucket_name=BUCKET, gcs_prefix=args.gcs_prefix,
            )
            if rank == 0:
                print(f"[save] Saved {checkpoint} at step {step + 1}", flush=True)
                if args.gcs_prefix:
                    print(f"[gcs] Uploaded to gs://{BUCKET}/{args.gcs_prefix.rstrip('/')}/latest.pt", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
