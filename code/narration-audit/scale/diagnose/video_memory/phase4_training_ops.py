"""Stage-specific operations shared by direct autograd and the GradCache replay path."""

from contextlib import contextmanager
from itertools import islice
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class DecoderLayers(nn.ModuleList):
    """Keep all registered parameters, even when the frozen forward only needs a prefix."""

    stop_after = None

    def __iter__(self):
        return islice(super().__iter__(), self.stop_after)


@contextmanager
def offload_saved_tensors(pin_memory=True):
    """Preserve strided views required by Inductor backward, including overlapping views."""

    def pack(t):
        if t.layout != torch.strided or t.is_conj() or t.is_neg():
            return t.detach()
        size, stride = t.size(), t.stride()
        span = (
            0 if t.numel() == 0 else 1 + sum((n - 1) * d for n, d in zip(size, stride))
        )
        # A large storage offset or gap may be a tiny view into a sharded model.
        # Keeping such views avoids transferring unrelated parameter storage.
        if t.storage_offset() or span > 2 * t.numel():
            return t.detach()
        source = t.detach().as_strided((span,), (1,))
        host = torch.empty(
            span, dtype=t.dtype, device="cpu", pin_memory=pin_memory and t.is_cuda
        )
        host.copy_(source)  # Complete D2H before exposing the packed CPU tensor.
        return host, t.device, size, stride

    def unpack(saved):
        if isinstance(saved, torch.Tensor):
            return saved
        host, device, size, stride = saved
        return host.to(device, non_blocking=host.is_pinned()).as_strided(size, stride)

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        yield


def response_cross_entropy(hidden, labels, lm_head, chunk_size=128):
    """Causal CE inside the owning FSDP forward. Bound live vocab-sized storage."""
    targets = labels[:, 1:]
    selected = targets != -100
    targets = targets[selected]
    states = hidden[:, :-1][selected]
    if targets.numel() == 0:
        raise ValueError("No supervised next tokens in this batch")

    def chunk_sum(h, y):
        return F.cross_entropy(lm_head(h).float(), y, reduction="sum")

    totals = [
        checkpoint(chunk_sum, h, y, use_reentrant=False)
        for h, y in zip(states.split(chunk_size), targets.split(chunk_size))
    ]
    return torch.stack(totals).sum() / targets.numel()


def checked_optimizer_step(
    optimizer, mem, writer, reader, train_writer, train_reader, losses
):
    """Take the same collectives on all ranks before any optimizer mutation."""
    import torch.distributed as dist

    params = list(mem.parameters())
    present = torch.tensor(
        [p.grad is not None for p in params], device=losses.device, dtype=torch.int32
    )
    dist.all_reduce(present)
    flags = present.tolist()
    if any(count not in (0, dist.get_world_size()) for count in flags):
        raise RuntimeError("Replicated memory gradient presence differs between ranks")
    for p, count in zip(params, flags):
        if count:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad.div_(dist.get_world_size())
    norms = [torch.nn.utils.clip_grad_norm_(params, 1.0)]
    if train_writer:
        norms.append(writer.clip_grad_norm_(1.0))
    if train_reader:
        norms.append(reader.clip_grad_norm_(1.0))
    valid = (
        torch.isfinite(losses).all() & torch.isfinite(torch.stack(norms)).all()
    ).int()
    dist.all_reduce(valid, op=dist.ReduceOp.MIN)
    if not valid.item():
        raise FloatingPointError(
            "Non-finite loss or gradient norm; optimizer step aborted on all ranks"
        )
    optimizer.step()
