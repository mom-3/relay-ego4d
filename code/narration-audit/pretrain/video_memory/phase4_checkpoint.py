"""Exact, same-topology Phase 4 recovery. latest.pt is also an evaluator input.

Full FP32 model state is portable. Adam moments use the rank-local optimizer
parameter layout of FSDP1 use_orig_params. Each immutable snapshot has its own
rank files. Publish latest.pt only after the complete snapshot is durable.
"""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import tempfile
import uuid

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullStateDictConfig, FullyShardedDataParallel as FSDP, StateDictType


FORMAT_VERSION = 1
STATE_DIR = "training-state"


def _collect(action, group):
    """Propagate rank-local filesystem, serialization and upload failures before proceeding."""
    try:
        entry = (None, action())
    except Exception as exc:
        entry = (f"{type(exc).__name__}: {exc}", None)
    result = [None] * dist.get_world_size(group)
    dist.all_gather_object(result, entry, group=group)
    errors = [f"rank {i}: {error}" for i, (error, _) in enumerate(result) if error]
    if errors:
        raise RuntimeError("checkpoint operation failed: " + " | ".join(errors))
    return [value for _, value in result]


def validate_launch(recipe, controls, group=None):
    settings = dict(recipe=recipe, controls=controls)
    ranks = _collect(lambda: settings, group)
    for section in settings:
        differences = sorted(
            key for key in set().union(*(cfg[section] for cfg in ranks))
            if any(cfg[section].get(key) != ranks[0][section].get(key) for cfg in ranks[1:])
        )
        if differences:
            raise ValueError(f"ranks disagree on launch {section}: {differences}")


def _weight_digest(models):
    # Hash tensor contents without allocating another giant embedding matrix.
    # ZIP torch.load(mmap=True) does not validate each storage's CRC on reads.
    digest = hashlib.sha256()
    for component in ("writer", "reader", "mem"):
        for key, tensor in sorted(models[component].items()):
            header = [component, key, str(tensor.dtype), list(tensor.shape)]
            digest.update(json.dumps(header).encode())
            raw = tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
            digest.update(memoryview(raw))
    return digest.hexdigest()


def _sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def _temporary_path(directory):
    fd, temp = tempfile.mkstemp(prefix=".part-", dir=directory)
    os.close(fd)
    path = Path(temp)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def _save(value, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    with _temporary_path(path.parent) as temp:
        with temp.open("wb") as handle:
            torch.save(value, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temp, path)  # Exclusive creation. A published snapshot is immutable.
        _sync_dir(path.parent)


def _digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _capture_rng(device):
    numpy_rng = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (numpy_rng[0], numpy_rng[1].tolist(), *numpy_rng[2:]),
        "cpu": torch.get_rng_state(),
        "device": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def _restore_rng(rng, device):
    random.setstate(rng["python"])
    name, keys, *rest = rng["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), *rest))
    torch.set_rng_state(rng["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(rng["device"], device)


def _full_weights(module, device):
    # The CPU implementation already owns CPU tensors. Avoid a redundant CPU
    # offload on Gloo. On GPUs only rank zero retains a CPU full state dict.
    cpu_offload = device.type == "cuda"
    policy = FullStateDictConfig(offload_to_cpu=cpu_offload, rank0_only=True)
    with FSDP.state_dict_type(module, StateDictType.FULL_STATE_DICT, policy):
        return module.state_dict()


def bind_optimizer_layout(writer, reader, mem, optimizer):
    # Keep names/order as well as shapes: Adam.load_state_dict matches parameters
    # by position and would otherwise silently accept a rearranged parameter group.
    names = {id(p): (prefix + "." + n.replace("_fsdp_wrapped_module.", ""))
             for prefix, model in (("writer", writer), ("reader", reader), ("mem", mem))
             for n, p in model.named_parameters()}
    for group in optimizer.param_groups:
        group["checkpoint_layout"] = [(names[id(p)], p.numel(), str(p.dtype)) for p in group["params"]]


def _layout(optimizer):
    # SHARD_GRAD_OP can temporarily replace the exposed original parameter
    # views after a frozen/no-grad forward. Use their durable construction order.
    return [group["checkpoint_layout"] for group in optimizer.param_groups]


def _upload(bucket, key, path, step):
    blob = bucket.blob(key)
    blob.metadata = {"training_step": str(step)}
    blob.upload_from_filename(str(path), if_generation_match=0, checksum="auto")
    return blob


def _previous_generation(bucket, key, step):
    old = bucket.get_blob(key)
    if old is not None:
        recorded = (old.metadata or {}).get("training_step")
        if recorded is None:
            raise ValueError(f"existing unversioned object at {key}. Choose a new GCS prefix for a warm start")
        if int(recorded) >= step:
            raise ValueError(f"refusing to replace an equal or newer checkpoint at {key}")
    return int(old.generation) if old is not None else 0


def _promote_gcs(bucket, key, source, step, expected_generation):
    latest = bucket.blob(key)
    latest.metadata = {"training_step": str(step)}
    token = None
    while True:
        token, _, _ = latest.rewrite(
            source, token=token, if_generation_match=expected_generation, if_source_generation_match=int(source.generation)
        )
        if token is None:
            return


def _bucket(name):
    from google.cloud import storage
    return storage.Client().bucket(name)


def _snapshot_dir(snapshot):
    if not re.fullmatch(r"step-[0-9]+-[a-f0-9]{32}", snapshot):
        raise ValueError(f"invalid checkpoint snapshot ID: {snapshot!r}")
    return Path(STATE_DIR) / snapshot


def save_checkpoint(out_dir, step, consumed_batches, recipe, writer, reader, mem, optimizer, device,
                    *, group=None, bucket_name=None, gcs_prefix="", gcs_latest_name="latest.pt"):
    rank, world = dist.get_rank(), dist.get_world_size()
    def check_cursor():
        if step <= 0 or consumed_batches != step * recipe["grad_accum"] or recipe["batches_per_epoch"] <= 0:
            raise ValueError("inconsistent optimizer step or data cursor")
        return (step, consumed_batches, hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest())

    if len(set(_collect(check_cursor, group))) != 1:
        raise ValueError("ranks disagree on checkpoint recipe, step or data cursor")
    nonce = [uuid.uuid4().hex if rank == 0 else None]
    dist.broadcast_object_list(nonce, src=0, group=group)
    snapshot = f"step-{step}-{nonce[0]}"
    folder = _snapshot_dir(snapshot)
    prefix = gcs_prefix.rstrip("/")
    model_path = out_dir / folder / "model.pt"
    latest = out_dir / "latest.pt"
    cloud_key = f"{prefix}/{gcs_latest_name}"

    def preflight():
        if rank != 0:
            return
        previous = None
        if latest.exists():
            old = torch.load(latest, mmap=True, map_location="cpu", weights_only=True)
            if "recovery" not in old:
                raise ValueError(f"existing weights-only file at {latest}. Choose a new output directory")
            if int(old["step"]) >= step:
                raise ValueError(f"refusing to overwrite local checkpoint step {old['step']} with {step}")
            previous = latest.stat().st_ino
        generation = _previous_generation(_bucket(bucket_name), cloud_key, step) if prefix else None
        return previous, generation

    previous, generation = _collect(preflight, group)[0]

    def save_rank():
        shard_path = model_path.parent / f"rank-{rank:05d}.pt"
        _save({
            "step": step, "rank": rank, "snapshot": snapshot,
            "optimizer": optimizer.state_dict(), "layout": _layout(optimizer),
            "rng": _capture_rng(device),
        }, shard_path)
        digest = _digest(shard_path)
        if prefix:
            _upload(_bucket(bucket_name), f"{prefix}/{folder}/{shard_path.name}", shard_path, step)
            # Spot boots stage the entire JPEG corpus on the same disk. Release
            # this durable shard before staging the full FP32 model. Restore
            # downloads just this rank's shard, verified against its digest.
            shard_path.unlink()
        return digest

    hashes = _collect(save_rank, group)
    writer_sd = _full_weights(writer, device)
    reader_sd = _full_weights(reader, device)

    def publish():
        if rank != 0:
            return
        epoch, offset = divmod(consumed_batches, recipe["batches_per_epoch"])
        recovery = {
            "format_version": FORMAT_VERSION, "snapshot": snapshot, "world_size": world,
            "consumed_batches": consumed_batches, "epoch": epoch, "batch_in_epoch": offset,
            "recipe": recipe, "shard_sha256": hashes, "bucket": bucket_name, "gcs_prefix": prefix,
        }
        weights = {"writer": writer_sd, "reader": reader_sd,
                   "mem": {k: v.detach().cpu() for k, v in mem.state_dict().items()}}
        recovery["weights_sha256"] = _weight_digest(weights)
        _save({
            **weights, "step": step, "memory_architecture": recipe.get("memory_architecture", "v2_shared_conv"),
            "writer_timebase": recipe.get("writer_timebase", "clip_seconds_v1"), "recovery": recovery,
        }, model_path)
        _sync_dir(model_path.parent.parent)
        # Keep the previous latest intact until the GCS and local publications
        # both succeed. Serialize local competing writers and CAS the remote key.
        with (out_dir / ".checkpoint.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            current = latest.stat().st_ino if latest.exists() else None
            if current != previous:
                raise ValueError(f"local checkpoint at {latest} changed during publication")
            if prefix:
                bucket = _bucket(bucket_name)
                source = _upload(bucket, f"{prefix}/{folder}/model.pt", model_path, step)
                _promote_gcs(bucket, cloud_key, source, step, generation)
            with _temporary_path(out_dir) as temp:
                temp.unlink()
                os.link(model_path, temp)
                os.replace(temp, latest)
            _sync_dir(out_dir)
            # Only delete previously committed snapshots created by this helper,
            # after the new one is durable. Never touch abandoned or active writes.
            completed = model_path.parent / ".committed"
            completed.touch(exist_ok=False)
            _sync_dir(model_path.parent)
            markers = sorted(
                model_path.parent.parent.glob("step-*/.committed"),
                key=lambda item: int(item.parent.name.split("-")[1]), reverse=True,
            )
            # Cloud keeps immutable generations. Pure local recovery retains the
            # last two complete snapshots, including the portable FP32 model.
            for marker in markers[1 if prefix else 2:]:
                shutil.rmtree(marker.parent)

    _collect(publish, group)
    return latest


def load_weights(path, writer, reader, mem, recipe, *, warm_start=False, group=None):
    """Load full model before FSDP wrapping. All ranks must accept the same snapshot."""
    recovery = None

    def load():
        nonlocal recovery
        ckpt = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        if not warm_start:
            recovery = ckpt.get("recovery")
            if not recovery:
                raise ValueError("weights-only checkpoint. Use --warm-start to initialize a new run")
            if recovery["format_version"] != FORMAT_VERSION or recovery["world_size"] != dist.get_world_size():
                raise ValueError("incompatible checkpoint version or distributed world size")
            saved = recovery["recipe"]
            changed = sorted(k for k in saved.keys() | recipe.keys() if saved.get(k) != recipe.get(k))
            if changed:
                raise ValueError(f"training recipe differs for {changed}")
            _snapshot_dir(recovery["snapshot"])
            batches = recovery["consumed_batches"]
            cursor = (recovery["epoch"], recovery["batch_in_epoch"])
            if (batches != int(ckpt["step"]) * recipe["grad_accum"] or
                    cursor != divmod(batches, recipe["batches_per_epoch"])):
                raise ValueError("inconsistent epoch, step and data cursor in checkpoint")
            recovery = {**recovery, "step": int(ckpt["step"])}
        digest = _weight_digest(ckpt)
        if ckpt.get("recovery") and ckpt["recovery"].get("weights_sha256") != digest:
            raise ValueError(f"bad model weight checksum for {path}")
        writer.load_state_dict(ckpt["writer"])
        reader.load_state_dict(ckpt["reader"])
        mem.load_state_dict(ckpt["mem"])
        return (int(ckpt["step"]), recovery["snapshot"] if recovery else None, digest)

    identities = _collect(load, group)
    if len(set(identities)) != 1:
        raise RuntimeError("ranks opened different checkpoint snapshots")
    return recovery


def restore_training(path, recovery, writer, reader, mem, optimizer, device, *, group=None):
    rank = dist.get_rank()
    folder = _snapshot_dir(recovery["snapshot"])
    root = path.parent
    if root.name == folder.name and root.parent.name == STATE_DIR:
        root = root.parent.parent
    shard_name = f"rank-{rank:05d}.pt"
    shard_path = root / folder / shard_name
    digest = recovery["shard_sha256"][rank]

    @contextmanager
    def verified_shard():
        if shard_path.is_file() and _digest(shard_path) == digest:
            yield shard_path
            return
        if not recovery["gcs_prefix"]:
            raise ValueError(f"missing shard or bad checksum for {shard_path}")
        # No permanent second copy on a replacement Spot disk. GPU optimizer
        # tensors outlive the temporary file; CPU mmap tensors keep their mapping.
        key = f"{recovery['gcs_prefix']}/{folder}/{shard_name}"
        with _temporary_path(path.parent) as temp:
            _bucket(recovery["bucket"]).blob(key).download_to_filename(str(temp), checksum="auto", timeout=600)
            if _digest(temp) != digest:
                raise ValueError(f"bad checksum for {key}")
            yield temp

    def restore():
        with verified_shard() as local:
            shard = torch.load(local, map_location="cpu", mmap=True, weights_only=True)
        if (shard["rank"], shard["step"], shard["snapshot"]) != (rank, recovery["step"], recovery["snapshot"]):
            raise ValueError(f"wrong rank checkpoint at {shard_path}")
        if shard["layout"] != _layout(optimizer):
            raise ValueError("optimizer parameter names, local layout or dtype differ")
        optimizer.load_state_dict(shard["optimizer"])
        _restore_rng(shard["rng"], device)

    _collect(restore, group)
    return recovery["step"], recovery["consumed_batches"]
