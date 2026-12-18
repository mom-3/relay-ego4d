"""Strict reconstruction of Phase 4 inference models from either memory layout."""
from importlib import import_module
import hashlib

import torch
from transformers import AutoModel, AutoProcessor, AutoTokenizer, Qwen3VLForConditionalGeneration
from transformers.utils.hub import cached_file, extract_commit_hash


def remove_reader_visual(reader):
    """Remove registered vision children, including versions with a read-only visual property."""
    for owner in (reader, getattr(reader, "model", None)):
        if owner is not None and "visual" in owner._modules:
            delattr(owner, "visual")


def _trainer(name):
    return import_module(f"{__package__}.{name}" if __package__ else name)


def load_memory(ckpt, device, dtype):
    state = ckpt["mem"]
    module_names = {key.split(".")[0] for key in state}
    conv_names = module_names & {"embed_conv", "embed_proj_conv_k", "embed_proj_conv_v"}
    if conv_names == {"embed_conv"}:
        version = "v2_shared_conv"
    elif conv_names == {"embed_proj_conv_k", "embed_proj_conv_v"}:
        version = "v1_split_conv"
    else:
        raise ValueError(f"Unknown or mixed memory convolution schema: {sorted(conv_names)}")
    if ckpt.get("memory_architecture", version) != version:
        raise ValueError("memory_architecture disagrees with memory state_dict")

    k_dim, writer_dim = state["k_proj.weight"].shape
    query_width, reader_dim = state["q_proj.weight"].shape
    if k_dim == 0 or query_width == 0 or query_width % k_dim:
        raise ValueError("Query width must be a multiple of key width")
    options = dict(heads=query_width // k_dim, k_dim=k_dim, v_dim=state["v_proj.weight"].shape[0],
                   top_k=ckpt.get("memory_top_k", 64))
    if type(options["top_k"]) is not int or options["top_k"] < 1:
        raise ValueError("Memory top-k must be a positive integer")
    if version == "v2_shared_conv":
        module = _trainer("phase4_v2_gradcache_train").VideoMemoryModule(d_model=reader_dim, **options)
    else:
        module = _trainer("phase4_a100_train").VideoMemoryModule(reader_dim=reader_dim, writer_dim=writer_dim, **options)
    module.to(dtype=dtype)
    if version == "v1_split_conv":
        # v1 multiplies gains in FP32 inside rms_norm, even during autocast.
        # Weight-only historical BF16 exports keep their original rounded gains.
        for name in ("mem_layernorm", "mem_q_norm", "mem_k_norm"):
            if name in state and state[name].dtype == torch.float32:
                getattr(module, name).data = getattr(module, name).data.float()
    module.load_state_dict(state, strict=True)
    return module.to(device).eval()


def file_identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def checkpoint_recipe(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True).get("recovery", {}).get("recipe", {})


def _resolved_revision(model_id, revision, filename):
    local = cached_file(model_id, filename, revision=revision, local_files_only=True,
                        _raise_exceptions_for_missing_entries=False)
    if local is None:
        local = cached_file(model_id, "config.json", revision=revision, local_files_only=True)
    return extract_commit_hash(local, None) or revision or "local"


def load_eval_processors(path):
    recipe = checkpoint_recipe(path)
    trainer = _trainer("phase4_a100_train")
    wid, rid = recipe.get("writer_id", trainer.WRITER_ID), recipe.get("reader_id", trainer.READER_ID)
    wr, rr = recipe.get("writer_revision"), recipe.get("reader_revision")
    wp = recipe.get("writer_processor_revision") or wr
    wt = recipe.get("writer_tokenizer_revision") or wp
    rt = recipe.get("reader_tokenizer_revision") or rr
    writer_processor = AutoProcessor.from_pretrained(wid, revision=wp)
    if wt != wp:
        writer_processor.tokenizer = AutoTokenizer.from_pretrained(wid, revision=wt)
    reader_tokenizer = AutoTokenizer.from_pretrained(rid, revision=rt)
    for key, tokenizer in (("writer_tokenizer_sha256", writer_processor.tokenizer),
                           ("reader_tokenizer_sha256", reader_tokenizer)):
        if recipe.get(key) and hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest() != recipe[key]:
            raise ValueError(f"Checkpoint tokenizer mismatch: {key}")
    for key, owner in (("reader_template", reader_tokenizer), ("writer_template", writer_processor)):
        if recipe.get(key) is not None and owner.chat_template != recipe[key]:
            raise ValueError(f"Checkpoint template mismatch: {key}")
    if recipe.get("writer_processor") and writer_processor.video_processor.to_json_string() != recipe["writer_processor"]:
        raise ValueError("Writer preprocessing differs from the training checkpoint")
    revisions = dict(writer_id=wid, reader_id=rid,
                     writer_revision=_resolved_revision(wid, wr, "config.json"),
                     reader_revision=_resolved_revision(rid, rr, "config.json"),
                     writer_processor_revision=_resolved_revision(wid, wp, "video_preprocessor_config.json"),
                     writer_tokenizer_revision=_resolved_revision(wid, wt, "tokenizer_config.json"),
                     reader_tokenizer_revision=_resolved_revision(rid, rt, "tokenizer_config.json"))
    return writer_processor, reader_tokenizer, revisions


def load_eval_models(path, device, dtype=torch.bfloat16):
    """Load legacy weight-only and versioned training exports through the same inference path."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    trainer = _trainer("phase4_a100_train")
    recovery = ckpt.get("recovery", {})
    expected = recovery.get("weights_sha256")
    if expected is not None and _trainer("phase4_checkpoint")._weight_digest(ckpt) != expected:
        raise ValueError("Checkpoint model weight checksum mismatch")
    recipe = recovery.get("recipe", {})
    mem = load_memory(ckpt, device, dtype)
    writer = AutoModel.from_pretrained(recipe.get("writer_id", trainer.WRITER_ID), revision=recipe.get("writer_revision"), dtype=dtype, attn_implementation="sdpa")
    writer.load_state_dict(ckpt["writer"], strict=True)
    reader = Qwen3VLForConditionalGeneration.from_pretrained(recipe.get("reader_id", trainer.READER_ID), revision=recipe.get("reader_revision"), dtype=dtype, attn_implementation="sdpa")
    remove_reader_visual(reader)
    reader.load_state_dict(ckpt["reader"], strict=True)
    timebase = ckpt.get("writer_timebase", "legacy")
    if timebase not in ("legacy", "clip_seconds_v1"):
        raise ValueError(f"Unknown Writer timebase: {timebase!r}")
    return writer.to(device).eval(), reader.to(device).eval(), mem, int(ckpt["step"]), timebase
