"""Time metadata for Qwen processors receiving pre-sampled six-second JPEG/MP4 chunks."""

import numpy as np


def chunk_video_metadata(bounds):
    """Encode clip-relative sample times on a millisecond clock for the eight supplied frames."""
    items = []
    for start, end in bounds:
        if not (np.isfinite(start) and np.isfinite(end) and 0 <= start < end):
            raise ValueError(f"Invalid clip-relative interval {(start, end)}")
        ticks = np.rint(1000 * np.linspace(start, end, 8, endpoint=False)).astype(
            np.int64
        )
        items.append(
            dict(
                fps=1000.0,
                total_num_frames=max(int(np.ceil(1000 * end)), int(ticks[-1]) + 1),
                frames_indices=ticks.tolist(),
            )
        )
    return items


# Each of four temporal groups must divide evenly into stride-8 memory slots.
WRITER_SIZES = {"448x256": (448, 256), "256x160": (256, 160)}


def writer_grid(size):
    width, height = WRITER_SIZES[size]
    return (4, height // 16, width // 16)


def writer_slots(size):
    t, h, w = writer_grid(size)
    return t * h * w // 4 // 8


def resize_chunk(frames, size):
    if size == "448x256":
        return frames
    import cv2

    return np.stack([cv2.resize(frame, WRITER_SIZES[size], interpolation=cv2.INTER_AREA)
                     for frame in frames])
