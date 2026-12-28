"""Q4_0 and Q4_K_M weight repacking planes for the WGSL GEMV harness."""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------------------------
# Repacking: kernel_evo's q (int8 [-8, 7]) + f32 scale planes -> f16 scales + u32 nibble words.
# Same 18 bytes per 32-weight block as ggml Q4_0 (2 + 16), but two aligned arrays instead of the
# interleaved 18-byte struct. Byte j of the 16 nibble bytes holds weight j (low nibble, unsigned
# q + 8) and weight j + 16 (high nibble); 4 bytes per u32 word, little-endian.
# ---------------------------------------------------------------------------------------------
def pack_q4_0(q, scale):
    """Pack kernel_evo Q4_0 arrays into (scales_f16, nibble_words_u32).

    q: (rows, cols) integer in [-8, 7]; scale: (rows, cols // 32) float.
    Returns scales float16 (rows, nblocks) and words uint32 (rows * nblocks * 4,).
    """
    q = np.asarray(q)
    scale = np.asarray(scale)
    rows, cols = q.shape
    assert cols % 32 == 0
    nblocks = cols // 32
    assert scale.shape == (rows, nblocks)
    u = (q.reshape(rows, nblocks, 32).astype(np.int16) + 8).astype(np.uint8)
    assert int(u.min()) >= 0 and int(u.max()) <= 15
    bytes16 = (u[:, :, :16] | (u[:, :, 16:] << 4)).astype(np.uint8)  # (rows, nblocks, 16)
    b = bytes16.reshape(rows, nblocks, 4, 4)
    words = (b[..., 0].astype(np.uint32)
             | (b[..., 1].astype(np.uint32) << 8)
             | (b[..., 2].astype(np.uint32) << 16)
             | (b[..., 3].astype(np.uint32) << 24)).reshape(-1)
    scales_f16 = scale.astype(np.float16)
    # 2 + 16 = 18 bytes per 32-weight block, same size as ggml Q4_0.
    total = int(scales_f16.nbytes + words.nbytes)
    assert total == rows * cols * 18 // 32
    return scales_f16, words.astype(np.uint32)


def unpack_q4_0(words, rows, cols):
    """Inverse of the nibble plane in pack_q4_0 (scales are separate); returns int8 (rows, cols)."""
    rows, cols = int(rows), int(cols)
    nblocks = cols // 32
    words = np.asarray(words, dtype=np.uint32).reshape(rows, nblocks, 4)
    bytes16 = np.empty((rows, nblocks, 16), dtype=np.uint8)
    for w in range(4):
        word = words[:, :, w]
        for j in range(4):
            bytes16[:, :, 4 * w + j] = ((word >> np.uint32(8 * j)) & np.uint32(0xFF)).astype(np.uint8)
    u = np.empty((rows, nblocks, 32), dtype=np.uint8)
    u[:, :, :16] = bytes16 & 0x0F
    u[:, :, 16:] = bytes16 >> 4
    return (u.reshape(rows, cols).astype(np.int16) - 8).astype(np.int8)


# ---------------------------------------------------------------------------------------------
# Q4_K_M repacking: kernel_evo's real ggml block_q4_K layout (256 weights / 144 bytes) into
# two 4-byte-aligned planes.  ggml stores one interleaved 144-byte struct per block:
#   half d (2) + half dmin (2) + uint8 scales[12] (packed 6-bit sc/m via get_scale_min_k4)
#   + uint8 qs[128] (four groups of 64 weights: low nibble = first 32, high nibble = next 32).
# Repacked layout (same 144 bytes per 256-weight block, NOT ggml's interleaved struct):
#   meta: 4 x u32 per block = word0: fp16 d bits (low 16) | fp16 dmin bits (high 16),
#         words 1..3: the 12 scale/min bytes little-endian (byte k = word (k//4), shift 8*(k%4)).
#   qs:   32 x u32 per block = the 128 nibble bytes little-endian (word w = bytes 4w..4w+3).
# The 6-bit scale/min packing itself is kept untouched; the WGSL shader decodes it exactly like
# get_scale_min_k4.  Total bytes: 4*4 + 32*4 = 144.
# ---------------------------------------------------------------------------------------------
def pack_q4_k(blocks):
    """Repack a kernel_evo block_q4_K dict into (meta_u32, qs_u32).

    blocks: {"d": fp16 (rows, nb), "dmin": fp16 (rows, nb), "scales": uint8 (rows, nb, 12),
    "qs": uint8 (rows, nb, 128)}.  Returns meta uint32 (rows, nb, 4) and qs uint32 (rows, nb, 32).
    """
    d = np.asarray(blocks["d"], dtype=np.float16)
    dmin = np.asarray(blocks["dmin"], dtype=np.float16)
    scales = np.asarray(blocks["scales"], dtype=np.uint8)
    qs = np.asarray(blocks["qs"], dtype=np.uint8)
    rows, nb = d.shape
    assert dmin.shape == (rows, nb) and scales.shape == (rows, nb, 12) and qs.shape == (rows, nb, 128)
    d_bits = d.view(np.uint16).astype(np.uint32)
    dmin_bits = dmin.view(np.uint16).astype(np.uint32)
    word0 = d_bits | (dmin_bits << 16)

    def bytes_to_words(raw):
        b = raw.reshape(*raw.shape[:-1], raw.shape[-1] // 4, 4).astype(np.uint32)
        return (b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16) | (b[..., 3] << 24)).astype(np.uint32)

    scale_words = bytes_to_words(scales)          # (rows, nb, 3)
    meta = np.concatenate([word0[..., None], scale_words], axis=-1).astype(np.uint32)
    qs_words = bytes_to_words(qs)                 # (rows, nb, 32)
    # 16 + 128 = 144 bytes per 256-weight block, same size as ggml block_q4_K.
    total = int(meta.nbytes + qs_words.nbytes)
    assert total == rows * nb * 144
    return meta, qs_words


def unpack_q4_k(meta, qs_words, rows, nb):
    """Inverse of pack_q4_k; returns a block_q4_K dict accepted by kernel_evo.dequant_q4_k."""
    rows, nb = int(rows), int(nb)
    meta = np.asarray(meta, dtype=np.uint32).reshape(rows, nb, 4)
    qs_words = np.asarray(qs_words, dtype=np.uint32).reshape(rows, nb, 32)
    word0 = meta[..., 0]
    d = (word0 & 0xFFFF).astype(np.uint16).view(np.float16)
    dmin = ((word0 >> 16) & 0xFFFF).astype(np.uint16).view(np.float16)

    def words_to_bytes(words):
        out = np.empty(words.shape[:-1] + (words.shape[-1] * 4,), dtype=np.uint8)
        for j in range(4):
            out[..., j::4] = ((words >> np.uint32(8 * j)) & np.uint32(0xFF)).astype(np.uint8)
        return out

    scales = words_to_bytes(meta[..., 1:4])
    qs = words_to_bytes(qs_words)
    return {"d": d, "dmin": dmin, "scales": scales, "qs": qs}
