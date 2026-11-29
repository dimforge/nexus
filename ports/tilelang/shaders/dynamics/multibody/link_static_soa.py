"""Word access to Rust's quad-interleaved MultibodyLinkStatic records."""

import tilelang.language as T
from kernel_support import f32


def ls_quad_index(link, quad, stride, shift, layout):
    return (link * layout["ls_quads"] + quad) * stride + shift


def ls_word_index(link, word, stride, shift, layout):
    return 4 * ls_quad_index(link, word // 4, stride, shift, layout) + word % 4


def ls_int(statics, link, field, stride, batch, layout):
    return T.cast(
        statics[ls_word_index(link, layout[field], stride, batch, layout)], "int32"
    )


def ls_float(statics, link, word, stride, batch, layout):
    return f32(statics, ls_word_index(link, word, stride, batch, layout))
