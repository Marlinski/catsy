#!/usr/bin/env python3
"""Convert a PyTorch checkpoint (zip format) to an F32 GGUF, safely.

The checkpoint's pickle is never executed: `pickletools.genops` walks the
opcodes and a tiny stack machine rebuilds only what a state dict contains
(dicts, tuples, tensors pointing at raw storages). Any other global is kept as
an inert tag. Stdlib only; run with `python3 -I`.

    python3 -I scripts/torch_to_gguf.py out.gguf model.pth voice.ff_siwis=ff_siwis.pt meta:kokoro.config=@config.json

Tensor names are the state-dict paths joined with '.'. 2-D+ tensors keep
PyTorch's shape (GGUF dims are stored reversed, fastest first).
"""
import array
import pickletools
import struct
import sys
import zipfile


class Tag:
    def __init__(self, module, name):
        self.module, self.name = module, name

    def __repr__(self):
        return f"{self.module}.{self.name}"


class Tensor:
    def __init__(self, storage, offset, shape, stride):
        self.storage, self.offset, self.shape, self.stride = storage, offset, tuple(shape), tuple(stride)


DTYPES = {"FloatStorage": ("f", 4), "HalfStorage": ("e", 2), "BFloat16Storage": ("bf16", 2), "LongStorage": ("q", 8)}


def load(path):
    z = zipfile.ZipFile(path)
    pkl = next(n for n in z.namelist() if n.endswith("data.pkl"))
    root = pkl[: -len("data.pkl")]
    data = z.read(pkl)
    stack, memo, marks = [], {}, []

    def pop_mark():
        i = marks.pop()
        items = stack[i:]
        del stack[i:]
        return items

    for op, arg, _ in pickletools.genops(data):
        n = op.name
        if n in ("PROTO", "FRAME", "STOP"):
            continue
        elif n in ("EMPTY_DICT",):
            stack.append({})
        elif n in ("EMPTY_LIST",):
            stack.append([])
        elif n == "EMPTY_TUPLE":
            stack.append(())
        elif n == "MARK":
            marks.append(len(stack))
        elif n in ("BINUNICODE", "SHORT_BINUNICODE", "UNICODE", "BINUNICODE8"):
            stack.append(arg)
        elif n in ("BININT", "BININT1", "BININT2", "LONG1", "INT", "LONG"):
            stack.append(int(arg))
        elif n == "BINFLOAT":
            stack.append(float(arg))
        elif n == "NONE":
            stack.append(None)
        elif n == "NEWTRUE":
            stack.append(True)
        elif n == "NEWFALSE":
            stack.append(False)
        elif n == "GLOBAL":
            mod, name = arg.split(" ", 1)
            stack.append(Tag(mod, name))
        elif n == "STACK_GLOBAL":
            name = stack.pop()
            mod = stack.pop()
            stack.append(Tag(mod, name))
        elif n in ("BINPUT", "LONG_BINPUT", "PUT"):
            memo[arg] = stack[-1]
        elif n == "MEMOIZE":
            memo[len(memo)] = stack[-1]
        elif n in ("BINGET", "LONG_BINGET", "GET"):
            stack.append(memo[arg])
        elif n == "TUPLE":
            stack.append(tuple(pop_mark()))
        elif n == "TUPLE1":
            stack.append((stack.pop(),))
        elif n == "TUPLE2":
            b, a = stack.pop(), stack.pop()
            stack.append((a, b))
        elif n == "TUPLE3":
            c, b, a = stack.pop(), stack.pop(), stack.pop()
            stack.append((a, b, c))
        elif n == "LIST":
            stack.append(list(pop_mark()))
        elif n == "APPEND":
            v = stack.pop()
            stack[-1].append(v)
        elif n == "APPENDS":
            items = pop_mark()
            stack[-1].extend(items)
        elif n == "SETITEM":
            v, k = stack.pop(), stack.pop()
            stack[-1][k] = v
        elif n == "SETITEMS":
            items = pop_mark()
            d = stack[-1]
            for i in range(0, len(items), 2):
                d[items[i]] = items[i + 1]
        elif n == "BINPERSID":
            pid = stack.pop()  # ('storage', StorageTag, key, location, numel)
            stack.append(("storage", pid[1].name, root + "data/" + str(pid[2])))
        elif n == "REDUCE":
            args, fn = stack.pop(), stack.pop()
            if isinstance(fn, Tag) and fn.name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
                stack.append(Tensor(args[0], args[1], args[2], args[3]))
            elif isinstance(fn, Tag) and fn.name == "_rebuild_parameter":
                stack.append(args[0])
            elif isinstance(fn, Tag) and fn.name == "OrderedDict":
                stack.append({})
            else:
                stack.append(("inert", repr(fn), args))
        elif n == "BUILD":
            stack.pop()  # state of the object below: ignored
        elif n == "NEWOBJ":
            args, cls = stack.pop(), stack.pop()
            stack.append(("inert", repr(cls), args))
        else:
            raise SystemExit(f"unsupported pickle opcode {n}")
    return z, stack[-1]


def flatten(obj, prefix=""):
    if isinstance(obj, Tensor):
        yield prefix, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from flatten(v, f"{prefix}.{k}" if prefix else str(k))


def tensor_f32(z, t):
    kind, stype, key = t.storage
    code, size = DTYPES[stype]
    raw = z.read(key)
    numel = 1
    for s in t.shape:
        numel *= s
    # contiguous check (row-major)
    exp, acc = [], 1
    for s in reversed(t.shape):
        exp.append(acc)
        acc *= s
    contiguous = tuple(reversed(exp)) == t.stride or numel <= 1
    if code == "bf16":
        u = array.array("H", raw)
        vals = array.array("f", struct.unpack(f"<{len(u)}f", b"".join(struct.pack("<I", x << 16) for x in u)))
    else:
        vals = array.array(code, raw)
        if code != "f":
            vals = array.array("f", (float(x) for x in vals))
    if contiguous:
        return vals[t.offset : t.offset + numel]
    # general strided gather
    out = array.array("f", bytes(4 * numel))
    idx = [0] * len(t.shape)
    for i in range(numel):
        p = t.offset + sum(a * b for a, b in zip(idx, t.stride))
        out[i] = vals[p]
        for d in range(len(idx) - 1, -1, -1):
            idx[d] += 1
            if idx[d] < t.shape[d]:
                break
            idx[d] = 0
    return out


def write_gguf(path, tensors, meta):
    ALIGN = 32

    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b

    h = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta)))
    for k, v in meta.items():
        h += s(k) + struct.pack("<I", 8) + s(v)
    off = 0
    for name, shape, data in tensors:
        dims = list(reversed(shape)) or [1]
        h += s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        h += struct.pack("<IQ", 0, off)
        off = (off + len(data) * 4 + ALIGN - 1) // ALIGN * ALIGN
    h += bytes((-len(h)) % ALIGN)
    with open(path, "wb") as f:
        f.write(h)
        for _, _, data in tensors:
            b = data.tobytes()
            f.write(b)
            f.write(bytes((-len(b)) % ALIGN))


def main():
    """torch_to_gguf.py out.gguf [prefix=]model.pth ... [meta:key=@file] ..."""
    dst = sys.argv[1]
    tensors, meta = [], {"general.architecture": "torch-f32"}
    for item in sys.argv[2:]:
        if item.startswith("meta:"):
            k, v = item[5:].split("=", 1)
            meta[k] = open(v[1:], encoding="utf-8").read() if v.startswith("@") else v
            continue
        prefix, path = item.split("=", 1) if "=" in item else ("", item)
        z, obj = load(path)
        for name, t in flatten(obj, prefix):
            tensors.append((name, list(t.shape), tensor_f32(z, t)))
    write_gguf(dst, tensors, meta)
    total = sum(len(d) for _, _, d in tensors)
    print(f"{len(tensors)} tensors, {total / 1e6:.1f} M values -> {dst}")


if __name__ == "__main__":
    main()
