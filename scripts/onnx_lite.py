"""Minimal ONNX protobuf reader (no third-party deps) for small conv models."""

import struct


def _varint(buf, pos):
    result = shift = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if b < 0x80:
            return result, pos
        shift += 7


def fields(buf):
    pos = 0
    while pos < len(buf):
        key, pos = _varint(buf, pos)
        num, wire = key >> 3, key & 7
        if wire == 0:
            val, pos = _varint(buf, pos)
        elif wire == 1:
            val = buf[pos:pos + 8]
            pos += 8
        elif wire == 2:
            size, pos = _varint(buf, pos)
            val = buf[pos:pos + size]
            pos += size
        elif wire == 5:
            val = buf[pos:pos + 4]
            pos += 4
        else:
            raise ValueError(f"wire type {wire}")
        yield num, wire, val


def _packed_varints(val):
    out, pos = [], 0
    while pos < len(val):
        v, pos = _varint(val, pos)
        out.append(v)
    return out


def parse_tensor(buf):
    dims, name, raw, floats, dtype = [], "", b"", [], 1
    for num, wire, val in fields(buf):
        if num == 1:
            dims += _packed_varints(val) if wire == 2 else [val]
        elif num == 2:
            dtype = val
        elif num == 4:
            floats += list(struct.unpack(f"<{len(val) // 4}f", val)) if wire == 2 else [struct.unpack("<f", val)[0]]
        elif num == 8:
            name = val.decode()
        elif num == 9:
            raw = val
    if dtype != 1:
        raise ValueError(f"{name}: only float32 tensors supported, got dtype {dtype}")
    data = list(struct.unpack(f"<{len(raw) // 4}f", raw)) if raw else floats
    return name, dims, data


def parse_attr(buf):
    name, value = "", None
    ints = []
    for num, wire, val in fields(buf):
        if num == 1:
            name = val.decode()
        elif num == 2:
            value = struct.unpack("<f", val)[0]
        elif num == 3:
            value = val
        elif num == 4:
            value = val.decode(errors="replace")
        elif num == 5:
            value = parse_tensor(val)
        elif num == 8:
            ints += _packed_varints(val) if wire == 2 else [val]
    if ints:
        value = ints
    return name, value


def parse_node(buf):
    node = {"inputs": [], "outputs": [], "op": "", "name": "", "attrs": {}}
    for num, _, val in fields(buf):
        if num == 1:
            node["inputs"].append(val.decode())
        elif num == 2:
            node["outputs"].append(val.decode())
        elif num == 3:
            node["name"] = val.decode()
        elif num == 4:
            node["op"] = val.decode()
        elif num == 5:
            k, v = parse_attr(val)
            node["attrs"][k] = v
    return node


def load(path):
    model = open(path, "rb").read()
    graph = next(val for num, _, val in fields(model) if num == 7)
    nodes, inits, inputs, outputs = [], {}, [], []
    for num, _, val in fields(graph):
        if num == 1:
            nodes.append(parse_node(val))
        elif num == 5:
            name, dims, data = parse_tensor(val)
            inits[name] = (dims, data)
        elif num in (11, 12):
            name = next(v.decode() for n, _, v in fields(val) if n == 1)
            (inputs if num == 11 else outputs).append(name)
    for node in nodes:
        if node["op"] == "Constant" and "value" in node["attrs"]:
            _, dims, data = node["attrs"]["value"]
            inits[node["outputs"][0]] = (dims, data)
    return {"nodes": nodes, "inits": inits, "inputs": inputs, "outputs": outputs}


if __name__ == "__main__":
    import sys

    g = load(sys.argv[1])
    print("inputs", g["inputs"], "outputs", g["outputs"])
    for node in g["nodes"]:
        shapes = [g["inits"][i][0] if i in g["inits"] else i for i in node["inputs"]]
        attrs = {k: (v if not isinstance(v, tuple) else "tensor") for k, v in node["attrs"].items()}
        print(node["op"], shapes, "->", node["outputs"], attrs)
