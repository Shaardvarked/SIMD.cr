"""Offline W1C00001 requests for W4. The image is read only as PE data."""
from hashlib import sha256
import struct

from w1a_binary import EXECUTE, require, span
from w1c_frames import HEADER, RESPONSE


def header(proof, batch):
    return HEADER.pack(len(proof["live"]), len(batch.expected), (batch.room+15)&~15)


def _tag(kind, address, size, image):
    if kind == "pointer":
        require(size == 8, "wire pointer size")
        return 2
    if kind == "switch":
        # contains() tests executable permission for equality. Tables occur
        # in both executable code sections and read-only data sections.
        require(image is not None, "switch table requires linked image")
        owners = [s for s in image.sections.values() if s.rva <= address < address+size <= s.rva+s.size]
        require(len(owners) == 1, "switch table section")
        return int(bool(owners[0].flags & EXECUTE))
    require(kind in ("code", "literal", "pdata", "xdata"), "wire range kind")
    return int(kind == "code")


def wire(proof, batch, image=None):
    ranges = bytearray()
    for address, kind, encoded in proof["live"]:
        raw = bytes.fromhex(encoded)
        tag = _tag(kind, address, len(raw), image)
        ranges += HEADER.pack(tag, address, len(raw))+raw
    return b"W1C00001"+proof["image"].encode("ascii")+header(proof,batch)+ranges+batch.rows


def check_packet(packet, proof, batch, image):
    """Check the serialized bytes against the PE and the sealed assignment.

    Use the consumer's fixed layouts, independent of the writer's tag helper.
    Pointer payloads contain RVAs, not the on-disk absolute address.
    """
    require(len(packet) >= 84 and packet[:8] == b"W1C00001", "wire magic")
    require(packet[8:72] == proof["image"].encode("ascii")
            and sha256(image.data).hexdigest() == proof["image"], "wire image")
    ranges, count, room = struct.unpack_from("<III", packet, 72)
    require(0 < ranges <= 65536 and 0 < count <= 1000000 and 256 <= room <= 8192
            and room % 16 == 0 and ranges == len(proof["live"]) and count == len(batch.expected)
            and room == (batch.room+15)//16*16, "wire header")
    pos, pointers = 84, {}
    for rva, kind, encoded in proof["live"]:
        tag, address, size = struct.unpack("<III", span(packet,pos,12))
        pos += 12
        require(address == rva and size > 0 and size*2 == len(encoded), "wire range extent")
        require(tag in (0,1,2) and (tag==2) == (kind=="pointer"), "wire range tag")
        require(kind == "switch" or (tag==1) == (kind=="code"), "wire executable tag")
        actual = image.read(address,size,code=tag==1)
        raw = span(packet,pos,size)
        if tag == 2:
            target = int.from_bytes(raw,"little")
            require(size == 8 and target < image.size
                    and int.from_bytes(actual,"little") == image.base+target, "wire pointer RVA")
            require(address not in pointers, "duplicate wire pointer")
            pointers[address] = target
        else:
            require(actual == raw, "wire image bytes")
        require(raw.hex() == encoded, "wire range payload")
        pos += size
    require(len(packet)-pos == count*120 and packet[pos:] == batch.rows, "wire request rows")
    return pointers


def check_pointers(pointers, base, loaded):
    """Compare target RVAs from a decoded packet against independently loaded slots."""
    require(loaded.keys() == pointers.keys() and
            all(loaded[slot] == base+target for slot,target in pointers.items()),
            "wire pointer base")


def check_response(proof, batch, response):
    require(response[:HEADER.size] == header(proof,batch) and
            len(response) == HEADER.size+len(batch.expected)*RESPONSE.size,
            "helper response extent or header")
    batch.check(list(RESPONSE.iter_unpack(response[HEADER.size:])))
