"""Check PE loader fixups against the independently reconstructed live ranges."""
from bisect import bisect_left
import struct

from w1a_binary import EXECUTE, READ, WRITE, require, span, unpack


def directory(image):
    header = unpack("I",image.data,60)[0] + 24
    require(unpack("H",image.data,header-4)[0]>=160 and
            unpack("I",image.data,header+108)[0]>=6, "no base relocation entry")
    start,size = unpack("II",image.data,header+152)
    if not size:
        require(not start,"empty base relocation directory")
        return b""
    # A discardable .reloc need not be present in memory after loading.
    sections = [s for s in image.sections.values() if s.rva<=start<start+size<=s.rva+s.size]
    require(len(sections)==1 and sections[0].flags & (READ|WRITE|EXECUTE)==READ,
            "base relocation directory bounds")
    return span(sections[0].data,start-sections[0].rva,size)


def blocks(data):
    offset = 0
    while offset<len(data):
        page,length = unpack("II",data,offset)
        require(page%4096==0 and length>=8 and length%4==0, "invalid base relocation block")
        yield page,span(data,offset+8,length-8)
        offset += length


def verify(data, size, ranges):
    # AMD64 fixtures emit only ABSOLUTE padding and DIR64. Preserve duplicates
    # and consider every byte a loader write can touch, even before a range.
    sites = []
    for page,entries in blocks(data):
        for entry, in struct.iter_unpack("<H",entries):
            kind,offset = divmod(entry,4096)
            if not kind:
                continue
            require(kind==10 and page+offset+8<=size,"unsupported base relocation")
            sites.append(page+offset)
    sites.sort()
    for address,kind,length in ranges:
        left = bisect_left(sites,address-7)
        right = bisect_left(sites,address+length)
        if kind=="pointer":
            require(length==8 and right==left+1 and sites[left]==address,
                    "wrong pointer base relocation")
        else:
            require(left==right,"unexpected base relocation into "+kind)


def check_relocations(image, ranges):
    verify(directory(image), image.size, ranges)


def controls(ctx, image, ranges):
    data = directory(image)
    code = next(a for a,k,n in ranges if k=="code" and n>=8)
    target = next(a for a,k,n in ranges if k=="pointer")
    offset = 8
    for page,entries in blocks(data):
        if page == (target & ~4095):
            entry = 0xa000 | (target & 4095)
            positions = [i for i,(v,) in enumerate(struct.iter_unpack("<H",entries)) if v==entry]
            if positions:
                offset += 2*positions[0]
                break
        offset += 8+len(entries)
    else:
        raise ValueError("missing pointer relocation control")

    def extra(addr):
        return data + struct.pack("<IIHH",addr & ~4095,12,0xa000 | (addr & 4095),0)

    def check(raw):
        verify(raw,image.size,ranges)

    for label,bad,why in (
        ("removed",data[:offset]+bytes(2)+data[offset+2:],"wrong pointer base relocation"),
        ("duplicate",extra(target),"wrong pointer base relocation"),
        ("code",extra(code),"unexpected base relocation into code"),
        ("partial",extra(code-7),"unexpected base relocation into code"),
    ):
        ctx.pair("base-reloc-"+label,"mapping","DIR64",data,bad,check,why)
