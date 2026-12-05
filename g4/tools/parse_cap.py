import re, struct, sys
L=open(sys.argv[1],"rb").read().decode("latin1").splitlines()
ev=[];cur=None;mode=None
for ln in L:
    m=re.search(r"\[cap\] fd=(\d+) nr=0x([0-9a-f]+) (size=(\d+) BEFORE|rc=(-?\d+) AFTER)",ln)
    if m:
        if m.group(4): cur={"nr":int(m.group(2),16),"size":int(m.group(4)),"in":b"","out":b"","rc":None}; ev.append(cur); mode="in"
        else:
            # attach AFTER to the most recent event with same nr lacking rc
            for e in reversed(ev):
                if e["nr"]==int(m.group(2),16) and e["rc"] is None: cur=e; break
            cur["rc"]=int(m.group(5)); mode="out"
        continue
    if "VII_DESCRIPTOR" in ln: mode="desc"; continue
    h=re.match(r"\s+([0-9a-f]{4}): ((?:[0-9a-f]{2} )+)",ln)
    if h and cur is not None and mode in("in","out"):
        cur[mode]+=bytes.fromhex(h.group(2).replace(" ",""))
names={0x06:"CREATE_GROUP",0x05:"SET_EVENTFD",0x11:"MAP_DMABUF",0x1a:"?0x1a",0x1b:"?0x1b",0x23:"VII_CMD",0x24:"VII_RESP",0x12:"UNMAP"}
for i,e in enumerate(ev):
    n=names.get(e["nr"],hex(e["nr"])); x=""
    try:
        if e["nr"]==0x11:
            off,sz,va=struct.unpack_from("<QQQ",e["in"],0); fd,fl,die=struct.unpack_from("<iII",e["in"],24); vao=struct.unpack_from("<Q",e["out"],16)[0]
            x=f"size=0x{sz:x} fd={fd} flags=0x{fl:x} die=0x{die:x} -> va=0x{vao:x}"
        elif e["nr"]==0x24:
            seq,code,cl,_,cid,ret=struct.unpack_from("<QHbBIQ",e["out"] or e["in"],0); x=f"rc={e['rc']} seq={seq} code=0x{code:x} cl={cl} retval=0x{ret:x}"
        elif e["nr"]==0x23:
            c=e["in"]; addr,dsz=struct.unpack_from("<QI",c,16)
            x=f"seq={struct.unpack_from('<Q',c,0)[0]} prio={c[10]} dma=0x{addr:x}/0x{dsz:x} qos={c[44]} cl=0x{c[45]:02x} rc={e['rc']}"
        else: x=f"rc={e['rc']} in={e['in'].hex()} out={e['out'].hex()}"
    except Exception as ex: x=f"(partial: {ex}) in={e['in'].hex()}"
    print(f"{i:2d} {n:13s} {x}")
