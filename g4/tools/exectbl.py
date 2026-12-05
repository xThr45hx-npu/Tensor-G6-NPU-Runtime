import struct, sys
for fn in sys.argv[1:]:
    B=open(fn,"rb").read(); B=B[B.find(b"DGC0")-4:]
    u32=lambda o:struct.unpack_from("<I",B,o)[0]; i32=lambda o:struct.unpack_from("<i",B,o)[0]; u16=lambda o:struct.unpack_from("<H",B,o)[0]
    def fld(t,i):
        vt=t-i32(t); vs=u16(vt)
        if 4+2*i>=vs: return None
        o=u16(vt+4+2*i); return t+o if o else None
    ref=lambda a:a+u32(a)
    def vtab(a): v=ref(a); return [v+4+4*k+u32(v+4+4*k) for k in range(u32(v))]
    root=u32(0); d=ref(fld(root,0))+4; dr=d+u32(d)
    g=vtab(fld(dr,3))[0]
    for op in vtab(fld(g,3)):
        if B[fld(op,0)]!=2: continue
        pl=ref(fld(op,1)); ea=ref(fld(pl,0))+4; er=ea+u32(ea); x=vtab(fld(er,1))[0]
        vt=x-i32(x); vs=u16(vt); fo=[u16(vt+4+2*i) for i in range((vs-4)//2)]
        print(fn.split('/')[-1]); 
        print("  exec fields:", " ".join(f"f{i}@{o}={B[x+o] if o%4 else u32(x+o):#x}" for i,o in enumerate(fo) if o))
        print("  payload fields:", [(i, hex(u32(fld(pl,i))) if fld(pl,i) and (fld(pl,i)-pl)%4==0 else (B[fld(pl,i)] if fld(pl,i) else None)) for i in range(6)])
