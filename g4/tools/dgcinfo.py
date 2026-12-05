# DGC0 v5 (G3/G4 DarwiNN) structural summary — prototype for the C parser in libnpu_g4. Analysis only.
import struct, sys
def rd(B):
    u8=lambda o:B[o]; u16=lambda o:struct.unpack_from("<H",B,o)[0]; u32=lambda o:struct.unpack_from("<I",B,o)[0]; i32=lambda o:struct.unpack_from("<i",B,o)[0]
    def fld(t,i):
        vt=t-i32(t); vs=u16(vt)
        if 4+2*i>=vs: return None
        fo=u16(vt+4+2*i); return t+fo if fo else None
    def ref(a): return a+u32(a)
    def vec(a): v=ref(a); return v+4,u32(v)
    def vtab(a): d,n=vec(a); return [d+4*k+u32(d+4*k) for k in range(n)]
    def s(a): v=ref(a); return B[v+4:v+4+u32(v)].decode("latin1")
    return u8,u16,u32,i32,fld,ref,vec,vtab,s
for fn in sys.argv[1:]:
    B=open(fn,"rb").read(); base=B.find(b"DGC0",0,0x10000)-4
    if base<0: print(f"== {fn}: no DGC0 id"); continue
    B=B[base:]; u8,u16,u32,i32,fld,ref,vec,vtab,s=rd(B)
    print(f"== {fn}  {len(B)} B  wrapper={base} B")
    root=u32(0); a=fld(root,0); xoff,xsz=vec(a)
    print(f"  DWS0 exec @0x{xoff:x} size 0x{xsz:x}  (+ end 0x{xoff+xsz:x})  ver={u32(fld(root,3)) if fld(root,3) else None}")
    D=xoff; dr=D+u32(D)
    # graphs
    for gi,g in enumerate(vtab(fld(dr,3))):
        vals=vtab(fld(g,0)); name=s(fld(g,4)) if fld(g,4) else ""
        def idxs(f):
            a=fld(g,f); 
            if a is None: return []
            return [ (u32(fld(t,0)) if fld(t,0) else 0) for t in vtab(a)]
        print(f"  graph[{gi}] '{name}' values={len(vals)} inputs={idxs(1)} outputs={idxs(2)}")
        for vi,v in enumerate(vals):
            nm=s(fld(v,2)) if fld(v,2) else "?"
            d,n=vec(fld(v,0)) if fld(v,0) else (0,0)
            shp=[i32(d+4*k) for k in range(n)]
            k6=u8(fld(v,1)) if fld(v,1) else None; k7=u8(fld(v,5)) if fld(v,5) else None
            kk=u8(fld(v,1)) if fld(v,1) else None
            print(f"     val[{vi}] {nm!r:48s} dims={shp} f1(u8)={k6} f5(u8)={k7}")
        for oi,op in enumerate(vtab(fld(g,3))):
            opc=u8(fld(op,0)) if fld(op,0) else 0; on=s(fld(op,5)) if fld(op,5) else ""
            ins=[ (u32(fld(t,0)) if fld(t,0) else 0) for t in vtab(fld(op,4))] if fld(op,4) else []
            outs=[ (u32(fld(t,0)) if fld(t,0) else 0) for t in vtab(fld(op,3))] if fld(op,3) and u32(fld(op,3))<0x10000 and False else None
            print(f"     op[{oi}] kind={opc} {on} in_vals={ins}")
            if opc==2:
                pl=ref(fld(op,1)); ea,en=vec(fld(pl,0))
                er=ea+u32(ea); exs=vtab(fld(er,1))
                for xi,x in enumerate(exs):
                    nm=s(fld(x,0)); 
                    def layers(f):
                        a=fld(x,f)
                        if a is None: return []
                        return [(s(fld(L,2)) if fld(L,2) else "?", u32(fld(L,0)) if fld(L,0) else 0, u32(fld(L,1)) if fld(L,1) else 0, u32(fld(L,3)) if fld(L,3) else 0) for L in vtab(a)]
                    sc=[u32(fld(x,k)) if fld(x,k) else 0 for k in (10,11,12,13,14)]
                    print(f"        exec[{xi}] {nm} (inner FB @0x{ea:x} {en} B) scratch/sizes={[hex(v) for v in sc]}")
                    for tag,f in (("in",3),("out",4),("param",20)):
                        for L in layers(f): print(f"           {tag:5s} {L[0]!r:44s} off=0x{L[1]:x} size={L[2]} size2={L[3]}")
