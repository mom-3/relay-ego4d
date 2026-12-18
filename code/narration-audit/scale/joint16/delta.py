"""Lossless uint32 deltas against final.pt. Run with Python + numpy.
python delta.py restore final.pt rlfinal.delta /path/rlfinal.pt
python delta.py verify final.pt preweights.delta
"""
import numpy as np
import struct,zlib,sys,hashlib,zipfile,os
from pathlib import Path
def spans(base,target):
    with zipfile.ZipFile(base) as b,zipfile.ZipFile(target) as f:
        ref={i.filename.partition('/')[2]:i for i in b.infolist()}
        def offset(z,i):
            z.fp.seek(i.header_offset+26)
            return i.header_offset+30+sum(struct.unpack('<HH',z.fp.read(4)))
        pos=0
        for i in f.infolist():
            k=i.filename.partition('/')[2];a=ref.get(k)
            if not (k.startswith('data/') and a and a.file_size==i.file_size and i.file_size%4==0 and i.file_size>=4096 and a.compress_type==i.compress_type==0):continue
            at=offset(f,i)
            assert at>=pos
            if at>pos:yield -1,at-pos
            yield offset(b,a),i.file_size
            pos=at+i.file_size
        yield -1,os.path.getsize(target)-pos
def pack(base,target,dest):
    sha=hashlib.sha256()
    with open(base,'rb') as ref,open(target,'rb') as src,open(dest+'.tmp','wb') as f:
        f.write(b'DLT1'+bytes(32))
        for off,n in spans(base,target):
            if off>=0:ref.seek(off)
            while n:
                size=min(n,4<<20)
                raw=src.read(size);assert len(raw)==size
                sha.update(raw)
                if off>=0:
                    d=np.frombuffer(raw,'<u4')-np.frombuffer(ref.read(size),'<u4')
                    raw=((d<<1)^(d.view('<i4')>>31).view('<u4')).view('u1').reshape(-1,4).T.tobytes()
                buf=zlib.compress(raw,2)
                f.write(struct.pack('<qII',off,size,len(buf)));f.write(buf)
                if off>=0:off+=size
                n-=size
        assert not src.read(1)
        f.seek(4);f.write(sha.digest())
    os.replace(dest+'.tmp',dest)
    print('packed',dest,os.stat(dest).st_size,sha.hexdigest())
def restore(base,delta,dest=None):
    sha=hashlib.sha256()
    out=open(dest,'xb') if dest else None
    with open(base,'rb') as ref,open(delta,'rb') as f:
        assert f.read(4)==b'DLT1'
        digest=f.read(32)
        while h:=f.read(16):
            off,size,n=struct.unpack('<qII',h)
            raw=zlib.decompress(f.read(n))
            assert len(raw)==size
            if off>=0:
                ref.seek(off)
                u=np.frombuffer(raw,'u1').reshape(4,-1).T.copy().view('<u4').ravel()
                raw=((u>>1)^(-(u&1)))+np.frombuffer(ref.read(size),'<u4')
            sha.update(raw)
            if out:out.write(raw)
    if out:out.close()
    assert sha.digest()==digest
    print('verified',delta,sha.hexdigest())
if __name__=='__main__':(pack if sys.argv[1]=='pack' else restore)(*sys.argv[2:])
