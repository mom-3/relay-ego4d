from pathlib import Path
import sys
mb=int(sys.argv[1]);assert mb in [128,256,512]
src=Path('stream_orig.py').read_text()
src=src.replace('MB=128','MB='+str(mb))
src=src.replace("    z0,k0=write(pix)","""    import fixed
    fixed.prepare(writer,w)
    fixed.prepare(reader.model,r)
    z0,k0=write(pix)""")
Path('optimized.py').write_text(src)
