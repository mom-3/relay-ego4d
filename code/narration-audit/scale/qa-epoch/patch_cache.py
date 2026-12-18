from pathlib import Path
p=Path('cache.py')
s=Path('../qa500/cache.py').read_text().replace('range(1+(N-1)//512)','range(json.load(open("prefix.json"))[arm],1+(N-1)//512)').replace("    def write(x):","    def reference(x):")
s=s.replace('        out=[]','''            pix=pixels(sample.cuda())
            original=reference(pix)
            import fixed,exact_rms,silu
            fixed.prepare(model,w)
            if Path('headers/usr/include/python3.12/Python.h').exists():
                os.environ['C_INCLUDE_PATH']=os.path.abspath('headers/usr/include/python3.12')+':'+os.path.abspath('headers/usr/include')
                import fused_rope
                fused_rope.mode(2)
            exact_rms.setdims([128,2048])
            silu.activate(True)
            def write(x):
                w['pixel_values']=x
                h=model(**w,use_cache=False).last_hidden_state
                return h.index_select(1,wm).view(bs,8,112,2048).mean(2)
            assert torch.equal(original,write(pix))
            print("Writer frozen, BF16 feature parity OK")
        out=[]''')
p.write_text(s)
