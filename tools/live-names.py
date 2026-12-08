# live-names.py LIVE_DIR [SHADER_SAVE_DIR] [REGEX]
# Prints LIVE_DIR/drawn.txt (written by LARP_LIVE_DIR's dump) with each stage hash named from the console
# shaders in SHADER_SAVE_DIR (LARP_SHADER_SAVE / launch.ps1 -ShaderSave: <hash>.<stage>.cdxil, whose
# strings hold the shader's name). With REGEX, only pipelines whose names match it.
# Workflow: launch with -Live, look at the broken thing, create LIVE_DIR/dump, run this, then put
# suspect hashes in LIVE_DIR/skip.txt one at a time and see what disappears.
import os, re, sys

live = sys.argv[1]
save = sys.argv[2] if len(sys.argv) > 2 else None
flt = re.compile(sys.argv[3], re.I) if len(sys.argv) > 3 else None
names = {}
if save and os.path.isdir(save):
    for f in os.listdir(save):
        if f.endswith('.cdxil'):
            m = re.search(rb'([A-Z]{2,3}_[A-Za-z0-9_]{6,}?)(?:_[0-9a-f]{8})?_Wrapped', open(os.path.join(save, f), 'rb').read())
            if m:
                names[f.split('.')[0]] = m.group(1).decode()
for line in open(os.path.join(live, 'drawn.txt'), encoding='utf-8'):
    n, key = line.rstrip('\n').split('\t')
    label = ' + '.join(f'{h}:{names.get(h, "?")}' for h in key.removeprefix('cs:').split('+'))
    if flt is None or flt.search(label):
        print(n, label)
