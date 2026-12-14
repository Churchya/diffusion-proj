"""Diagnostic plate of a development-only failure, not a benchmark."""
from PIL import Image,ImageDraw,ImageFont
import numpy as np
from hashlib import sha256
from pathlib import Path
import json

def digest(b):
    return sha256(b).hexdigest()
def font(size,bold=False):
    f='Bold' if bold else 'Regular'
    try:
        name = 'LiberationSans-' + f + '.ttf'
        found = ImageFont.truetype(name, size)
        # Some systems ship two versions. Prefer v2, as in the archived plate.
        other = Path(found.path).parent.parent / 'liberation2' / name
        return ImageFont.truetype(str(other), size) if other.is_file() else found
    except OSError:
        return ImageFont.load_default(size=size)

def render(base, guard, gx, ref, out):
    images=[base['overlay'],base['baseline'],guard,gx,ref]
    labels=['Mask preview','Archived output','SATR-G','G + cross-check','Clean reference']
    ids=list(range(68,77))
    x,y,w,h=42,10,144,175
    stride=w+10
    X=[10+i*stride for i in range(len(labels))]
    Y=49
    frames=[]
    values=[]
    for t in ids:
        frame=Image.new('RGB',(10+stride*5,Y+h+10),'#FAFAF8')
        d=ImageDraw.Draw(frame)
        d.text((10,5),f'DEV    /    M_0017    /    frame {t:02d}    /    post hoc registration diagnostic',font=font(14,True),fill='#162535')
        d.text((10+stride*5-10,5),'16 fps   |   native crop',anchor='ra',font=font(13),fill='#425366')
        v=[]
        for i,(name,a) in enumerate(zip(labels,images)):
            d.text((X[i],28),name,font=font(13),fill='#2E4255')
            crop=a[t,y:y+h,x:x+w]
            frame.paste(Image.fromarray(crop),(X[i],Y))
            v.append(digest(crop.tobytes()))
        values.append(v)
        frames.append(frame)
    path=out/'DEV_M17_f72.webp'
    durations=[63,62]*4+[63]
    frames[4].save(path.with_suffix('.png'))
    frames[0].save(path,save_all=True,append_images=frames[1:],lossless=True,method=6,duration=durations,loop=0)
    play=Image.open(path)
    assert play.n_frames==len(ids)
    for j,t in enumerate(ids):
        play.seek(j)
        frame=np.asarray(play.convert('RGB'))
        assert np.array_equal(frame,np.asarray(frames[j]))
        assert play.info['duration']==durations[j]
        for i,a in enumerate(images):
            assert np.array_equal(frame[Y:Y+h,X[i]:X[i]+w], a[t,y:y+h,x:x+w])
    assert np.array_equal(np.asarray(Image.open(path.with_suffix('.png'))),np.asarray(frames[4]))
    manifest=dict(source='M_0017',scope='post hoc development case; not part of the frozen method',
        xywh_after_top_trim33=[x,y,w,h],ids=ids,duration_ms=durations,labels=labels,
        top=Y,lefts=X,panel_sha256=values,webp_sha256=digest(path.read_bytes()),
        png_sha256=digest(path.with_suffix('.png').read_bytes()),verified_panels=5*len(ids))
    path.with_suffix('.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('verified',manifest['verified_panels'],'raster panels,',sum(durations),'ms')
