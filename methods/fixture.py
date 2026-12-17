"""Build deterministic retrieval test pages. The included PNGs are the frozen inputs."""
import hashlib,itertools,json,random
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np
dest=Path(__file__).resolve().parent/'pages'
def build():
    dest.mkdir(exist_ok=True)
    fonts={i:ImageFont.truetype('DejaVuSans.ttf',i) for i in (22,28,34)}
    cases=[]
    for task in ['bars','route']:
      for seed in range(12):
        rng=random.Random(982+seed)
        areas=rng.sample('Harbor Valley Summit Prairie Forest Lakeside Central Coastal Riverside Orchard Hilltop Eastport Northfield Midtown'.split(),2)
        x,y=rng.sample('Maple Cedar Ash Willow Elm Oak Birch Pine Olive Cherry Linden Aspen Palm Holly'.split(),2)
        low=rng.choice([20,30,40]); high=rng.choice([60,70,80])
        for view in ['graphic','explicit']:
            docs=[];images=[]
            for signs in itertools.product([1,-1],repeat=2):
                im=Image.new('RGB',(768,768),'#f2f5f7');g=ImageDraw.Draw(im)
                def label(x,y,t,s=28,c='#142d40',a='lm'):
                    g.text((x,y),t,font=fonts[s],fill=c,anchor=a)
                label(38,46,'Quarterly sales' if task=='bars' else 'Direct routes',34)
                for j,title in enumerate(areas):
                    h=92+332*j
                    g.rounded_rectangle((26,h,742,h+308),14,fill='white',outline='#d4e0ea',width=2)
                    label(60,h+43,title+' district',28)
                    g.line((60,h+82,704,h+82),fill='#dae3ec',width=2)
                    a,b=(x,y) if signs[j]>0 else (y,x)
                    if task=='bars':
                        if view=='explicit':label(590,h+45,'Units',22)
                        for row,name in enumerate([x,y]):
                            val=high if name==a else low
                            k=h+145+90*row
                            label(60,k,name)
                            if view=='graphic':g.rectangle((216,k-23,216+5*val,k+23),fill='#147878')
                            else:label(616,k,str(val),34,a='mm')
                        if view=='graphic':g.line((216,h+107,216,h+272),fill='#234653',width=3)
                    elif view=='graphic':
                        for cx,name in [(159,x),(609,y)]:
                            g.rounded_rectangle((cx-94,h+144,cx+94,h+236),14,fill='#dfefef',outline='#157474',width=2)
                            label(cx,h+190,name,a='mm')
                        k=h+190;tip=499 if signs[j]>0 else 269
                        g.line((269,k,499,k),width=7,fill='#1a4959')
                        g.polygon([(tip,k),(tip-signs[j]*43,k-24),(tip-signs[j]*43,k+24)],fill='#1a4959')
                    else:
                        for cx,name,t in [(170,a,'From'),(580,b,'To')]:
                            label(cx,h+145,t,22,a='mm');label(cx,h+217,name,34,a='mm')
                path=dest/f'{task}_{seed}_{view}_{len(docs)}.png'
                im.save(path)
                images.append(np.asarray(im))
                docs.append(dict(file=path.name,sha=hashlib.sha256(path.read_bytes()).hexdigest(),signs=list(signs)))
            qs=[]
            for j,title in enumerate(areas):
                for s in [1,-1]:
                    a,b=(x,y) if s==1 else (y,x)
                    claim=(f'{a} had higher sales than {b}' if task=='bars' else f'The direct route went from {a} to {b}')
                    alt=f'{b} sold less than {a}' if task=='bars' else f'{b} was the destination of the direct route from {a}'
                    qs.append(dict(text=claim+' in the '+title+' district',alt='In the '+title+' district, '+alt,panel=j,sign=s))
                for off in [0,1 << j]:
                    diff=np.any(images[off]!=images[off+(2>>j)],axis=-1)
                    yy,xx=np.where(diff)
                    assert len(xx) and min(yy)>92+332*j and max(yy)<400+332*j
                    if view=='graphic':assert min(xx)>=216 and max(xx)<=616
            cases.append(dict(task=task,seed=seed,view=view,docs=docs,queries=qs,low=low,high=high))
    (dest/'manifest.json').write_text(json.dumps(cases,indent=1))
if __name__=='__main__':build()
