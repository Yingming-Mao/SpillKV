import numpy as np,cv2,json,math,sys,subprocess,os
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
import wave
def write(path,rate,a):
 with wave.open(path,"wb") as f:f.setparams((2,2,rate,0,"NONE","NONE"));f.writeframes(a.tobytes())
def gaussian_filter1d(a,s):return cv2.GaussianBlur(a.reshape(-1,1),(1,6*s+1),s).ravel()
cv2.setNumThreads(1)
D=json.load(open('results/h200_mega_9b.json'))
V=D['videomme_32f_budget']['summary']
F,S=[D['wall_720p'][k] for k in ('full_kv','mm_spillkv')]
W=(246,250,255);M=(166,184,210);B=(95,183,255);G=(66,245,187);R=(255,92,117);K=(7,11,21)
def mix(a,b,p):return a+(b-a)*p
def col(a,b,p):return tuple(round(mix(i,j,p)) for i,j in zip(a,b))
@lru_cache(400)
def font(n,i):return ImageFont.truetype('/System/Library/Fonts/HelveticaNeue.ttc',n,index=i)
Y,X=np.mgrid[:135,:240]
rng=np.random.default_rng(17)
stars=rng.random((175,3))
def render(t):
 def e(a,b):
  q=min(1,max(0,(t-a)/(b-a)));return q*q*(3-2*q)
 h=e(2.65,4.35);p=e(11.67,13.32);q=e(20.76,22.28);u=e(24.98,26.47)
 glow=np.exp(-((X-120-67*math.sin(t*.48))**2/8500+(Y-73)**2/4100))
 sky=np.array([3,5,10])+glow[:,:,None]*np.array([6,23,53])+np.exp(-((X-155)**2/4900+(Y-140)**2/1600))[:,:,None]*[4,30,36]
 im=Image.fromarray(cv2.resize(sky.astype('uint8'),(1920,1080),interpolation=cv2.INTER_LINEAR));d=ImageDraw.Draw(im,'RGBA')
 z=1;dx=dy=0;alpha=1
 def xy(x,y):return (round(960+(x-960)*z+dx),round(540+(y-540)*z+dy))
 def c(a,o=1):return (*a,round(255*alpha*max(0,min(1,o))))
 def txt(x,y,s,n,a=W,i=1,anchor='lm',o=1):
  if o*alpha<=0:return
  fnt=font(round(n*z),i)
  if o*alpha>=1:d.text(xy(x,y),s,a,fnt,anchor=anchor)
  else:
   l,b,r,v=d.textbbox(xy(x,y),s,fnt,anchor=anchor)
   mask=Image.new('L',(r-l,v-b))
   ImageDraw.Draw(mask).text((xy(x,y)[0]-l,xy(x,y)[1]-b),s,round(255*alpha*o),fnt,anchor=anchor)
   im.paste(a,(l,b,r,v),mask)
 def box(x,y,w,b,r,a,o=1,edge=None):
  d.rounded_rectangle((*xy(x,y),*xy(x+w,y+b)),round(r*z),c(a,o),outline=c(edge,.55) if edge else None,width=2)
 def line(points,a,w=2,o=1):d.line([xy(*pt) for pt in points],c(a,o),max(1,round(w*z)),joint='curve')
 def dot(x,y,r,a,o=1):
  d.ellipse((*xy(x-r,y-r),*xy(x+r,y+r)),c(a,o))
 def ray(x,y,x2,y2,a,w):
  for i in [36,20,10,5]:line([(x,y),(x2,y2)],a,w+i,.045)
  line([(x,y),(x2,y2)],a,w)
 def glass(x,y,w,b):
  box(x,y,w,b,34,(16,25,42),.91,(79,106,142))
  line([(x+36,y+1),(x+w*.6,y+1)],W,1,.25)
 for x,y,r in stars:dot((x*1920-t*5-r*180*p)%1920,y*1080,r*1.35,B,.09+.25*r)
 fl=1-h+u
 if fl:
  for j in range(34):
   pts=[]
   for x in range(-10,1940,10):
    a=(x-960)/960
    pts.append((x,735+140*math.sin(a*3.4+t*.68+j*.032)+j*4+84*a*math.cos(j*.09+t)))
   line(pts,col(B,G,j/45),1,fl*(.05+.28*(j/34)**4))
 if p<1:
  z=.95+.05*e(0,3)+.025*e(4,12)+.13*math.sin(math.pi*p);dx=-2160*p
  a=e(3.88,4.52)
  if a:
   alpha=a;dy=120*(1-a)
   f=round(800*e(4.42,10.05))
   txt(112,211,'H200   /   720p     +     PHYSICAL WALL',25,B)
   txt(1800,211,'Frame  '+str(f)+('     /     494,704 tokens' if f==800 else '     /     800'),32,W,10,'rm')
   for j,(key,title,lo,hi,unit) in enumerate([('peak_hbm_gib','Peak GPU memory',16,40,'GiB'),('recent_ms_per_frame','Per-frame latency',0,600,'ms/f')]):
    x=100+j*875;glass(x,270,820,655)
    txt(x+42,338,title,39)
    def gx(v):return x+92+v*.833
    def gy(v):return 825-(v-lo)*336/(hi-lo)
    for v in ([16,24,32,40] if not j else [0,200,400,600]):
     yy=gy(v);txt(x+74,yy,str(v),21,M,10,'rm')
     line([(gx(0),yy),(gx(800),yy)],M,1,.24)
    for v in (0,250,500,800):txt(gx(v),867,str(v),22,M,10,'mm')
    if not j:
     yy=gy(24);ray(gx(0),yy,gx(800),yy,R,2)
     txt(x+362,yy+27,'24 GB consumer GPU  /  OOM wall',23,(255,164,174))
    else:
     txt(x+775,337,'4.81x faster',31,G,1,'rm',e(9.95,10.38))
    for k,(series,color,name) in enumerate([(F,R,'Full KV'),(S,G,'SpillKV')]):
     xx=x+43+k*362
     dot(xx+7,416,7,color);txt(xx+27,416,name,24,M)
     valid=[r for r in series if r['frames']<=f]
     if not valid:continue
     val=valid[-1][key]
     txt(xx+133,415,(f'{val:.1f}' if j else f'{val:.2f}')+' '+unit,29,color)
     pts=[(gx(r['frames']),gy(r[key])) for r in valid]
     if len(valid)<4:
      b=series[len(valid)];l=valid[-1];pts.append((gx(f),gy(mix(val,b[key],(f-l['frames'])/(b['frames']-l['frames'])))))
     for w,o in [(24,.04),(14,.11),(6,1)]:line(pts,color,w,o)
     for point in pts:dot(*point,6,color)
     dot(*pts[-1],17,color,.21);dot(*pts[-1],9,color);dot(*pts[-1],4,W)
   txt(960,981,'Qwen3.5-9B     /     Measured checkpoints from frame 100     /     Frame index',23,M,10,'mm')
   dy=0;alpha=1
  # Two independently tracked lines settle on a shared baseline
  txt(mix(960,426,e(2.65,3.85)),mix(423,110,h),'Always-on agents',mix(119,72,e(2.65,3.85)),W,1,'mm')
  txt(mix(960,1174,e(2.65,3.85)),mix(558+55*(1-e(0,.84)),110,h)+85*math.sin(math.pi*h),'have a memory problem.',mix(119,72,e(2.65,3.85)),col(B,W,h),1,'mm',.12+.88*e(0,.84))
  a=e(3.88,4.52)
  ray(mix(960-260*e(0,1.8),192,h),mix(683,825,h)+120*(1-a)*h,mix(960+260*e(0,1.8),858.4,h),mix(683,825,h)+120*(1-a)*h,B,4)
 if p>0 and q<1:
  z=.9+.1*p+.03*e(13.32,20.76);dx=2050*(1-p)-2040*e(20.76,21.78);dy=-250*q
  txt(108,105,'The screen changes.',64);txt(760,105,'The task stays.',64,G)
  txt(1800,108,'M4 PRO    /    Qwen3.5-4B-4bit',24,M,1,'rm')
  box(97,204,1045,789,45,(5,7,11),1,(187,200,214))
  box(103,210,1033,777,40,(1,3,6),1,(61,70,82))
  index=round(np.interp(t,[11.67,13.6,15.35,16.5,18.5,19.45,20.7,22.28],[1450,1480,1550,1627,1920,2017,2040,2070]))
  frame=Image.open('/tmp/sky%d.jpg'%index)
  im.paste(frame.resize((round(1001*z),round(737*z)),Image.Resampling.BICUBIC),xy(119,231))
  box(44,976,1152,18,9,(149,162,179));line([(56,995),(1184,995)],M,3,.5)
  box(521,976,198,10,5,(88,99,116))
  glass(1202,209,608,264)
  txt(1246,265,'L2-Task lock',37,B)
  txt(1246,346,'ERR-7492   /   Port 8841',38)
  txt(1246,414,'3.48 GiB Metal    /    93% probe skip',27,M,10)
  glass(1202,500,608,180)
  txt(1246,551,'SLIDING WINDOW',23,R);txt(1246,617,'Instant amnesia',41)
  
  pulse=e(19.45,20.14)
  if 0<pulse<1:
   for r in [68,98]:
    v=10+pulse*r;d.ellipse((*xy(437-v,617-v),*xy(437+v,617+v)),outline=c(G,1-pulse),width=5)
  if not q:
   cardpos=xy(1202,707);cw=608*z;ch=264*z
  else:cardpos=(1209,712);cw=626;ch=272
  if q<.52:
   z=1;dx=dy=0
   x,y=cardpos
   g=e(19.42,19.82)
   box(x-754*q,y-743*q,cw+360*q,ch-230*q,33,col((14,47,79),(7,85,72),g),1,col(B,G,g))
   alpha=1-e(20.76,21.23)
   txt(x+44-754*q,y+59-743*q,'SPILLKV   /   928 ms recall',28,col(B,G,g))
   txt(x+44-754*q,y+143-743*q,'Approve Staging',44,W,1,'lm',1-e(19.36,19.49))
   txt(x+44-754*q,y+143-743*q,'Staging approved',43,W,1,'lm',e(19.49,19.72))
   txt(x+44-754*q,y+213-743*q,'Real Safari session',26,M,10,'lm',1-e(19.36,19.49))
   txt(x+44-754*q,y+213-743*q,'LIVE CLICK',25,G,1,'lm',e(19.49,19.72))
   line([(x+484-754*q,y+207-743*q),(x+499-754*q,y+222-743*q),(x+535-754*q,y+183-743*q)],G,7,g)
 if q>0:
  z=1;dx=dy=0;alpha=1
  w=e(21.51,22.22)
  alpha=w*(1-e(24.98,25.56));dy=125*(1-w)-130*u
  txt(130,125,'Real Video-MME',78)
  txt(1783,124,'n = 60    /    20 medium & long videos    /    96 frames per video',27,M,10,'rm')
  txt(135,255,'METHOD',22,M);txt(455,255,'ACCURACY',22,M);txt(1773,255,'MEAN KV',22,M,1,'rm')
  for j,(name,key) in enumerate(zip(['SpillKV','InfiniPot-V*','Full KV','DeltaS*','Sliding Window'],['mm_spillkv','infinipot_v','full_kv','deltas','sliding_window'])):
   v=V[key];y=355+126*j;b=v['acc_pct'];l=e(21.17+j*.132,22.53+j*.132)
   txt(135,y,name,36,B if not j else W)
   if j:
    box(455,y-25,980,50,25,(28,39,57),.86)
    if l:box(455,y-25,max(2,14*b*l),50,25,(117,141,177))
   txt(1570,y,f'{b:.1f}%',37,W,1,'rm',l)
   txt(1773,y,"%.1fK"%(v['mean_kv_tokens']/1000),33,M,10,'rm',l)
  alpha=w;dy=0
  txt(960,1004,'Zero weight edits on stock Qwen3.5-9B/4B. DeltaS* & InfiniPot-V* are simplified same-weight re-implementations.',24,M,10,'mm')
  alpha=1
  if q>=.52:
   r=(q-.52)/.48
   x=mix(817,455,r);y=mix(326,330,r);width=mix(813,980,r);height=mix(152,50,r)
   x=mix(x,226,u);y=mix(y,349,u);width=mix(width,1468,u);height=mix(height,341,u)
   for pad in (55,30,14,6):box(x-pad,y-pad,width+2*pad,height+2*pad,30+pad,B,.043*r)
   box(x,y,width,height,25+40*u,col((7,85,72),(32,132,251),r),1-.85*u,col(G,B,r))
   a=e(25.68,26.43)
   txt(960,479+35*(1-a),'Open-Skydive',124+20*a,W,1,'mm',a)
   txt(960,611,'Multimodal SpillKV',45,B,10,'mm',e(25.77,26.6))
 return im
if __name__=='__main__':
 if not os.path.exists('/tmp/sky1450.jpg'):
  c=cv2.VideoCapture('results/demo_real_splitscreen_clean/recording.mp4')
  for i in range(2071):
   c.grab()
   if i>=1450:cv2.imwrite('/tmp/sky%d.jpg'%i,c.retrieve()[1][36:735,:949],[1,96])
 if len(sys.argv)>1:
  for i in sys.argv[1:]:render(float(i)).resize((600,338)).save('/tmp/preview'+i+'.jpg')
  quit()
 rate=48000
 a=np.zeros((rate*28,2))
 for channel in a.T:
  noise=rng.normal(size=len(channel))
  channel+=gaussian_filter1d(noise,33)*.029*np.sin(np.linspace(0,np.pi,len(channel)))**.4
  for t in [3.57,12.5,21.5,25.78]:
   x=np.arange(rate)/rate-.5
   channel[round((t-.5)*rate):round((t-.5)*rate)+rate]+=gaussian_filter1d(rng.normal(size=rate),7)*.16*np.exp(-32*x*x)
  for t in [1,4.5,10,16.5,19.45,22.3,26.35]:
   x=np.arange(4800)/rate
   channel[round(t*rate):round(t*rate)+4800]+=gaussian_filter1d(rng.normal(size=len(x)),3)*np.exp(-165*x)*(.61 if t==19.45 else .27)
 write('/tmp/sky.wav',rate,(a*32767).clip(-32767,32767).astype('int16'))
 proc=subprocess.Popen('/opt/homebrew/bin/ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s 1920x1080 -r 60 -i - -i /tmp/sky.wav -c:v libx264 -preset veryfast -crf 16 -pix_fmt yuv420p -c:a aac -b:a 256k -movflags +faststart results/open_skydive_codex_onetake.mp4'.split(),stdin=subprocess.PIPE)
 for i in range(1680):
  if i%180==0:print(i,flush=True)
  proc.stdin.write(render(i/60).tobytes())
 proc.stdin.close();assert proc.wait()==0
