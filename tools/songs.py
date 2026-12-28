# Original tunes. python3 tools/songs.py fish out.wav   /   python3 tools/songs.py gulp out.wav
# ports: python3 tools/songs.py bayou|florida|pacific|bering|scotland|atlantic|maine|superior|home out.wav  (one tune, played the way each port would play it)
# fish: a brisk 1930s travelling swing: walking bass, brushes, chugging guitar, clarinet and muted brass. gulp: the shore at first light, water lapping and a breeze, with slow glassy chords a long way behind it.
import sys, numpy as np
from scipy.signal import butter, sosfilt, fftconvolve, lfilter
from scipy.io import wavfile
SR=44100; WHO=sys.argv[1]; rng=np.random.default_rng(4); FISH=WHO=='fish'
PORTS={'bayou':(208,32),'florida':(146,32),'pacific':(100,16),'bering':(72,16),'scotland':(112,16),'atlantic':(176,32),'maine':(116,16),'superior':(236,32),'home':(224,32)} # beats a minute, bars
BPM,BARS=PORTS.get(WHO,(176,48) if FISH else (60,24)); B=60/BPM; N=int((BARS*4*B+(12 if WHO=='gulp' else 3))*SR); L=np.zeros(N); R=np.zeros(N); W=np.zeros(N); f=lambda m:440*2**((m-69)/12)
def bp(x,c,k='low',o=2): return sosfilt(butter(o,c,k,fs=SR,output='sos'),x)
def put(x,t,v,pan=0,wet=.15):
    i=int(max(0,t)*SR); x=x[:max(0,N-i)]*v; L[i:i+len(x)]+=x*np.cos((pan+1)*np.pi/4); R[i:i+len(x)]+=x*np.sin((pan+1)*np.pi/4); W[i:i+len(x)]+=x*wet
def tm(n): return np.arange(int(n*SR))/SR
def pluck(m,d,br=.5,dec=.995):
    p=SR/f(m); D=int(p-.5); fr=p-.5-D; n=int(d*SR); e=np.zeros(n); b=rng.uniform(-1,1,D); b=lfilter([1-(1-br)*.8],[1,-(1-br)*.8],b); e[:min(D,n)]=b[:n]; a=np.zeros(D+3); a[0]=1; a[D]-=dec*.5*(1-fr); a[D+1]-=dec*.5; a[D+2]-=dec*.5*fr; y=lfilter([1],a,e); k=min(n,400); y[-k:]*=np.linspace(1,0,k); return y/(np.max(np.abs(y))+1e-9)
def reed(m,d,bright=6,vib=5.5):  # clarinet: odd harmonics
    q=tm(d+.05); v=np.minimum(1,np.maximum(0,q-.18)*5)*.006; ph=2*np.pi*np.cumsum(f(m)*(1+v*np.sin(2*np.pi*vib*q)))/SR; x=sum(np.sin(h*ph)/h**1.15 for h in range(1,bright*2,2)); e=np.minimum(1,q*45)*np.minimum(1,np.maximum(0,(d+.05-q)*22)); return x*e*.5
def brass(m,d):  # muted trumpet: nasal and short
    q=tm(d+.04); ph=2*np.pi*np.cumsum(f(m)*(1-.02*np.exp(-q*40)))/SR; x=sum(np.sin(h*ph)/h**.7 for h in range(1,12)); return bp(x,[700,3200],'band')*np.minimum(1,q*70)*np.minimum(1,np.maximum(0,(d+.04-q)*25))*.5
def pan_(m,d):  # steel pan
    q=tm(d); F=f(m); return (np.sin(2*np.pi*F*q+.9*np.exp(-q*9)*np.sin(4*np.pi*F*q))*np.exp(-q*4.6)+.55*np.sin(2*np.pi*2.003*F*q)*np.exp(-q*7)+.22*np.sin(2*np.pi*3.01*F*q)*np.exp(-q*12))*np.minimum(1,q*300)
def noise(d,c,k='high',dec=40): q=tm(d); return bp(rng.normal(0,1,len(q)),c,k)*np.exp(-q*dec)
def kick(t,v): q=tm(.25); put(np.sin(2*np.pi*(52*q+1.6*(1-np.exp(-q*32))))*np.exp(-q*14),t,v,0,.02)
def box_(m,d,trem=6,br=.9,at=30):  # accordion or concertina: reeds a hair out of tune
    q=tm(d+.05); x=sum(np.sin(2*np.pi*f(m)*det*h*q+h)/h**br for h in range(1,10) for det in(.9965,1,1.0042)); return bp(x,3800)*(1+.12*np.sin(2*np.pi*trem*q))*np.minimum(1,q*at)*np.minimum(1,np.maximum(0,(d+.05-q)*24))*.14
def fiddle(m,d,frm=None):
    q=tm(d+.05); v=np.minimum(1,np.maximum(0,q-.12)*6)*.007; g=2**(((frm or m)-m)/12*np.exp(-q*38)); ph=2*np.pi*np.cumsum(f(m)*g*(1+v*np.sin(2*np.pi*5.8*q)))/SR; x=sum(np.sin(h*ph)/h for h in range(1,16)); x=bp(x,[320,5200],'band')+.35*bp(x,[900,1500],'band'); return (x+noise(d+.05,2500,dec=1)[:len(x)]*.03)*np.minimum(1,q*40)*np.minimum(1,np.maximum(0,(d+.05-q)*22))*.32
def steel(m,d,frm):  # Hawaiian steel guitar: slides into the note, then sings
    q=tm(d+.4); sl=(frm-m)*np.exp(-np.maximum(0,q)*11); v=np.minimum(1,np.maximum(0,q-.25)*3)*.28*np.sin(2*np.pi*5.6*q); ph=2*np.pi*np.cumsum(f(m)*2**((sl+v)/12))/SR; return sum(np.sin(h*ph)/h**1.7*np.exp(-q*(.5+h*.35)) for h in range(1,8))*np.minimum(1,q*60)*np.minimum(1,np.maximum(0,(d+.4-q)*5))*.6
def pipes(m,d):  # chanter
    q=tm(d+.012); x=sum(np.sin(2*np.pi*f(m)*h*q)/h**.45 for h in range(1,13)); return bp(x,[500,5200],'band')*np.minimum(1,q*260)*np.minimum(1,np.maximum(0,(d+.012-q)*160))*.18
def organ(m,d): q=tm(d); return sum(a*np.sin(2*np.pi*f(m)*h*q) for h,a in((1,1),(2,.6),(3,.4),(4,.15)))*np.minimum(1,q*140)*np.minimum(1,np.maximum(0,(d-q)*70))*.4
def tuba(m,d): q=tm(d+.05); x=sum(np.sin(2*np.pi*f(m)*h*q)/h**1.35 for h in range(1,9)); return bp(x,700)*np.minimum(1,q*50)*np.minimum(1,np.maximum(0,(d+.05-q)*20))*.6
CH={'C':(36,[60,64,67,69]),'A7':(33,[61,64,67,69]),'D7':(38,[60,62,66,69]),'G7':(31,[59,62,65,67]),'F':(41,[60,65,69,74]),'Fm':(41,[60,65,68,74]),'E7':(40,[59,62,64,68]),'Am':(33,[60,64,69,72]),'G':(31,[59,62,67,71]),'Dm':(38,[62,65,69,72]),'Bb':(34,[58,62,65,70])}
if FISH:
    sw=lambda b:(int(b)+(.64 if b%1>.4 else 0))*B
    A=['C','A7','D7','G7','C','A7','D7','G7']; A2=['C','C','F','Fm','C','G7','C','G7']; BR=['E7','E7','A7','A7','D7','D7','G7','G7']; form=A+A2+A+A2+BR+A2
    S1=[(0,[(0,67,1),(1,72,.5),(1.5,76,.9),(3,74,.5),(3.5,73,.5)]),(1,[(0,76,1.4),(2,73,.5),(2.5,76,.5),(3,79,.9)]),(2,[(0,78,.5),(.5,74,.9),(2,69,.5),(2.5,72,.5),(3,74,.9)]),(3,[(0,71,1.5),(2,74,.5),(2.5,77,1.2)]),(4,[(0,76,.5),(.5,72,.9),(2,67,.5),(2.5,72,.5),(3,76,.5),(3.5,79,.5)]),(5,[(0,81,1.6),(2,79,.5),(2.5,76,.5),(3,73,.9)]),(6,[(0,74,.5),(.5,78,.5),(1,81,.9),(2.5,78,.5),(3,74,.9)]),(7,[(0,79,2.4),(3,77,.5),(3.5,74,.5)])]
    S2=[(0,[(0,76,.9),(1,76,.5),(1.5,79,.9),(3,84,.9)]),(1,[(0,82,1.4),(2,79,.5),(2.5,76,1.2)]),(2,[(0,77,.9),(1,81,.5),(1.5,84,1.4),(3.5,81,.5)]),(3,[(0,80,1.4),(2,77,.5),(2.5,74,1.2)]),(4,[(0,76,.5),(.5,79,.5),(1,84,.9),(2.5,79,.5),(3,76,.9)]),(5,[(0,74,.5),(.5,77,.5),(1,79,.9),(2.5,74,.5),(3,71,.9)]),(6,[(0,72,1.8),(2.5,67,.5),(3,69,.5),(3.5,71,.5)]),(7,[(0,72,2.2)])]
    S3=[(0,[(0,80,2.6),(3,76,.9)]),(1,[(0,74,1.4),(2,71,.5),(2.5,74,1.2)]),(2,[(0,79,2.6),(3,76,.9)]),(3,[(0,73,1.4),(2,69,.5),(2.5,73,1.2)]),(4,[(0,78,2.6),(3,74,.9)]),(5,[(0,72,1.4),(2,69,.5),(2.5,72,1.2)]),(6,[(0,71,.5),(.5,74,.5),(1,77,.5),(1.5,79,1.8)]),(7,[(0,83,2.2),(3,79,.9)])]
    tune=[(0,S1,'r'),(8,S2,'r'),(16,S1,'b'),(24,S2,'r2'),(32,S3,'b'),(40,S2,'r2')]
    for b,c in enumerate(form):
        t=b*4*B; r,ns=CH[c]; nr=CH[form[(b+1)%len(form)]][0]; third=4 if c not in('Am','Dm','Fm') else 3
        for k,m in enumerate([r,r+third,r+7,nr+(1 if nr<=r else -1)]): m=m+12 if m<33 else m; x=bp(pluck(m,B*1.15,.35,.9955),900); put(x/np.max(np.abs(x)),t+k*B,.40,0,.05)
        for k in range(4):
            for i,m in enumerate(ns): put(bp(pluck(m,.17 if k%2 else .11,.6,.985),160,'high'),t+k*B+i*.004,.10*(1.25 if k%2 else .8),-.45,.1)
            put(noise(.16,3500,dec=16),t+k*B,.045 if k%2==0 else .085,.35,.1)
            if k%2: put(noise(.1,5000,dec=30),t+sw(k+.5),.05,.35,.1)
        kick(t,.26); kick(t+2*B,.18)
        if b%8==7:
            for k in (2.5,3,3.5): put(noise(.13,[900,5000],'band',28),t+sw(k),.16,.1,.3)
        if b%4 in(1,3) and not 16<=b<24 and not 32<=b<40:
            for k in (2.5,3.5) if b%4==1 else (3,): 
                for m in ns[1:4]: put(brass(m+12,.13),t+sw(k),.045,.5,.3)
    for b0,S,who in tune:
        for bar,notes in S:
            for k,m,d in notes:
                t=(b0+bar)*4*B+sw(k); d=d*B
                if who[0]=='r': put(reed(m,d),t,.115,.12,.35)
                else: put(brass(m,d*.9),t,.17,-.1,.35)
                if who=='r2': put(brass(m-(3 if m%12 in(7,0,4) else 4),d*.8),t,.06,-.35,.35)
elif WHO in PORTS:
    # the tune, eight bars of four, as [beat, note, beats]
    T=[[(0,67,1),(1,72,1),(2,76,1),(3,74,1)],[(0,77,1.5),(1.5,76,.5),(2,72,1),(3,69,1)],[(0,74,1),(1,71,1),(2,67,1),(3,74,1)],[(0,76,2),(2,72,2)],[(0,67,1),(1,72,1),(2,76,1),(3,79,1)],[(0,81,1.5),(1.5,79,.5),(2,77,1),(3,72,1)],[(0,74,1),(1,79,1),(2,77,1),(3,74,1)],[(0,72,3)]]
    # and an answer to it
    U=[[(0,79,1.5),(1.5,76,.5),(2,79,2)],[(0,81,1),(1,77,1),(2,81,2)],[(0,79,1),(1,74,1),(2,71,1),(3,74,1)],[(0,76,1.5),(1.5,74,.5),(2,72,2)],[(0,79,1.5),(1.5,76,.5),(2,84,2)],[(0,81,1),(1,77,1),(2,72,1),(3,77,1)],[(0,76,1),(1,74,1),(2,71,1),(3,67,1)],[(0,72,3)]]
    KT=['C','F','G','C','C','F','G','C']; TRI={'C':(48,[60,64,67]),'F':(41,[60,65,69]),'G':(43,[59,62,67]),'Am':(45,[60,64,69]),'Em':(40,[59,64,67])}; bars=[(T,U)[(b//8)%2][b%8] for b in range(BARS)]; ks=[KT[b%8] for b in range(BARS)]; nxt=lambda b:TRI[ks[(b+1)%BARS]][0]
    bass=lambda m,t,d=.5,v=.4,cut=800:put(bp(pluck(m,d,.3,.995),cut)*1.6,t,v,0,.04)
    prev=67
    for b in range(BARS):
        t=b*4*B; r,tri=TRI[ks[b]]; full=b>=BARS//2
        if WHO=='bayou': # zydeco: squeezebox, rubboard, triangle
            for k in range(4): bass(r-12 if k==0 else [r-12,r-5,r,r-5][k],t+k*B,.3,.55); kick(t+k*B,.30 if k%2==0 else .12)
            for k in range(8): e=k/2+(.12 if k%2 else 0); put(noise(.07,[1800,7000],'band',34),t+e*B,.20 if k%4==2 else .10 if k%2==0 else .15,.45,.05)
            for k in(1,3): put(noise(.12,[900,5000],'band',26),t+k*B,.16,-.1,.15); put(np.sin(2*np.pi*4100*tm(.12))*np.exp(-tm(.12)*24),t+k*B,.03,-.6,.2)
            for k in(.5,1.5,2.5,3.5):
                for m in tri: put(box_(m,.12),t+(k+.1)*B,.10,-.3,.1)
            for k,m,d in bars[b]:
                n=max(1,int(d)); 
                for j in range(n): put(box_(m,.36*B*1.4),t+(k+j)*B,.30,.15,.2); put(box_(m+(3 if m%12 in(4,9,11,2) else 4),.3*B),t+(k+j+.6)*B,.18,.15,.2)
                if full: put(fiddle(m-12,d*B*.9,m-14),t+k*B,.16,-.45,.25)
        elif WHO=='florida': # reggae: skank, bubble, one drop
            for k,m,d in [(0,r,1.4),(1.5,r+7,.4),(2,r+12,.9),(3,r+7,.4),(3.5,nxt(b)+(-1 if b%2 else 2),.4)] if b%2==0 else [(.5,r,.8),(1.5,r+4,.4),(2,r+7,1.2),(3.5,r+4,.4)]: q=tm(d*B+.1); put((np.sin(2*np.pi*f(m-12)*q)+.35*np.sin(4*np.pi*f(m-12)*q))*np.minimum(1,q*90)*np.minimum(1,np.maximum(0,(d*B+.1-q)*18)),t+k*B,.42,0,.02)
            for k in(1,3):
                for i,m in enumerate(tri): put(bp(pluck(m+12,.11,.75,.985),350,'high'),t+k*B+i*.004,.22,-.4,.25)
            for k in(.5,1,1.5,2.5,3,3.5): 
                for m in tri: put(organ(m,.09),t+k*B,.055 if k%1 else .03,.45,.15)
            kick(t+2*B,.62); put(noise(.05,[1400,5200],'band',50),t+2*B,.26,.1,.35)
            for k in range(8): put(noise(.05,7000,dec=70),t+(k/2+(.08 if k%2 else 0))*B,.07 if k%2 else .035,.5,.05)
            for k,m,d in bars[b]:
                put(pan_(m,.9),t+k*B,.24,.1,.45)
                if full: put(pan_(m-(4 if m%12 in(4,11,9) else 5 if m%12==0 else 3),.7),t+k*B,.12,-.3,.45)
        elif WHO=='pacific': # steel guitar and ukulele
            bass(r-12,t,1.1,.5,600); bass(r-5,t+2*B,1.1,.42,600)
            for k in(0,1,1.62,2,3,3.62):
                for i,m in enumerate(tri+[tri[0]+12]): put(bp(pluck(m+12,.42,.45,.99),300,'high'),t+k*B+i*.011,.10 if k%1 else .14 if k%2 else .08,-.4,.2)
            for k,m,d in bars[b]:
                put(steel(m,d*B,prev if abs(prev-m)<6 else m-2),t+k*B,.30,.2,.55); prev=m
                if d>=2 or full and k%2==0: put(steel(m-(4 if m%12 in(4,11,9) else 5 if m%12==0 else 3),d*B,m-6),t+k*B,.15,.35,.55)
            if b%4==3:
                for i,m in enumerate([72,76,79,84,88]): put(pluck(m,1.4,.3,.997),t+(3+i*.18)*B,.07,-.1,.7)
        elif WHO=='bering': # a long way north: slow concertina over a low held note
            kk=['Am','F','C','Em','Am','F','Em','Am'][b%8]; r2,tr2=TRI[kk]
            put(box_(r2-0,4*B,3,1.3,3),t,.13,-.2,.4); put(box_(tr2[2]-12,4*B,2.6,1.3,3),t,.09,.3,.4)
            if b%2==0: bass(r2-12,t,2,.35,400)
            for k,m,d in bars[b]:
                mm={77:76,79:76,72:69,67:64,76:72,74:71,71:67,81:79,69:67}.get(m,m)
                if k in(0,2): put(box_(mm,2*B*.92,4.5,1.1,9),t+k*B,.20,.05,.6)
                if full and k==1: put(np.sin(2*np.pi*f(mm+12)*tm(2.2))*np.exp(-tm(2.2)*2),t+k*B,.06,.5,.8)
        elif WHO=='scotland': # pipes and a side drum
            for m in(36,48,55): q=tm(4*B+.002); x=sum(np.sin(2*np.pi*(round(f(m)*4*B*BARS)/(4*B*BARS))*h*(q+t))/h**.8 for h in range(1,11)); put(bp(x,2200),t,.045,-.2,.2)
            for k,m,d in bars[b]:
                mm=70 if m==71 else m; e=[(k,d)] if d<1 or k%2==0 else [(k,.75),(k+.75,.25)]
                for kk,dd in e:
                    put(pipes(79 if mm<79 else 81,.028),t+kk*B-.028,.5,.1,.25); put(pipes(mm,dd*B-.028),t+kk*B,.55,.1,.3)
            for k,v in[(0,.3),(.75,.12),(1,.22),(1.5,.1),(1.75,.12),(2,.26),(2.75,.12),(3,.22),(3.25,.1),(3.5,.14),(3.75,.12)]: put(noise(.1,[900,6000],'band',30),t+k*B,v*.8,.35,.2)
            kick(t,.5); kick(t+2*B,.36)
        elif WHO=='atlantic': # Cape Breton: a jig for fiddle and piano. Each beat goes in three
            J=B*4/6
            for k in range(6):
                if k%3==0: bass(r-12 if k==0 else r-5,t+k*J,.5,.5,1200)
                if k%3==2: 
                    for m in tri: put(pluck(m,.2,.35,.99),t+k*J,.10,-.4,.15)
            put(noise(.08,[150,900],'band',40),t,.5,.3,.1); put(noise(.08,[150,900],'band',40),t+3*J,.35,.3,.1)
            line=[bars[b][min(len(bars[b])-1,i)][1] for i in(0,0,1,2,2,3)]; line=[line[0],line[0]+(2 if line[0]%12 in(0,2,5,7,9) else 1),line[2],line[3],line[3]-(2 if line[3]%12 in(2,4,7,9,11) else 1),line[5]]
            if b%8==7: line=[72,76,72,72]
            for k,m in enumerate(line): put(fiddle(m,(J if len(line)==6 or k<3 else 3*J)*.93,m-1.2 if k%3==0 else None),t+k*J,.42 if k%3==0 else .30,.1,.3)
            if full:
                for k,m in enumerate(line): put(fiddle(m-12,J*.9),t+k*J,.14,-.4,.3)
        elif WHO=='maine': # a shanty: squeezebox, boots on a deck
            for k in range(4): put(noise(.13,[70,500],'band',24),t+k*B,.9 if k%2==0 else .3,0,.15)
            for k in(1,3): put(noise(.05,[1200,4000],'band',60),t+k*B,.30,.25,.35)
            bass(r-12,t,.5,.5); bass(r-5,t+2*B,.5,.45)
            for k in(.66,1.66,2.66,3.66):
                for m in tri: put(box_(m,.14),t+k*B,.07,-.35,.15)
            for k,m,d in bars[b]:
                put(box_(m,d*B*.9,5),t+k*B,.36,.15,.3)
                if full or k==0:
                    for x in(-12,-5): q=tm(d*B); v=sum(np.sin(2*np.pi*f(m+x)*h*q+.3*np.sin(2*np.pi*5*q))*a for h,a in((1,1),(2,.55),(3,.5),(4,.2),(5,.12))); put(bp(v,1500)*np.minimum(1,q*14)*np.minimum(1,np.maximum(0,(d*B-q)*14)),t+k*B,.07,-.1,.5)
        elif WHO=='superior': # northwoods bluegrass: banjo rolls, boom-chuck
            for k,m in((0,r-12),(2,r-5)): bass(m,t+k*B,.4,.6,900); 
            for k in(1,3):
                for i,m in enumerate(tri): put(bp(pluck(m,.16,.6,.988),200,'high'),t+k*B+i*.003,.16,-.45,.12); put(bp(pluck(m+12,.05,.8,.97),500,'high'),t+k*B,.14,.5,.12)
            roll=[None,79,tri[1]+12,79,None,tri[2],79,tri[1]+12]
            for k in range(8):
                m=roll[k]
                for kk,mm,d in bars[b]:
                    if abs(kk-k/2)<.26: m=mm
                if m: put(bp(pluck(m,.5,.95,.990),420,'high'),t+(k/2+(.04 if k%2 else 0))*B,.34 if any(abs(kk-k/2)<.26 for kk,_,_ in bars[b]) else .17,.12,.12)
            if full:
                for k,m,d in bars[b]: put(fiddle(m,d*B*.95,m-2),t+k*B,.20,-.3,.35)
        else: # home: a Wisconsin polka
            for k,m in((0,r-12),(2,r-5)): put(tuba(m if m>=30 else m+12,.55*B),t+k*B,.55,-.05,.1); kick(t+k*B,.34)
            for k in(1,3):
                for m in tri: put(box_(m,.10),t+k*B,.17,-.4,.1)
                put(noise(.08,[1500,7000],'band',36),t+k*B,.20,.2,.15)
            if b%8==7: put(noise(.7,5000,dec=5),t+2*B,.10,.4,.3)
            for k,m,d in bars[b]:
                put(box_(m,d*B*.8),t+k*B,.34,.15,.2); put(reed(m+(3 if m%12 in(4,9,11,2) else 4),d*B*.7),t+k*B,.16,.4,.25)
                if full: put(reed(m+12,d*B*.6,5),t+k*B,.10,-.3,.3)
                if d==1 and k%2==1: put(box_(m+2 if m%12 in(0,2,5,7,9) else m+1,.2*B),t+(k+.5)*B,.18,.15,.2)
else: # the shore. LEN seconds, and every bed is folded over its own start so there is no seam
    LEN=BARS*4*B; X=6.0; n=int(LEN*SR); nx=int(X*SR); trng=np.random.default_rng(11)
    def bed(c,k,o=2): # endless filtered noise
        x=bp(trng.normal(0,1,n+nx),c,k,o); a=np.sin(np.linspace(0,np.pi/2,nx)); y=x[:n].copy(); y[:nx]=y[:nx]*a+x[n:]*a[::-1]; return y/np.sqrt(np.mean(y**2))
    tt=np.arange(n)/SR; w=2*np.pi/LEN; slow=lambda *ks:sum(np.sin(w*k*tt+k*1.7) for k in ks)/len(ks)
    water=bed([180,1100],'band'); wash=bed([700,4200],'band'); air=bed([260,900],'band',1); hiss=bed([2500,7000],'band')
    lap=np.zeros(n); t=.4
    while t<LEN-.2: # each lap: a push up the sand and a longer slide back
        d=trng.uniform(1.6,2.9); q=np.arange(int(d*SR))/SR; e=np.minimum(1,q/.35)**2*np.exp(-np.maximum(0,q-.35)*2.1); idx=(int(t*SR)+np.arange(len(q)))%n; np.add.at(lap,idx,e*trng.uniform(.5,1)); t+=trng.uniform(1.7,3.4)
    breeze=np.clip(.5+.5*slow(3,5,8),0,1)**1.6
    for ch,sg in((L,1),(R,-1)): ch[:n]+=water*lap*.085*(1+.25*sg*slow(7,11))+np.roll(wash,sg*900)*lap**1.6*.05+water*.012+np.roll(air,sg*2400)*breeze*.075+np.roll(hiss,sg*1500)*breeze*.010
    for _ in range(9): # little plips and the odd real splash
        t=trng.uniform(1,LEN-3); p=trng.uniform(-.7,.7); big=trng.random()<.35
        for k in range(1 if not big else 6): q=tm(.11); f0=trng.uniform(500,1300); put(np.sin(2*np.pi*(f0*q+900*q*q*trng.uniform(.6,2)))*np.exp(-q*42),t+k*trng.uniform(.03,.09),.09 if not big else .06,p,.5)
        if big: put(noise(.9,[400,5200],'band',5.5)*np.minimum(1,tm(.9)*60),t,.09,p,.5)
    for t,p in((13,.6),(41,-.5),(70,.3)): # somebody small, far off
        for k in range(3): q=tm(.16); put(np.sin(2*np.pi*(2300+k*140)*q+2.2*np.sin(2*np.pi*24*q))*np.sin(np.pi*np.minimum(1,q/.16)),t+k*.24,.012,p,1.2)
    CHD=[[48,55,64,71,74],[45,52,60,67,71],[41,48,57,64,67],[43,50,59,62,69],[45,52,64,67,72],[41,53,60,64,69]] # Cmaj9, Am9, Fmaj9, Gadd9, Am7, Fmaj7
    D=LEN/6
    for c,notes in enumerate(CHD): # glassy, slow to arrive, slower to leave
        for i,m in enumerate(notes):
            d=D+5; q=tm(d); e=np.sin(np.clip(q/5.5,0,1)*np.pi/2)**2*np.sin(np.clip((d-q)/6,0,1)*np.pi/2)**2
            for det,p in((-.0022,-.7),(.0019,.7),(0,0)): F=f(m)*(1+det); x=(np.sin(2*np.pi*F*q+.6*np.sin(2*np.pi*.11*q+i))+.28*np.sin(4*np.pi*F*q+i)+.10*np.sin(6*np.pi*F*q))*(1+.22*np.sin(2*np.pi*(.07+i*.013)*q+c)); put(x*e,c*D,.026/(1+i*.12),p,.55)
        for k,(m,b) in enumerate([(notes[3]+12,3.0),(notes[4]+12,5.4),(notes[2]+24,9.1),(notes[4]+12,11.8)]): # a bowl or a bell, now and then
            if (c*3+k)%3==1: continue
            q=tm(5); put((np.sin(2*np.pi*f(m)*q)*np.exp(-q*.9)+.4*np.sin(2*np.pi*f(m)*2.76*q)*np.exp(-q*2.4)+.15*np.sin(2*np.pi*f(m)*5.4*q)*np.exp(-q*5))*np.minimum(1,q*90),c*D+b,.034,(-1)**k*.45,1.1)
CALM=WHO=='gulp'; q=tm(4.5 if CALM else 1.3); ir=[bp(rng.normal(0,1,len(q)),[250,5000],'band')*np.exp(-q*(1.1 if CALM else 4.5)) for _ in(0,1)]; L+=fftconvolve(W,ir[0])[:N]*.05; R+=fftconvolve(W,ir[1])[:N]*.05
n=int(BARS*4*B*SR); mix=np.stack([L,R],1); tail=mix[n:].copy(); mix=mix[:n]; mix[:len(tail)]+=tail # the echo wraps round, so the loop has no seam
mix=np.tanh(mix/np.percentile(np.abs(mix),99.8)*(.6 if CALM else .95))*.85; wavfile.write(sys.argv[2],SR,(mix*32767).astype(np.int16)); print(WHO,round(n/SR,1),'s rms',round(float(np.sqrt(np.mean(mix**2))),3))
