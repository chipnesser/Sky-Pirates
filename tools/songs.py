# Two original tunes. python3 tools/songs.py fish out.wav   /   python3 tools/songs.py gulp out.wav
# fish: a brisk 1930s travelling swing: walking bass, brushes, chugging guitar, clarinet and muted brass. gulp: a sunny steel-pan bounce.
import sys, numpy as np
from scipy.signal import butter, sosfilt, fftconvolve, lfilter
from scipy.io import wavfile
SR=44100; WHO=sys.argv[1]; rng=np.random.default_rng(4); FISH=WHO=='fish'; BPM=176 if FISH else 116; B=60/BPM; BARS=48 if FISH else 32; N=int((BARS*4*B+3)*SR); L=np.zeros(N); R=np.zeros(N); W=np.zeros(N); f=lambda m:440*2**((m-69)/12)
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
else:
    form=(['C','F','G','C','Am','F','G','C']+['C','F','G','C','Am','Dm','G','C'])+(['F','F','C','C','G','G','C','C']+['C','F','G','C','Am','F','G','C'])
    H1=[(0,[(0,67),(.75,72),(1.5,76),(2.5,74),(3.25,72)]),(1,[(0,69),(.75,72),(1.5,77),(2.5,76),(3.25,74)]),(2,[(0,71),(.75,74),(1.5,79),(2.5,77),(3.25,74)]),(3,[(0,76),(1,72),(1.5,67),(2.5,72)]),(4,[(0,72),(.75,76),(1.5,81),(2.5,79),(3.25,76)]),(5,[(0,77),(.75,76),(1.5,74),(2.5,72),(3.25,69)]),(6,[(0,71),(.75,74),(1.5,77),(2.5,79),(3.25,83)]),(7,[(0,84),(1,79),(1.5,76),(2.5,72)])]
    H2=[(0,[(0,81),(.5,81),(1.5,77),(2.5,81),(3.5,84)]),(1,[(1,81),(1.5,77),(2.5,72)]),(2,[(0,79),(.5,79),(1.5,76),(2.5,79),(3.5,84)]),(3,[(1,79),(1.5,76),(2.5,72)]),(4,[(0,74),(.5,77),(1.5,79),(2.5,83),(3.5,86)]),(5,[(1,83),(1.5,79),(2.5,77)]),(6,[(0,76),(.75,79),(1.5,84),(2.5,88)]),(7,[(0,84),(1.5,79),(2.5,72)])]
    for b,c in enumerate(form):
        t=b*4*B; r,ns=CH[c]; r=r+12 if r<33 else r
        for k,m,d in [(0,r,1),(1.5,r+7,.6),(2,r+12,.7),(3,r+7,.6),(3.5,r+4 if c not in('Am','Dm') else r+3,.4)]: x=bp(pluck(m,d*B+.1,.3,.996),700); q=tm(len(x)/SR)[:len(x)]; put(x/np.max(np.abs(x))*.6+np.sin(2*np.pi*f(m)*q)*np.exp(-q*4)*.5,t+k*B,.34,0,.03)
        for k in (.5,1.5,2.5,3.5):
            for i,m in enumerate(ns): put(bp(pluck(m,.12,.7,.98),220,'high'),t+k*B+i*.003,.10,-.5,.12)
        for k in range(8): put(noise(.06,6500,dec=60),t+k*B/2,.05 if k%2 else .028,.45,.05)
        kick(t,.38); kick(t+2*B,.34); kick(t+3.5*B,.16)
        for k in (1,3): put(noise(.09,[1500,6000],'band',38),t+k*B,.12,.12,.2)
        for k in (1.5,3.25): q=tm(.09); put(np.sin(2*np.pi*(820 if k<2 else 640)*q)*np.exp(-q*45),t+k*B,.07,-.25,.2)
    for b0,S,h in [(0,H1,0),(8,H1,1),(16,H2,1),(24,H1,2)]:
        for bar,notes in S:
            for k,m in notes:
                t=(b0+bar)*4*B+k*B
                for j in range(3): put(pan_(m,.7),t+j*.0,.075 if j==0 else 0,.15,.4)
                if h: put(pan_(m-(4 if m%12 in(4,11,9) else 5 if m%12==0 else 3),.6),t,.04,-.3,.4)
                if h==2 and k%1==0: put(pan_(m+12,.4),t+B*.5,.022,.5,.5)
q=tm(1.3); ir=[bp(rng.normal(0,1,len(q)),[250,5000],'band')*np.exp(-q*4.5) for _ in(0,1)]; L+=fftconvolve(W,ir[0])[:N]*.05; R+=fftconvolve(W,ir[1])[:N]*.05
n=int(BARS*4*B*SR); mix=np.stack([L,R],1); tail=mix[n:].copy(); mix=mix[:n]; mix[:len(tail)]+=tail # the echo wraps round, so the loop has no seam
mix=np.tanh(mix/np.percentile(np.abs(mix),99.8)*.95)*.85; wavfile.write(sys.argv[2],SR,(mix*32767).astype(np.int16)); print(WHO,round(n/SR,1),'s rms',round(float(np.sqrt(np.mean(mix**2))),3))
