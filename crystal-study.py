import os
os.environ['MPLCONFIGDIR']='/private/tmp/codex-mpl-crystal'
import numpy as np, torch, torch.nn as nn, matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import pdist
from torch.utils.data import DataLoader,TensorDataset
torch.set_num_threads(4); torch.manual_seed(42); rng=np.random.default_rng(42)
N=10; D=200; lat=16
lattice=np.stack(np.meshgrid(np.arange(N),np.arange(N)),axis=-1).reshape(-1,2)
def samples(T,n):
 x=rng.normal(size=(n,N,N,2))
 x=gaussian_filter(x,sigma=(0,1,1,0),mode='wrap')
 x=x/np.sqrt(np.mean(x*x,axis=(1,2,3),keepdims=True))
 return (x*np.sqrt(.1225*T)).reshape(n,D).astype('float32')
# fixed field normalization produces correlated synthetic snapshots, not dynamical samples
T=rng.uniform(.1,4,9000).astype('float32'); X=np.vstack([samples(t,1) for t in T]); train=TensorDataset(torch.tensor(X[:7000]),torch.tensor(T[:7000,None]/4)); val=TensorDataset(torch.tensor(X[7000:]),torch.tensor(T[7000:,None]/4))
class VAE(nn.Module):
 def __init__(self):
  super().__init__(); self.enc=nn.Sequential(nn.Linear(201,256),nn.SiLU(),nn.Linear(256,128),nn.SiLU()); self.mu=nn.Linear(128,lat); self.lv=nn.Linear(128,lat); self.dec=nn.Sequential(nn.Linear(lat+1,128),nn.SiLU(),nn.Linear(128,256),nn.SiLU()); self.out=nn.Linear(256,200); self.var=nn.Linear(256,200)
 def forward(self,x,t):
  h=self.enc(torch.cat([x,t],1)); m=self.mu(h); v=self.lv(h).clamp(-10,8); z=m+torch.exp(v/2)*torch.randn_like(m); a,b=self.decode(z,t); return a,b,m,v
 def decode(self,z,t):
  h=self.dec(torch.cat([z,t],1)); return self.out(h),self.var(h).clamp(-9,3)
def loss(x,a,b,m,v): return (.5*(b+(x-a)**2*torch.exp(-b))).sum(1).mean()+(-.5*(1+v-m*m-v.exp()).sum(1)).mean()
m=VAE(); opt=torch.optim.Adam(m.parameters(),lr=.001); trainloader=DataLoader(train,batch_size=128,shuffle=True); valid=DataLoader(val,batch_size=256); history=[]
for epoch in range(45):
 vals=[]
 for loader,training in [(trainloader,True),(valid,False)]:
  m.train(training); tot=0
  for x,t in loader:
   with torch.set_grad_enabled(training):
    a,b,mu,lv=m(x,t); L=loss(x,a,b,mu,lv)
    if training: opt.zero_grad(); L.backward(); opt.step()
   tot+=L.item()*len(x)
  vals.append(tot/len(loader.dataset))
 history.append(vals)
 if epoch%10==0: print(epoch,vals,flush=True)
torch.save(m.state_dict(),'outputs/crystal-cvae-weights.pt')
def gen(T,n):
 with torch.no_grad():
  a,b=m.decode(torch.randn(n,lat),torch.full((n,1),T/4)); return (a+torch.exp(b/2)*torch.randn_like(a)).numpy()
def baseline(T,n): return rng.normal(0,np.sqrt(.1225*T),(n,D))
def metrics(x):
 u=x.reshape(-1,N,N,2); msd=np.mean(u*u,axis=(1,2,3))*2
 corr=np.mean(u*np.roll(u,-1,axis=1),axis=(1,2,3))/np.mean(u*u,axis=(1,2,3))
 pos=(u.reshape(-1,100,2)+lattice); order=(abs(np.exp(2j*np.pi*pos[:,:,0]).mean(1))+abs(np.exp(2j*np.pi*pos[:,:,1]).mean(1)))/2
 return msd,corr,order
Ts=np.array([.1,.5,1,2,3,4,5]); vals={}; figures=[]
for t in Ts:
 vals[t]=[metrics(samples(t,1000)),metrics(gen(t,1000)),metrics(baseline(t,1000))]
plt.rcParams.update({'font.size':11,'figure.dpi':150,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(1,3,figsize=(15,4)); names=['Mean squared displacement','Nearest-neighbor displacement correlation','Translational order']; cols=['#2467a0','#df7c26','#159a84']; labels=['Reference','CVAE','Independent baseline']
for j in range(3):
 for k in range(3):
  mean=[np.mean(vals[t][k][j]) for t in Ts]; se=[np.std(vals[t][k][j],ddof=1)/np.sqrt(1000) for t in Ts]; ax[j].errorbar(Ts,mean,yerr=se,label=labels[k],color=cols[k],marker='o',capsize=2)
 ax[j].axvspan(4,5,color='gray',alpha=.13); ax[j].set(xlabel='Temperature (dimensionless)',ylabel=names[j]); ax[j].grid(alpha=.2)
ax[0].legend(); fig.suptitle('Independent evaluation; shaded region is outside training range'); fig.tight_layout(); fig.savefig('outputs/crystal-observables.png',bbox_inches='tight'); plt.close(fig)
fig,axs=plt.subplots(2,3,figsize=(11,7))
for i,t in enumerate([.1,1,4]):
 for j,x in enumerate([samples(t,1),gen(t,1)]):
  p=lattice+x.reshape(100,2); axs[j,i].scatter(p[:,0],p[:,1],s=19,c=cols[j]); axs[j,i].set(xlim=(-2,11),ylim=(-2,11),title=f'{labels[j]}  T={t}',xlabel='x',ylabel='y'); axs[j,i].set_aspect('equal'); axs[j,i].grid(alpha=.15)
fig.tight_layout();fig.savefig('outputs/crystal-configurations.png',bbox_inches='tight');plt.close(fig)
fig,ax=plt.subplots(figsize=(7,4)); ax.plot(np.array(history)[:,0],label='Training');ax.plot(np.array(history)[:,1],label='Validation');ax.set(xlabel='Epoch',ylabel='Variational loss per configuration',title='CVAE optimization');ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig('outputs/crystal-training.png');plt.close(fig)
with open('outputs/crystal-results.csv','w') as f:
 f.write('temperature,method,msd,correlation,order\n')
 for t in Ts:
  for k in range(3): f.write(f'{t},{labels[k]},{np.mean(vals[t][k][0]):.6f},{np.mean(vals[t][k][1]):.6f},{np.mean(vals[t][k][2]):.6f}\n')
print('RESULTS',open('outputs/crystal-results.csv').read(),flush=True)
