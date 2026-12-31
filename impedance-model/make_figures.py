import os, math, numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from scipy.linalg import expm
out=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
os.makedirs(out,exist_ok=True)
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','Arial Unicode MS']
plt.rcParams['axes.unicode_minus']=False
# benchmark parameters
f0=50.; w0=2*np.pi*f0; Lf=2.5e-3; Rf=.15; Rg=.08; Lg=.8e-3; fci=500.; wc=2*np.pi*fci; Kp=Lf*wc; Ki=Rf*wc
# system diagram
fig,ax=plt.subplots(figsize=(12,3.4)); ax.set_xlim(0,12);ax.set_ylim(0,4);ax.axis('off')
def box(x,y,w,h,text,fc='#eef4fb'):
 p=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.08,rounding_size=.12',fc=fc,ec='#24527a',lw=1.6);ax.add_patch(p);ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=11)
def arrow(x1,y1,x2,y2,label=''):
 ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=14,lw=1.5,color='#34495e'))
 if label: ax.text((x1+x2)/2,(y1+y2)/2+.18,label,ha='center',fontsize=10)
box(.2,1.35,1.5,1.0,'直流侧 / VSC');box(2.2,1.35,1.6,1.0,'电流 PI\nKp + Ki/s');box(4.5,1.35,1.55,1.0,'L滤波器\nRf + sLf');box(7.0,1.35,1.25,1.0,'PCC\nv_dq');box(9.1,1.35,1.6,1.0,'RL电网\nRg + sLg')
arrow(1.7,1.85,2.2,1.85,'i*');arrow(3.8,1.85,4.5,1.85,'v*');arrow(6.05,1.85,7.0,1.85,'i_dq');arrow(8.25,1.85,9.1,1.85,'i注入')
ax.text(7.62,.72,'阻抗稳定性互联： det[I + Zg(s)Yc(s)] = 0',ha='center',fontsize=12,color='#8b1e3f')
ax.annotate('vPCC扰动 → −Yc(s)ΔvPCC',xy=(7.6,2.35),xytext=(6.3,3.3),arrowprops=dict(arrowstyle='->',color='#8b1e3f'),ha='center',fontsize=10)
fig.tight_layout();fig.savefig(out+'/图1_系统建模框图.png',dpi=220,bbox_inches='tight');plt.close(fig)
# frequency response
f=np.logspace(0,4.7,1600); s=1j*2*np.pi*f; Zc=Rf+s*Lf+Kp+Ki/s; Zgp=Rg+s*Lg+1j*w0*Lg; Zgm=Rg+s*Lg-1j*w0*Lg; lp=Zgp/Zc;lm=Zgm/Zc
fig,ax=plt.subplots(figsize=(8.6,5));ax.semilogx(f,20*np.log10(abs(Zc)),label='|Zc|');ax.semilogx(f,20*np.log10(abs(Zgp)),label='|Zg,+|');ax.set_xlabel('频率 / Hz');ax.set_ylabel('幅值 / dBΩ');ax.grid(True,which='both',alpha=.35);ax.legend();ax.set_title('变流器闭环阻抗与电网正号分支阻抗');fig.tight_layout();fig.savefig(out+'/图2_阻抗幅频.png',dpi=220);plt.close(fig)
fig,ax=plt.subplots(figsize=(7,6));ax.plot(lp.real,lp.imag,label='λ+(jω)');ax.plot(lm.real,lm.imag,label='λ−(jω)');ax.plot([-1],[0],'rx',ms=12,mew=2,label='临界点 −1');ax.set_xlabel('实部');ax.set_ylabel('虚部');ax.grid(True);ax.axis('equal');ax.legend();ax.set_title('广义 Nyquist 特征轨迹（采样频率 1 Hz–50 kHz）');fig.tight_layout();fig.savefig(out+'/图3_Nyquist特征轨迹.png',dpi=220);plt.close(fig)
# state response
J=np.array([[0,-1],[1,0.]])
Ltot=Lf+Lg;Rtot=Rf+Rg+Kp;Aii=-(Rtot*np.eye(2)+w0*Lg*J)/Ltot;Aixi=-(Ki/Ltot)*np.eye(2);Astate=np.block([[Aii,Aixi],[np.eye(2),np.zeros((2,2))]]);Bstate=np.vstack([-np.eye(2)/Ltot,np.zeros((2,2))]);dt=10e-6;Tend=.06;t=np.arange(0,Tend+dt/2,dt);Ad=expm(Astate*dt);Bd=np.linalg.solve(Astate,(Ad-np.eye(4))@Bstate);x=np.zeros((4,len(t)));u=np.zeros((2,len(t)));u[0,t>=.005]=10
for k in range(len(t)-1):x[:,k+1]=Ad@x[:,k]+Bd@u[:,k]
fig,ax=plt.subplots(figsize=(8.6,4.8));ax.plot(t*1000,x[0],label='Δid');ax.plot(t*1000,x[1],label='Δiq');ax.axvline(5,color='gray',ls='--',lw=1);ax.set_xlabel('时间 / ms');ax.set_ylabel('电流扰动 / A');ax.grid(True,alpha=.35);ax.legend();ax.set_title('电网等值电源 d轴电压 +10 V 阶跃响应');fig.tight_layout();fig.savefig(out+'/图4_阶跃响应.png',dpi=220);plt.close(fig)
# sensitivity poles + Nyquist min distance
sens=[]
for lg in [0.2e-3,.8e-3,1.5e-3,3e-3]:
 A=[Lf+lg,Rf+Rg+Kp,Ki]; poly=np.convolve(A,A);poly[2]+=(w0*lg)**2;poles=np.roots(poly)
 zgp=Rg+1j*2*np.pi*f*lg+1j*w0*lg;zgm=Rg+1j*2*np.pi*f*lg-1j*w0*lg;d=np.min(np.r_[abs(1+zgp/Zc),abs(1+zgm/Zc)])
 sens.append((lg*1e3,np.max(poles.real),d,poles))
fig,ax=plt.subplots(figsize=(8.5,4.6));xv=[z[0] for z in sens];ax.plot(xv,[z[1] for z in sens],'o-',label='最大闭环极点实部');ax.set_xlabel('电网电感 Lg / mH');ax.set_ylabel('最大极点实部 / (1/s)');ax.grid(True,alpha=.35);ax2=ax.twinx();ax2.plot(xv,[z[2] for z in sens],'s--',color='#c65f24',label='Nyquist采样最小距离');ax2.set_ylabel('至 −1 的采样最小距离');lines=ax.get_lines()+ax2.get_lines();ax.legend(lines,[z.get_label() for z in lines],loc='best');ax.set_title('电网电感敏感性：稳定性指标随网侧电感变化');fig.tight_layout();fig.savefig(out+'/图5_电感敏感性.png',dpi=220);plt.close(fig)
# print results
print('gains',Kp,Ki)
Ap=np.array([Lf+Lg,Rf+Rg+Kp,Ki]);poly=np.convolve(Ap,Ap);poly[2]+=(w0*Lg)**2;poles=np.roots(poly);print('poly',poly);print('poles',poles);print('maxabs id',max(abs(x[0])),'iq',max(abs(x[1])),'last',x[:2,-1]);print('sens',[(z[0],z[1],z[2],np.round(z[3],4).tolist()) for z in sens])

np.savetxt(out+'/sweep.csv',[row[:3] for row in sens],delimiter=',',header='Lg_mH,max_real_per_s,min_distance',comments='')
np.savetxt(out+'/step.csv',np.c_[t,x[:2].T],fmt='%.9g',delimiter=',',header='time_s,id_A,iq_A',comments='')
np.savetxt(out+'/frequency.csv',np.c_[f,Zc.real,Zc.imag,lp.real,lp.imag,lm.real,lm.imag],fmt='%.9g',delimiter=',',header='Hz,Zc_re_ohm,Zc_im_ohm,plus_re,plus_im,minus_re,minus_im',comments='')
