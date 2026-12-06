import treadmill_initial_conditions_v8 as ic

# 기존 파일에 정의된 물리량 가져오기
m = ic.SPHERE_MASS
R = ic.SPHERE_RADIUS
I = ic.SPHERE_INERTIA
g = ic.GRAVITY

import math, argparse, json
from pathlib import Path
import numpy as np

# 연구 목적: 서로 다른 형상과 질량의 물체에 대해 동일한 조건에서 충돌 유무를 비교하기 위한 접촉 계산 설정.
# AI 요청 요약: 강체 접촉을 수치적으로 구현하고 관통 및 미세한 속도 오차를 처리할 기준을 제안해 줘.
# 아래 허용오차와 반복 횟수는 AI가 제안한 수치 설정이며 독립적인 민감도 검증은 수행하지 않음.
# 접촉 수치해석용 가정 (실측 물성값 아님)
SKIN=2e-5 # 접촉 탐지 허용 거리 [m]
BOUNCE=.10 # 반발 적용 속도 임계값 [m/s]
BETA=.2 # 관통 보정 비율
ITER=8 # 접촉 충격량 반복 횟수
FALL_Z=ic.FALL_Z # 질량중심의 탈락 높이 [m]
SLIP=1e-3 # 미끄럼 판정 임계값 [m/s]

# 연구 목적: 병진운동뿐 아니라 충돌에 의한 회전도 계산하기 위함.
# AI 요청 요약: 벡터 외적, 크기, 쿼터니언 곱과 벡터 회전을 계산하는 보조 함수를 작성해 줘.
def cross(a,b): return np.array((a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]))
def norm(a): return float(np.sqrt(a@a))
def qmul(a,b): return np.r_[a[0]*b[0]-a[1:]@b[1:],a[0]*b[1:]+b[0]*a[1:]+cross(a[1:],b[1:])]
def rotate(q,v):
    t=2*cross(q[1:],v); return v+q[0]*t+cross(q[1:],t)
# 강체 상태: 위치 p, 속도 v, 자세 q, 각운동량 L
# 자세에 따른 역관성텐서 갱신, 충격량에 따른 운동량 변화, semi-implicit Euler
# 위치 적분과 쿼터니언 자세 갱신을 포함함.
# 연구 목적: 충돌 이후 병진 및 회전 운동을 함께 계산하기 위함.
# AI 요청 요약: 위치·속도·자세·각운동량 상태와 충격량에 따른 갱신을 구현해 줘.
# Semi-implicit Euler 및 쿼터니언 갱신 방식은 AI가 선택한 구현이며, 다른 적분법과 직접 비교하지 않음.
class Body:
    def __init__(self,name,m,r,h,p,q,axes=None):
        self.name=name; self.m=m; self.r=r; self.h=h; self.p=np.array(p); self.q=np.array(q); self.v=np.zeros(3); self.L=np.zeros(3); self.active=True
        self.axes=None if axes is None else np.asarray(axes)
        diag=ic.inertia_diagonal(axes) if axes is not None else np.array(ic.CYLINDER_BODY_INERTIA_DIAGONAL)
        self.inv_diag=1/diag; self.refresh()
    def refresh(self):
        # 관성텐서: I_world^-1 = Q I_body^-1 Q^T
        self.Q=ic.rotation(self.q); self.axis=self.Q[:,2]; self.invI=(self.Q*self.inv_diag)@self.Q.T; self.w=self.invI@self.L
    # 운동량 및 각운동량 갱신: m Δv = J, ΔL = r × J
    def impulse(self,J,r):
        self.v+=J/self.m; self.L+=cross(r,J); self.w=self.invI@self.L
    # Semi-implicit Euler: 갱신된 속도로 위치 적분, 자세는 쿼터니언으로 갱신
    def advance(self,dt):
        self.p+=dt*self.v; mag=norm(self.w); angle=mag*dt
        if angle>1e-14:
            self.q=qmul(np.r_[math.cos(angle/2),self.w*(math.sin(angle/2)/mag)],self.q); self.q/=norm(self.q)
        self.refresh()
# 접촉 상대속도, 법선 및 접선 충격량 계산
# 연구 목적: 충돌 시 운동량 교환, 반발 및 마찰에 의한 운동 변화가 생존시간에 미치는 영향을 비교함.
# AI 요청 요약: 접촉점의 상대속도와 유효 질량을 구하고 법선 및 접선 충격량을 반복 계산하는 접촉 해법을 구현하고 오류를 수정해 줘.
# 접촉 충격량 반복 해법, 관통 보정 및 반발 임계값의 구체적인 구현은 AI 제안임.
class Contact:
    def __init__(self,a,b,p,n,gap,vel,props,dt,label):
        self.a=a; self.b=b; self.ra=p-a.p; self.rb=None if b is None else p-b.p; self.n=n; self.gap=gap; self.vel=vel; self.label=label
        self.ms,self.mk,self.e=props; self.jn=0.; self.jt=np.zeros(3)
        v=self.rel(); vn=v@n; self.target=-gap/dt if gap>0 else -BETA*gap/dt
        if vn < -BOUNCE and gap+dt*vn<=SKIN: self.target=max(self.target,-self.e*vn)
        self.sliding=norm(v-n*vn)>SLIP; self.kn=self.eff(n,n)
        t1=cross(n,np.eye(3)[np.argmin(np.abs(n))]); t1/=norm(t1); t2=cross(n,t1); self.T=np.array((t1,t2)).T
        self.K=np.linalg.inv(np.array([[self.eff(u,v) for v in (t1,t2)] for u in (t1,t2)]))
    def rel(self):
        v=self.a.v+cross(self.a.w,self.ra)
        return v-(self.vel if self.b is None else self.b.v+cross(self.b.w,self.rb))
    def eff(self,u,v):
        a=self.a; k=u@v/a.m+cross(self.ra,u)@a.invI@cross(self.ra,v)
        if self.b is not None:
            b=self.b; k+=u@v/b.m+cross(self.rb,u)@b.invI@cross(self.rb,v)
        return k
    def apply(self,J):
        self.a.impulse(J,self.ra)
        if self.b is not None: self.b.impulse(-J,self.rb)
    # 누적 접촉 충격량 반복 계산 및 쿨롱 마찰 한계 적용
    def solve(self):
        old=self.jn; self.jn=max(0.,old+(self.target-self.rel()@self.n)/self.kn)
        if self.jn!=old: self.apply((self.jn-old)*self.n)
        if self.jn==0 and not np.any(self.jt): return
        trial=self.jt-self.T@(self.K@(self.T.T@self.rel())); length=norm(trial)
        cap=(self.mk if self.sliding or length>self.ms*self.jn else self.ms)*self.jn
        new=trial if length<=cap else trial*(cap/length); diff=new-self.jt; self.jt=new; self.apply(diff)

# 구의 점접촉 및 원통의 선/면접촉을 유한 개의 점으로 근사
# 연구자 판단: 물체의 질량과 형상 차이를 비교하기 위해 구체(타원체 포함)와 원통을 구분해 모델링함.
# AI 요청 요약: 각 강체의 형상에 맞는 표면 접촉 후보점을 계산해 줘.
# AI 구현에서는 원통의 선·면 접촉을 유한 개의 점으로 근사함.
def supports(b,n):
    if b.axes is not None: return [b.p-ic.support_offset(b.axes,b.Q,n)]
    a=b.axis; radial=n-a*(a@n); l=norm(radial)
    if l<1e-9:
        u=rotate(b.q,np.array((1.,0.,0.))); v=cross(a,u); p=b.p-math.copysign(b.h/2,a@n)*a
        return [p+b.r*(math.cos(t)*u+math.sin(t)*v) for t in (0.,math.pi/2,math.pi,3*math.pi/2)]
    off=-b.r*radial/l
    return [b.p+off+s*b.h/2*a for s in (-1,1)]
BELT=(ic.MU_STATIC_BELT,ic.MU_KINETIC_BELT,ic.RESTITUTION_BELT); WOOD=(ic.MU_STATIC_WOOD,ic.MU_KINETIC_WOOD,ic.RESTITUTION_WOOD)
Z=np.array((0.,0.,1.)); N=np.array(ic.RAMP_NORMAL); ZERO=np.zeros(3); RP=np.array((ic.RAMP_END_X,0.,ic.RAMP_END_Z)); U=np.array(ic.BELT_VELOCITY)
# Test 1: 영상 시간 기준 속력 표시를 선형 근사. 실제 가속도 실측값은 아님.
BELT_ACCEL = ic.BELT_ACCELERATION  # m/s^2
BELT_MAX = ic.BELT_MAX_SPEED  # m/s; 최종 설정 6.0 m/s

def belt_speed(t):
    return min(BELT_MAX, BELT_ACCEL * max(0., t))

def belt_displacement(t):
    tc = BELT_MAX/BELT_ACCEL
    a = min(max(t,0.),tc)
    return .5*BELT_ACCEL*a*a + BELT_MAX*max(t-tc,0.)

# 환경 평면과 접촉 탐지 (모서리와 아랫면은 생략)
# 연구자 판단: 원본 영상의 벨트, 경사면, 측면 가이드를 포함하되 물체 간 충돌만 선택적으로 끌 수 있게 구성함.
# AI 요청 요약: 환경 평면의 범위와 다음 시간 단계의 접촉 가능성을 반영한 접촉 검출을 구현해 줘.
def plane_contacts(b,dt,belt_velocity):
    out=[]
    def add(n,o,v,props,label,inside):
        for p in supports(b,n):
            gap=(p-o)@n; proj=p-gap*n
            if not inside(proj): continue
            vn=(b.v+cross(b.w,p-b.p)-v)@n
            if gap<=SKIN or gap+dt*vn<=0: out.append(Contact(b,None,p,n,gap,v,props,dt,label))
    if b.p[2]>=0: add(Z,Z*ic.BELT_SURFACE_Z,belt_velocity,BELT,'belt',lambda p: ic.BELT_START_X<=p[0]<=ic.BELT_END_X and ic.BELT_Y_MIN<=p[1]<=ic.BELT_Y_MAX)
    if (b.p-RP)@N>=0: add(N,RP,ZERO,WOOD,'ramp',lambda p: ic.RAMP_START_X<=p[0]<=ic.RAMP_END_X and ic.RAMP_Y_MIN<=p[1]<=ic.RAMP_Y_MAX)
    for side in (-1,1):
        n=np.array((0.,-float(side),0.)); o=np.array((0.,side*ic.BELT_WIDTH/2,0.))
        if (b.p-o)@n>=0: add(n,o,ZERO,WOOD,'guide',lambda p: ic.GUIDE_X_MIN<=p[0]<=ic.GUIDE_X_MAX and 0<=p[2]<=ic.GUIDE_HEIGHT)
    return out

# 타원체-유한 원통 접촉. 외접구는 멀리 떨어진 물체의 빠른 배제용.
# 연구 목적: 반복되는 충돌 ON/OFF 실험에서 두 물체의 접촉 여부를 계산하기 위함.
# AI 요청 요약: 서로 멀리 떨어진 경우를 빠르게 제외하고 가까운 경우 상세 접촉 기하를 계산해 줘.
# 외접구를 이용한 사전 배제는 AI가 제안한 계산 방식임.
def pair_geometry(s,c):
    d=s.p-c.p; l=norm(d); n=d/max(l,1e-30)
    lower=l-max(s.axes)-math.hypot(c.r,c.h/2)
    if lower>.02: return lower,n,(s.p+c.p)/2
    return ic.pair_metric(s.p,s.axes,s.q,c.p,c.r,c.h,c.q)

# 충돌 OFF: 물체 간 접촉만 제거, 환경 접촉은 유지
# 충돌 ON: 물체 간 법선 충격량 및 마찰도 고려
# 연구자 판단: 충돌 유무와 벨트 경사각을 변화시키고 두 물체의 생존시간을 비교하는 것을 1차 연구 목표로 설정함.
# AI 요청 요약: 중력, 환경 접촉, 물체 간 충돌 ON/OFF, 위치·자세 갱신, 낙하 판정을 포함한 시뮬레이션을 구현해 줘.
# 세부 수치적분 및 접촉 반복 계산 방식은 AI 구현이며, 타임스텝별 결과 비교는 연구자가 수행함.
def simulate(on,dt,angle_deg=ic.BELT_INCLINE_DEG,shape='ellipsoid',separation=ic.LANE_SEPARATION,duration=ic.SIMULATION_DURATION,vy=ic.ELLIPSOID_INITIAL_VY):
    # 벨트 기준 좌표계: +x는 오르막, +z는 벨트 법선.
    # 벨트·고정 램프·가이드를 함께 기울이고 중력만 좌표변환한다.
    theta=math.radians(angle_deg)
    gravity=np.array([-g*math.sin(theta),0.,-g*math.cos(theta)])
    axes=ic.ELLIPSOID_AXES if shape=='ellipsoid' else ic.SPHERE_AXES
    sp,cp=ic.initial_positions(axes,separation)
    s=Body('ellipsoid',ic.SPHERE_MASS,max(axes),0,sp,ic.SPHERE_INITIAL_QUAT,axes)
    c=Body('cylinder',ic.CYLINDER_MASS,ic.CYLINDER_RADIUS,ic.CYLINDER_HEIGHT,cp,ic.CYLINDER_INITIAL_QUAT)
    s.v[1]=vy  # 선택적 측면 초기속도; 초기 각속도는 0
    bodies=[s,c]; rows=[]; events=[]; fall=[None,None]; exit_x=[None,None]; max_pen=0.; min_gap=1.; last_pair=False; impulse=0.; counts={}; max_vz=[0.,0.]; max_clearance=[0.,0.]
    def save(t,gap): rows.append([t,*s.p,*c.p,*s.v,*c.v,*s.w,*c.w,*s.q,*c.q,gap])
    save(0,pair_geometry(s,c)[0])
    for k in range(round(duration/dt)):
        t=k*dt; contacts=[]
        for b in bodies:
            if b.active: b.v+=gravity*dt; contacts.extend(plane_contacts(b,dt,np.array([belt_speed(t),0.,0.])))
        gap,n,p=pair_geometry(s,c) if all(b.active for b in bodies) else (float("nan"),ZERO,ZERO)
        if all(b.active for b in bodies):
            min_gap=min(min_gap,gap)
            if on:
                vn=(s.v+cross(s.w,p-s.p)-c.v-cross(c.w,p-c.p))@n
                if gap<=SKIN or gap+dt*vn<=0: contacts.append(Contact(s,c,p,n,gap,ZERO,WOOD,dt,'pair'))
        for q in contacts: max_pen=max(max_pen,-q.gap)
        for _ in range(ITER):
            for q in contacts: q.solve()
        pair=[q for q in contacts if q.label=='pair' and q.jn>1e-9]
        for q in contacts:
            if q.jn>1e-9: counts[q.a.name+'_'+q.label]=counts.get(q.a.name+'_'+q.label,0)+1
        if pair:
            impulse+=sum(q.jn for q in pair)
            if not last_pair: events.append(t)
        last_pair=bool(pair)
        for i,b in enumerate(bodies):
            if not b.active: continue
            max_vz[i]=max(max_vz[i],float(b.v[2])); b.advance(dt)
            if ic.BELT_START_X<=b.p[0]<=ic.BELT_END_X:
                max_clearance[i]=max(max_clearance[i],float(min(p[2] for p in supports(b,Z))))
            if exit_x[i] is None and b.p[0]>ic.BELT_END_X: exit_x[i]=(k+1)*dt
            if b.p[2]<FALL_Z: fall[i]=(k+1)*dt; b.active=False
        if (k+1)%max(1,round(.01/dt))==0 or pair or not any(b.active for b in bodies): save((k+1)*dt,pair_geometry(s,c)[0] if all(b.active for b in bodies) else float("nan"))
        if not any(b.active for b in bodies): break
    data=np.array(rows)
    return data,dict(angle_deg=angle_deg,belt_accel=BELT_ACCEL,belt_max=BELT_MAX,collision_on=on,dt=dt,shape=shape,separation=separation,duration=duration,vy=vy,fall_s=fall[0],fall_c=fall[1],exit_s=exit_x[0],exit_c=exit_x[1],pair_events=len(events),first_pair=events[0] if events else None,normal_impulse=impulse,min_gap=min_gap,max_penetration=max_pen,peak_z_s=float(data[:,3].max()),peak_z_c=float(data[:,6].max()),max_vz=max_vz,max_belt_clearance=max_clearance,contact_counts=counts,pair_times=events)

# 실행 및 저장. 애니메이션에서도 직접 호출하므로 NPZ 선행 생성 불필요.
# 연구자 판단: 충돌의 영향을 분리하기 위해 다른 초기 조건은 동일하게 유지하고 ON/OFF 결과를 비교함.
# AI 요청 요약: 두 조건을 각각 실행해 낙하시간, 충돌 시점 및 위치·속도 결과를 저장하고 비교 그래프로 출력해 줘.
def run_experiment(angle=ic.BELT_INCLINE_DEG,dt=ic.TIMESTEP,shape='ellipsoid',separation=ic.LANE_SEPARATION,duration=ic.SIMULATION_DURATION,vy=ic.ELLIPSOID_INITIAL_VY):
    import matplotlib.pyplot as plt
    if dt<=0 or duration<dt or separation<=0 or not all(map(math.isfinite,[angle,dt,duration,separation,vy])): raise ValueError('Invalid parameters')
    axes=ic.ELLIPSOID_AXES if shape=='ellipsoid' else ic.SPHERE_AXES
    print(f'Initial geometry: OK | gap = {ic.verify_geometry(axes,separation)*1000:.3f} mm',flush=True)
    out=Path(__file__).resolve().parent; prefix=f'v8_{shape}_{angle:g}deg_sep{separation:g}_vy{vy:g}'
    fig,axs=plt.subplots(3,2,figsize=(11,9),constrained_layout=True)
    results=[]; datasets=[]
    for i,on in enumerate((False,True)):
        tag='on' if on else 'off'; print(f'Running collision {tag.upper()}...',flush=True)
        data,result=simulate(on,dt,angle,shape,separation,duration,vy)
        datasets.append(data); results.append(result)
        np.savez_compressed(out/f'{prefix}_{tag}.npz',data=data,axes=axes,angle=angle,dt=dt,separation=separation,duration=duration,vy=vy)
        (out/f'{prefix}_{tag}.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
        for k in ('fall_s','fall_c','pair_events','first_pair','max_belt_clearance','max_penetration'): print(k,':',result[k],flush=True)
        for j,(a,b,label) in enumerate(((1,4,'Center x (m)'),(7,10,'Center vx (m/s)'),(3,6,'Center z (m)'))):
            ax=axs[j,i]; ax.plot(data[:,0],data[:,a],label=shape.capitalize()); ax.plot(data[:,0],data[:,b],label='Cylinder')
            ax.set(xlabel='Time (s)',ylabel=label,title=f'Collision {tag.upper()}' if j==0 else None); ax.grid(alpha=.25)
            if j==0: ax.axhline(ic.BELT_END_X,ls='--',color='gray',label='Belt end')
            if j==1: ax.plot(data[:,0],[belt_speed(t) for t in data[:,0]],':',color='gray',label='Belt speed')
            if result['first_pair'] is not None: ax.axvline(result['first_pair'],ls='--',color='gray',alpha=.5)
            ax.legend(loc='best')
    fig.suptitle(f'v8 | {shape} + cylinder | {angle:g} deg | dt={dt:g} s')
    fig.savefig(out/f'{prefix}_results.png',dpi=140)
    return datasets,results,fig

# 연구자 판단: 시뮬레이션 결과가 타임스텝에 민감함을 확인하고 여러 dt와 경사각으로 반복 실행함.
# AI 요청 요약: 경사각, dt, 물체 형상, 초기 간격을 명령행에서 변경할 수 있도록 구현해 줘.
def add_arguments(ap):
    ap.add_argument('--angle',type=float,default=ic.BELT_INCLINE_DEG)
    ap.add_argument('--dt',type=float,default=ic.TIMESTEP)
    ap.add_argument('--shape',choices=['ellipsoid','sphere'],default='ellipsoid')
    ap.add_argument('--separation',type=float,default=ic.LANE_SEPARATION)
    ap.add_argument('--duration',type=float,default=ic.SIMULATION_DURATION)
    ap.add_argument('--vy',type=float,default=ic.ELLIPSOID_INITIAL_VY,help='Initial lateral velocity of large body [m/s]')

if __name__=='__main__':
    import matplotlib.pyplot as plt
    ap=argparse.ArgumentParser(); add_arguments(ap); ap.add_argument('--no-show',action='store_true'); args=ap.parse_args()
    run_experiment(args.angle,args.dt,args.shape,args.separation,args.duration,args.vy)
    if not args.no_show: plt.show()
