import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from scan_stopping_ratio_v8 import load_pair, DT, SEP, DURATION, VY

# Fixed before seeing the new results. Test angles must not be used for tuning/routing.
TRAIN = [0,.1,.2,.3,.4,.5,.6,.627,.65,.7,.8,.9,1,1.5,2,2.5,3,3.5,4,4.5,5,6,7,8,9,10,15,20,25,30]
TEST = [.05,.15,.25,.35,.45,.55,.675,.85,1.25,1.75,2.25,3.25,4.25,5.5,6.5,7.5,8.5,9.5,12.5,17.5,22.5,27.5]
NAMES = ['I: no negative motion','II: rebound','III: no positive rebound']
MODELS = ['Linear interpolation','Polynomial d2','Ridge d3','KNN k3']
V_TOL=.02


# 연구자 판단: 전체 각도에 대해 하나의 모델을 적용하기보다 운동 유형별 ML의 유효성과 한계를 비교하는 방향으로 연구 목표를 수정함.
# AI 요청 요약: 구체의 x방향 속도 부호를 기준으로 음의 운동 없음, 양의 방향 반전, 반전 없음의 세 유형을 구분해 줘.
# 세부 분류 규칙과 0.02 m/s 임계값은 AI 제안을 반영함.
def classify(d, info):
    t,v=d[:,0],d[:,7]
    if info['fall_s'] is not None:
        v=v[t < info['fall_s']]
    neg=np.flatnonzero(v < -V_TOL)
    if not len(neg): return 0
    return 1 if np.any(v[neg[0]+1:] > V_TOL) else 2


# 연구 목적: 동일한 시뮬레이션 조건에서 학습·검증 표본을 확보하고 중복 계산을 줄이기 위함.
# AI 요청 요약: 기존 궤적의 실험 조건을 검사하고 조건이 맞으면 재사용하며 누락된 각도만 계산해 줘.
def get_run(root, cache, a, ic, simulate):
    name=f'v8_sphere_{a:g}deg_sep0.3_vy0_on.npz'
    for p in (cache/name, root/'stopping_scan_cache_dt000075'/name, root/name):
        if not p.exists(): continue
        try:
            d,info,R=load_pair(p,a)
            if not np.isclose(info['belt_accel'],ic.BELT_ACCELERATION) or not np.isclose(info['belt_max'],ic.BELT_MAX_SPEED):
                raise ValueError('belt setting mismatch')
            if not np.isclose(R,ic.SPHERE_AXES[0]): raise ValueError('sphere radius mismatch')
            return d,info,'cached'
        except (ValueError,KeyError,OSError) as e:
            print(f'  {p.name}: {e}',flush=True)
    print(f'  Simulating {a:g} deg (ON only)',flush=True)
    d,info=simulate(True,DT,a,'sphere',SEP,DURATION,VY)
    p=cache/name
    np.savez_compressed(p,data=d,axes=ic.SPHERE_AXES,angle=a,dt=DT,separation=SEP,duration=DURATION,vy=VY)
    p.with_suffix('.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    return d,info,'new'


def predict(name,x,y,q):
    x=np.asarray(x,float); y=np.asarray(y,float); q=np.asarray(q,float)
    # 연구자 판단: 수업에서 배운 회귀 및 KNN을 활용해 운동 유형별 예측 성능을 비교함.
    # AI 요청 요약: 다항회귀, Ridge, KNN을 같은 입력·출력 구조로 비교하고 단순 선형 보간 기준도 추가해 줘.
    # 세부 차수, alpha, 이웃 수 및 거리 가중 설정은 AI 제안을 반영함.
    if name=='Linear interpolation': return np.interp(q,x,y)
    if name=='Polynomial d2':
        model=make_pipeline(StandardScaler(),PolynomialFeatures(2,include_bias=False),LinearRegression())
    elif name=='Ridge d3':
        model=make_pipeline(StandardScaler(),PolynomialFeatures(3,include_bias=False),Ridge(alpha=.1))
    else: model=KNeighborsRegressor(n_neighbors=3,weights='distance')
    if len(x)<4: return None
    return np.clip(model.fit(x[:,None],y).predict(q[:,None]),0,DURATION)


def save(path,rows):
    if not rows: return
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


# 연구 목적: 새 각도의 실제 궤적을 미리 알지 못하는 상황에서도 구간별 모델을 적용할 수 있어야 함.
# AI 요청 요약: 검증 데이터의 실제 운동 유형을 사용하지 않고 가장 가까운 학습 각도의 유형으로 배정해 줘.
# 최근접 학습 각도를 이용한 배정 방식은 AI 제안임.
def routing(x, labels, q):
    # Nearest calibration angle gives a midpoint boundary; allows re-entrant regimes.
    return labels[np.abs(np.asarray(q)[:,None]-x[None,:]).argmin(axis=1)]


# 연구자 판단: 운동 영역을 구분한 뒤 ML을 적용하고 성능을 검증하여 영역별 유효성과 한계를 분석하는 것을 최종 목표로 결정함.
# AI 요청 요약: 학습·검증 각도를 분리하고 전체 학습과 유형별 학습을 같은 검증 각도에서 비교해 줘.
def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--no-show',action='store_true'); args=ap.parse_args()
    import treadmill_initial_conditions_v8 as ic
    from dynamics_v8 import simulate
    root=Path.cwd(); out=root/'final_regime_results'; out.mkdir(exist_ok=True)
    cache=out/'cache'; cache.mkdir(exist_ok=True)
    rows=[]
    for split,angles in [('train',TRAIN),('test',TEST)]:
        print(f'\n--- {split.upper()} ({len(angles)} angles) ---',flush=True)
        for i,a in enumerate(angles,1):
            d,info,src=get_run(root,cache,a,ic,simulate)
            fs,fc=info['fall_s'],info['fall_c']
            row=dict(angle_deg=a,split=split,regime=classify(d,info),sphere_s=DURATION if fs is None else fs,can_s=DURATION if fc is None else fc,source=src,pair_events=info.get('pair_events',-1),censored=(fs is None and fc is None))
            row['both_s']=min(row['sphere_s'],row['can_s']); rows.append(row)
            print(f'{i:2}/{len(angles)} | {a:6g} deg | {NAMES[row["regime"]]} | Tboth={row["both_s"]:.4f} s | {src}',flush=True)
            save(out/'data.csv',rows)
    tr=[r for r in rows if r['split']=='train']; te=[r for r in rows if r['split']=='test']
    x=np.array([r['angle_deg'] for r in tr]); y=np.array([r['both_s'] for r in tr]); z=np.array([r['regime'] for r in tr]); q=np.array([r['angle_deg'] for r in te]); actual=np.array([r['both_s'] for r in te]); zt=np.array([r['regime'] for r in te]); routed=routing(x,z,q)
    print('\nCalibration transition brackets:')
    for i in np.flatnonzero(z[1:]!=z[:-1]): print(f'{x[i]:g}--{x[i+1]:g} deg: {NAMES[z[i]]} -> {NAMES[z[i+1]]}')
    print(f'Routing agreement on held-out angles: {sum(routed==zt)}/{len(q)}')
    metrics=[]; predictions=[]
    fig,axs=plt.subplots(3,2,figsize=(13,10),constrained_layout=True)
    for r in range(3):
        m=z==r; h=routed==r; xx=x[m]; yy=y[m]; qq=q[h]; tt=actual[h]
        ax,ax2=axs[r]
        ax.scatter(xx,yy,c='black',label='Train',zorder=5); ax.scatter(qq,tt,marker='x',c='black',label='Held-out',zorder=5)
        ax.set(title=f'{NAMES[r]} | n={sum(m)}/{sum(h)}',xlabel='Angle (deg)',ylabel='Both survive (s)')
        ax2.set(title='Held-out RMSE (lower is better)',ylabel='RMSE (s)')
        for a0 in (ax,ax2): a0.grid(alpha=.25)
        if not len(xx) or not len(qq): print(f'{NAMES[r]}: not enough data'); continue
        # 연구 목적: 예측 정확도 개선이 실제 생존시간 최적화 개선으로 이어지는지 구별하기 위함.
        # AI 요청 요약: 기존 학습 표본의 최대값과 후보의 실제 결과를 비교해 gain 및 표본 내 최선값 대비 regret를 계산해 줘.
        # Within each region, all methods select from identical train+test candidates.
        # The held-out outcomes are revealed only for scoring; no fit uses them.
        train_best=int(np.argmax(yy)); reference=max(yy.max(),tt.max())
        metrics.append(dict(regime=r,scope='baseline',model='Best sampled training angle',n_train=len(xx),n_test=len(qq),rmse=np.nan,mae=np.nan,nrmse=np.nan,r2=np.nan,chosen_angle=xx[train_best],chosen_is_new=False,actual_survival=yy[train_best],observed_reference=reference,regret=reference-yy[train_best],gain_over_train=0.))
        labels=[]; errors=[]
        for scope in ('global','regional'):
            for name in MODELS:
                if scope=='global' and name=='Linear interpolation': continue
                p=predict(name,x if scope=='global' else xx,y if scope=='global' else yy,qq)
                if p is None: continue
                # 연구 목적: 모델별 예측 오차와 최적화 성능을 동일한 검증 데이터에서 평가함.
                # AI 요청 요약: RMSE 등 오차 지표와 선택 각도의 실제 생존시간 및 개선량을 함께 기록해 줘.
                # RMSE는 수업의 회귀 오차 개념을 활용하며 최적화 비교 구조는 AI 제안을 반영함.
                err=p-tt; rmse=float(np.sqrt(np.mean(err**2))); spread=float(np.ptp(tt)); sst=float(np.sum((tt-tt.mean())**2))
                # Allow retaining the measured best training point if prediction offers no improvement.
                j=int(np.argmax(p)); new=bool(p[j]>yy[train_best]); chosen=qq[j] if new else xx[train_best]; achieved=tt[j] if new else yy[train_best]
                metrics.append(dict(regime=r,scope=scope,model=name,n_train=len(x) if scope=='global' else len(xx),n_test=len(qq),rmse=rmse,mae=float(np.mean(abs(err))),nrmse=rmse/spread if spread>0 else np.nan,r2=1-float(np.sum(err**2))/sst if sst>0 else np.nan,chosen_angle=chosen,chosen_is_new=new,actual_survival=achieved,observed_reference=reference,regret=reference-achieved,gain_over_train=achieved-yy[train_best]))
                for a,b,c in zip(qq,p,tt): predictions.append(dict(regime=r,scope=scope,model=name,angle_deg=a,predicted_s=b,actual_s=c))
                print(f'{NAMES[r]} | {scope:8} | {name:20} | RMSE={rmse:.4f} s | chosen={chosen:g} deg | actual={achieved:.4f} s | gain={achieved-yy[train_best]:+.4f} s | regret={reference-achieved:.4f} s')
                labels.append(('G ' if scope=='global' else 'R ')+name.replace('Linear interpolation','Interp').replace('Polynomial','Poly')); errors.append(rmse)
                if scope=='regional':
                    ax.scatter(qq,p,s=25,label=name,alpha=.8)
        ax.legend(fontsize=7); ax2.bar(np.arange(len(errors)),errors); ax2.set_xticks(np.arange(len(errors)),labels,rotation=30,ha='right',fontsize=8)
    # 연구 목적: 구간별 예측 성능의 차이와 최적화의 실제 이점을 비교하고 최종 발표에서 한계를 설명하기 위함.
    # AI 요청 요약: 모델별 지표, 예측값, 운동 유형 배정 결과를 표와 그래프로 저장해 줘.
    save(out/'metrics.csv',metrics); save(out/'predictions.csv',predictions)
    save(out/'routing.csv',[dict(angle_deg=a,calibration_regime=int(b),actual_regime=int(c),agreement=bool(b==c)) for a,b,c in zip(q,routed,zt)])
    fig.suptitle('Fruit Race | same held-out angles | global vs regime-aware regression')
    fig.savefig(out/'model_comparison.png',dpi=160)
    fig2,ax=plt.subplots(figsize=(11,5),constrained_layout=True)
    for r in range(3):
        for split,mark in [('train','o'),('test','x')]:
            rr=[a for a in rows if a['regime']==r and a['split']==split]
            if rr: ax.scatter([a['angle_deg'] for a in rr],[a['both_s'] for a in rr],marker=mark,label=f'{NAMES[r]} ({split})',color=f'C{r}')
    ax.set(xlabel='Angle (deg)',ylabel='Both survive (s)',title='Observed dynamical regimes and survival time'); ax.legend(fontsize=8); ax.grid(alpha=.25)
    fig2.savefig(out/'regimes.png',dpi=160)
    print(f'\nSaved results to {out}')
    # 연구자 고찰: ML의 최적화 이점이 제한적인 이유로 독립변수가 경사각 하나뿐이라는 점을 고려함.
    # 향후 물체 간 초기 거리 등 독립변수를 추가할 수 있으나 이번 연구에서는 해당 가설을 검증하지 않음.
    print('Reference is best sampled train/test point, not a proven continuous optimum.')
    print('Test set is fixed; model selection after reading results is exploratory. 30 s values are capped.')
    if not args.no_show: plt.show()

if __name__=='__main__': main()