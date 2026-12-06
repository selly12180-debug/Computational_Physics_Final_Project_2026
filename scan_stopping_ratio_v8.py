import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

DT, SEP, DURATION, VY = .00075, .30, 30., 0.
WINDOW, SLIP_TOL, Z_TOL, ACC_TOL = .20, .015, .005, .035
V_TOL = .02
DEFAULT_ANGLES = list(np.arange(0, 5.01, .5)) + [10, 15, 20, 25, 30]


# 연구자 판단: dt와 경사각을 바꾸어 반복 실험하였으므로 서로 다른 조건의 결과를 섞지 않아야 함.
# AI 요청 요약: NPZ와 JSON의 각도, dt, 초기조건을 비교하여 일치하는 충돌 ON 궤적만 읽어 줘.
def load_pair(path, angle):
    with np.load(path) as f:
        for key, value in [('dt', DT), ('angle', angle), ('separation', SEP), ('duration', DURATION), ('vy', VY)]:
            if not np.isclose(float(f[key]), value, rtol=0, atol=1e-9):
                raise ValueError(f'{key} mismatch: {float(f[key])} != {value}')
        d, axes = f['data'], f['axes']
    with path.with_suffix('.json').open(encoding='utf-8') as f:
        info = json.load(f)
    for key, value in [('dt', DT), ('angle_deg', angle), ('separation', SEP), ('duration', DURATION), ('vy', VY)]:
        if not np.isclose(float(info[key]), value, rtol=0, atol=1e-9):
            raise ValueError(f'JSON {key} mismatch')
    if not info['collision_on'] or info['shape'] != 'sphere':
        raise ValueError('Not collision-ON sphere data')
    if d.ndim != 2 or d.shape[1] < 19 or not np.all(np.diff(d[:,0]) > 0):
        raise ValueError('Unexpected trajectory layout')
    if not np.allclose(axes, axes[0]):
        raise ValueError('Not a sphere')
    return d, info, float(axes[0])


# 연구자 관찰: 애니메이션에서 물체의 운동 방향 변화와 충돌 이후 벨트에 의한 이탈 양상을 확인함.
# 연구 목적: 생존시간의 불규칙한 각도 의존성을 물리적으로 해석하기 위함.
# AI 요청 요약: 첫 방향 반전 후 안정적인 구름운동을 찾아 이론 가속도 및 정지거리 비율을 계산해 줘.
# 구름운동 판정 창과 허용오차, 정지거리 지표의 구체적인 구성은 AI 제안을 반영함.
def analyze(angle, d, info, R, ic):
    t, x, z, v, wy = d[:,0], d[:,1], d[:,3], d[:,7], d[:,14]
    A, vmax = float(info['belt_accel']), float(info['belt_max'])
    end = float(ic.BELT_END_X)
    a = (2*A - 5*9.81*np.sin(np.deg2rad(angle)))/7
    fs, fc = info['fall_s'], info['fall_c']
    row = dict(angle_deg=angle, sphere_s=DURATION if fs is None else fs,
               can_s=DURATION if fc is None else fc,
               sphere_censored=fs is None, both_censored=fs is None and fc is None,
               a_theory=a, status='', t0=np.nan, x0=np.nan, v0=np.nan,
               a_fit=np.nan, slip_rms=np.nan, eta=np.nan, prediction='', outcome='')
    row['both_s'] = min(row['sphere_s'], row['can_s'])
    active = (t < fs) if fs is not None else np.ones(len(t), bool)
    # State saved at t uses belt speed evaluated at t-dt in the v8 solver.
    vb = np.minimum(A*np.maximum(t-DT,0), vmax)
    slip = v - R*wy - vb
    good = (active & (v > V_TOL) & (x > ic.RAMP_END_X+.02) & (x < end)
            & (np.abs(z-R) <= Z_TOL) & (np.abs(slip) <= SLIP_TOL)
            & (t < vmax/A if A > 0 else np.ones(len(t), bool)))
    down = np.flatnonzero(active & (v < -V_TOL))
    if not len(down):
        row['status']='no initial negative motion'; return row
    up = np.flatnonzero(active & (np.arange(len(t)) > down[0]) & (v > V_TOL))
    if not len(up):
        row['status']='no positive rebound'; return row
    first = up[0]
    # Do not silently substitute a later rebound for the first one.
    stop = np.flatnonzero((np.arange(len(t)) > first) & ((v < -V_TOL) | (x >= end) | ~active))
    last = stop[0] if len(stop) else len(t)
    events = np.array(info.get('pair_times', []), dtype=float)
    chosen = None
    for j in range(first, last):
        if t[j]-t[first] < WINDOW or not good[j]:
            continue
        k = np.searchsorted(t, t[j]-WINDOW, side='right')-1
        if k < first or j-k < 3 or not np.all(good[k:j+1]):
            continue
        if np.any((events >= t[k]-DT) & (events <= t[j])):
            continue
        slope = np.polyfit(t[k:j+1], v[k:j+1], 1)[0]
        if abs(slope-a) > ACC_TOL:
            continue
        chosen = (j,k,slope); break
    if chosen is None:
        row['status']='no stable first-rebound rolling window'; return row
    j,k,slope = chosen
    row.update(t0=t[j], x0=x[j], v0=v[j], a_fit=slope,
               slip_rms=np.sqrt(np.mean(slip[k:j+1]**2)))
    # 연구 목적: 양의 방향 운동 이후 다시 반전하는 경우와 벨트 끝을 먼저 통과하는 경우를 구분함.
    # AI 요청 요약: 감속 조건의 이론 정지거리와 남은 거리를 비교하고 실제 궤적의 결과와 대조해 줘.
    # 등가속도 구름운동 근사이므로 이후 충돌과 벨트 속력 포화 여부를 별도로 표시함.
    if a >= 0:
        row['status']='rolling but no theoretical deceleration'; return row
    row['eta'] = v[j]**2/(-2*a*(end-x[j]))
    row['prediction'] = 'REVERSE' if row['eta'] < 1 else 'EXIT'
    future = np.flatnonzero((np.arange(len(t)) > j) & active & ((v <= 0) | (x >= end)))
    if len(future):
        q = future[0]
        row['outcome'] = 'EXIT' if x[q] >= end else 'REVERSE'
    else:
        q = len(t)-1
        row['outcome'] = 'UNOBSERVED'
    # Flag violations of the constant-acceleration model after t0.
    if np.any((events > t[j]) & (events <= t[q])) or (A > 0 and t[q] >= vmax/A):
        row['status']='later collision or belt speed cap'
    else:
        row['status']='OK'
    return row


# 연구자 판단: 경사각별 반복 실험 결과를 이용해 물리적 해석이 특정 예시에만 성립하는지 확인하고자 함.
# AI 요청 요약: 기존 궤적을 탐색하고 누락된 조건만 선택적으로 계산하는 일괄 분석 기능을 작성해 줘.
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--fill-missing', action='store_true')
    ap.add_argument('--no-show', action='store_true')
    args=ap.parse_args()
    root=Path.cwd(); sys.path.insert(0,str(root))
    import treadmill_initial_conditions_v8 as ic
    snapshot=root/'optimization_sphere_min_data.csv'
    angles=set()
    if snapshot.exists():
        with snapshot.open(encoding='utf-8-sig',newline='') as f:
            angles.update(float(r['angle_deg']) for r in csv.DictReader(f))
    else:
        angles.update(DEFAULT_ANGLES)
    for p in root.glob('v8_sphere_*deg_sep0.3_vy0_on.npz'):
        try: angles.add(float(p.name.split('_')[2].removesuffix('deg')))
        except ValueError: pass
    angles=sorted(a for a in angles if 0 <= a <= 30)
    cache=root/'stopping_scan_cache_dt000075'
    rows=[]; missing=[]
    for a in angles:
        name=f'v8_sphere_{a:g}deg_sep0.3_vy0_on.npz'
        loaded=None
        for path in (root/name,cache/name):
            if not path.exists(): continue
            try:
                loaded=load_pair(path,a); break
            except (ValueError, KeyError, OSError) as e:
                print(f'{a:g} deg: skipped {path.name}: {e}',flush=True)
        if loaded is None and args.fill_missing:
            from dynamics_v8 import simulate
            print(f'{a:g} deg: simulating missing trajectory (ON only)',flush=True)
            d, info=simulate(True,DT,a,'sphere',SEP,DURATION,VY)
            axes=np.asarray(ic.SPHERE_AXES)
            cache.mkdir(exist_ok=True)
            np.savez_compressed(cache/name,data=d,axes=axes,angle=a,dt=DT,separation=SEP,duration=DURATION,vy=VY)
            (cache/name).with_suffix('.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
            loaded=(d,info,float(axes[0]))
        if loaded is None:
            missing.append(a); continue
        row=analyze(a,*loaded,ic); rows.append(row)
        print(f'{a:5g} deg | t0={row["t0"]:7.3f} | x0={row["x0"]:7.3f} | v0={row["v0"]:7.3f} | eta={row["eta"]:7.3f} | Tboth={row["both_s"]:6.3f} | {row["prediction"]}/{row["outcome"]} | {row["status"]}',flush=True)
    print(f'\nMatched trajectories: {len(rows)}/{len(angles)}; missing or mismatched: {missing}')
    if missing: print('To generate missing trajectories: python scan_stopping_ratio_v8.py --fill-missing')
    if not rows: return
    with (root/'stopping_ratio_scan_v8.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    # 연구 목적: 물리적 지표가 각도 및 생존시간의 변화를 얼마나 설명하는지 비교하기 위함.
    # AI 요청 요약: 정지거리 비율의 유효 조건과 생존시간을 구별하여 그래프로 출력하고 CSV로 저장해 줘.
    fig, axs=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    for ax,key,label in zip(axs.flat[:3],['v0','x0','eta'],['Post-rebound velocity (m/s)','Post-rebound position (m)','Theoretical stopping ratio']):
        for status, marker, lab in [('OK','o','No later collision/cap'),('other','x','Other valid state')]:
            rr=[r for r in rows if np.isfinite(r[key]) and ((r['status']=='OK') == (status=='OK'))]
            if rr: ax.scatter([r['angle_deg'] for r in rr],[r[key] for r in rr],marker=marker,label=lab)
        ax.set(xlabel='Belt angle (deg)',ylabel=label); ax.grid(alpha=.25)
        if ax.has_data(): ax.legend(fontsize=8)
    axs[1,0].axhline(1,ls='--',color='gray',label='eta = 1'); axs[1,0].legend(fontsize=8)
    ax=axs[1,1]
    valid=[r for r in rows if np.isfinite(r['eta'])]
    for key,label,censor in [('sphere_s','Sphere','sphere_censored'),('both_s','Both','both_censored')]:
        for c,mark in [(False,'o'),(True,'^')]:
            rr=[r for r in valid if r[censor]==c]
            if rr: ax.scatter([r['eta'] for r in rr],[r[key] for r in rr],marker=mark,label=label+(' (30 s censored)' if c else ''),alpha=.8)
    ax.axvline(1,ls='--',color='gray'); ax.set(xlabel='Theoretical stopping ratio',ylabel='Survival time (s)'); ax.grid(alpha=.25)
    if valid: ax.legend(fontsize=8)
    fig.suptitle(f'Collision ON | first confirmed rolling state | {len(valid)}/{len(rows)} valid eta')
    fig.savefig(root/'stopping_ratio_scan_v8.png',dpi=180)
    print(f'Valid eta: {len(valid)}/{len(rows)}')
    print('Saved stopping_ratio_scan_v8.csv and stopping_ratio_scan_v8.png')
    if not args.no_show: plt.show()
    plt.close(fig)

if __name__=='__main__': main()