import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error

DT = 0.00075
DURATION = 30.0
SEPARATION = 0.30
BELT_MAX = 6.0
BELT_ACCEL = 0.2682


# AI 활용: GPT에 시뮬레이션 조건의 실수값을 허용오차 내에서 비교하도록 요청함.
def close(a, b):
    try:
        return math.isclose(float(a), b, rel_tol=1e-8, abs_tol=1e-9)
    except (TypeError, ValueError):
        return False


# AI 활용: GPT에 30초 관측 상한과 탈락하지 않은 물체의 생존시간 처리,
# 비정상적인 탈락시간 검사를 구현하도록 요청함.
def observed_time(value):
    # None means the body survived the entire observation window.
    if value is None:
        return DURATION
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= DURATION + DT:
        raise ValueError(f'Invalid fall time: {value}')
    return min(value, DURATION)


# AI 활용: GPT에 JSON 결과 중 충돌 ON 및 동일한 시뮬레이션 조건의 데이터만
# 선별하고, 개별·공동생존시간 계산 및 중복 각도 검사를 자동화하도록 요청함.
def load_data(folder, shape, joint):
    records = {}
    for path in sorted(folder.glob('v8_*_on.json')):
        d = json.loads(path.read_text(encoding='utf-8'))
        fixed = dict(dt=DT, duration=DURATION, separation=SEPARATION,
                     vy=0., belt_max=BELT_MAX, belt_accel=BELT_ACCEL)
        if (d.get('collision_on') is not True or d.get('shape') != shape
                or not all(close(d.get(k), v) for k, v in fixed.items())):
            continue
        angle = float(d['angle_deg'])
        if not 0 <= angle <= 30:
            continue
        s, c = observed_time(d['fall_s']), observed_time(d['fall_c'])
        j = min(s, c) if joint == 'min' else s + c
        row = dict(angle_deg=angle, can_s=c, sphere_s=s, joint_s=j,
                   can_censored=d['fall_c'] is None,
                   sphere_censored=d['fall_s'] is None,
                   pair_events=d.get('pair_events'), source=path.name)
        if angle in records:
            raise ValueError(f'Duplicate angle {angle}: check result files.')
        records[angle] = row
    return [records[a] for a in sorted(records)]


def model_for(degree, alpha):
    # Transformations are fitted inside each CV training fold (no leakage).
    reg = LinearRegression() if alpha == 0 else Ridge(alpha=alpha)
    # AI 활용: 수업에서 다룬 다항회귀와 Ridge의 전처리 및 학습을 하나의
    # 파이프라인으로 구성하여 교차검증 중 데이터 누출을 방지하도록 GPT에 요청함.
    return make_pipeline(PolynomialFeatures(degree=degree, include_bias=False),
                         StandardScaler(), reg)


def fit_models(X, y, upper):
    # With seven angles, keep complexity low. LOOCV is for model selection,
    # not an independent final test of the selected model.
    # AI 활용: GPT에 LOOCV를 이용해 다항식 차수와 정규화 계수의 조합을
    # 자동으로 비교하고, 최소 MSE 모델 및 선형회귀 기준 오차를 구하도록 요청함.
    candidates = []
    for degree in range(1, min(5, len(X)-2)+1):
        for alpha in [0., .001, .01, .1, 1., 10.]:
            model = model_for(degree, alpha)
            pred = cross_val_predict(model, X, y, cv=LeaveOneOut())
            mse = mean_squared_error(y, pred)
            candidates.append((mse, degree, alpha))
    mse, degree, alpha = min(candidates)
    model = model_for(degree, alpha).fit(X, y)
    baseline = cross_val_predict(model_for(1, 0.), X, y, cv=LeaveOneOut())
    baseline_mse = mean_squared_error(y, baseline)
    return model, degree, alpha, mse, baseline_mse, candidates


# AI 활용: GPT에 프로젝트의 시뮬레이션 및 모델 비교 결과를 CSV로
# 자동 저장하는 함수를 구현하도록 요청함.
def save_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# AI 활용: GPT에 예측된 후보 각도를 시뮬레이션으로 검증할 수 있도록
# 기존 dynamics_v8.py의 실행 명령을 자동 생성하도록 요청함.
def command(angle, shape, dt=DT):
    return (f'python dynamics_v8.py --shape {shape} --angle {angle:.8g} '
            f'--dt {dt:g} --separation {SEPARATION:g} --duration {DURATION:g} '
            '--vy 0 --no-show')


def main():
    # AI 활용: GPT에 데이터 폴더, 물체 모양, 공동생존시간 정의 등을
    # 명령행에서 선택하고 입력 데이터의 개수를 검사하도록 요청함.
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--folder', type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument('--shape', choices=['sphere', 'ellipsoid'], default='sphere')
    ap.add_argument('--joint', choices=['min', 'sum'], default='min',
                    help='min = time both survive; sum = total individual times')
    ap.add_argument('--no-show', action='store_true')
    args = ap.parse_args()
    folder = args.folder.resolve()
    rows = load_data(folder, args.shape, args.joint)
    if len(rows) < 5:
        ap.error(f'Only {len(rows)} matching Collision ON results. Need at least 5. '
                 'Check --folder, --shape and simulation parameters.')
    X = np.array([r['angle_deg'] for r in rows]).reshape(-1, 1)
    # AI 활용: GPT에 관측된 각도 범위 내에서 0.05도 간격의 예측 격자를
    # 생성하고 개별 및 공동생존시간을 공통 구조로 분석하도록 요청함.
    # Search inside the sampled domain; do not extrapolate.
    low, high = X.min(), X.max()
    grid = np.unique(np.r_[np.arange(low, high + 1e-9, .05), X.ravel(), high])
    grid = grid.reshape(-1, 1)
    targets = [('can_s', 'Tuna can', DURATION),
               ('sphere_s', 'Watermelon', DURATION),
               ('joint_s', 'Both survive' if args.joint == 'min' else 'Sum of lifetimes',
                DURATION if args.joint == 'min' else 2*DURATION)]
    summaries, scores = [], []
    fig, axs = plt.subplots(3, 1, figsize=(8, 10), constrained_layout=True)
    print(f'Angles: {X.ravel().tolist()} | joint={args.joint}')
    print('Only Collision ON results are used; collision need not actually occur.')
    print('Confirm all result files came from layout A; JSON does not record initial positions.')
    if len(rows) < 15:
        print('WARNING: sparse training data; predicted maxima are exploratory candidates only.')
    for ax, (key, label, upper) in zip(axs, targets):
        y = np.array([r[key] for r in rows])
        model, degree, alpha, mse, baseline, candidates = fit_models(X, y, upper)
        raw = model.predict(grid)
        # AI 활용: GPT에 예측시간을 관측 범위로 제한하고, 관측 최댓값과
        # 예측 최댓값 및 아직 시험하지 않은 후보 각도를 추출하도록 요청함.
        pred = np.clip(raw, 0, upper)
        best = int(np.argmax(pred))
        observed = int(np.argmax(y))
        # A new point near the predicted maximum is useful even if the maximum
        # itself coincides with an existing training angle.
        new = np.array([not np.any(np.isclose(a, X.ravel(), atol=1e-8, rtol=0))
                        for a in grid.ravel()])
        untested = int(np.argmax(np.where(new, pred, -np.inf))) if new.any() else best
        # AI 활용: GPT에 모델별 오차와 관측·예측 최적 각도를 정리하고
        # 후속 시뮬레이션 실행 명령을 함께 출력하도록 요청함.
        summary = dict(objective=key, degree=degree, alpha=alpha,
                       loocv_mse=mse, linear_loocv_mse=baseline,
                       measured_best_angle=float(X[observed, 0]),
                       measured_best_s=float(y[observed]),
                       predicted_angle=float(grid[best, 0]),
                       predicted_s=float(pred[best]),
                       untested_candidate_angle=float(grid[untested, 0]),
                       untested_candidate_s=float(pred[untested]))
        summaries.append(summary)
        scores.extend(dict(objective=key, degree=d, alpha=a, loocv_mse=e)
                      for e, d, a in candidates)
        print(f'\n{label}: degree={degree}, alpha={alpha:g}, LOOCV MSE={mse:.5g} s^2 '
              f'(linear baseline={baseline:.5g})')
        print(f'  Best measured: {X[observed,0]:.3f} deg, {y[observed]:.4f} s')
        print(f'  Predicted grid maximum: {grid[best,0]:.3f} deg, {pred[best]:.4f} s')
        print('  Validate predicted optimum: ' + command(grid[best,0], args.shape))
        print('  Try new candidate: ' + command(grid[untested,0], args.shape))
        ax.scatter(X.ravel(), y, label='Simulation data', zorder=3)
        ax.plot(grid.ravel(), pred, label=f'Polynomial d={degree}, alpha={alpha:g}')
        # AI 활용: GPT에 예측 최댓값을 별표로 표시하도록 요청함.
        ax.scatter(grid[best,0], pred[best], marker='*', s=140, label='Predicted maximum')
        ax.set(title=label, xlabel='Belt angle (deg)', ylabel='Survival time (s)',
               xlim=(low, high), ylim=(0, max(1., y.max(), pred.max())*1.12))
        ax.grid(alpha=.25)
        ax.legend()
    fig.suptitle('Survival optimization | Collision ON | layout A (assumed)')
    # AI 활용: GPT에 분석 대상별 파일명을 구성하고 데이터, 오차,
    # 최적화 결과 및 그래프를 자동 저장하도록 요청함.
    prefix = folder / f'optimization_{args.shape}_{args.joint}'
    save_csv(prefix.with_name(prefix.name+'_data.csv'), rows)
    save_csv(prefix.with_name(prefix.name+'_summary.csv'), summaries)
    save_csv(prefix.with_name(prefix.name+'_cv.csv'), scores)
    fig.savefig(prefix.with_suffix('.png'), dpi=160)
    print(f'\nSaved optimization results in {folder}')
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == '__main__':
    main()
