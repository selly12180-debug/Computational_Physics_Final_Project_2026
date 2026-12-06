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

def close(a, b):
    try:
        return math.isclose(float(a), b, rel_tol=1e-8, abs_tol=1e-9)
    except (TypeError, ValueError):
        return False


def observed_time(value):
    # None means the body survived the entire observation window.
    if value is None:
        return DURATION
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= DURATION + DT:
        raise ValueError(f'Invalid fall time: {value}')
    return min(value, DURATION)


# 연구자 판단: 두 물체가 모두 살아남는 시간을 최대화하기 위해 공동 생존시간을 min(T_sphere, T_can)으로 설정함.
# AI 요청 요약: 동일 조건의 충돌 ON 결과를 읽어 각 물체 및 공동 생존시간을 학습 데이터로 만들어 줘.
# sum 옵션은 대안이며 최종 공동 생존시간 분석은 min을 사용함.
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
    return make_pipeline(PolynomialFeatures(degree=degree, include_bias=False),
                         StandardScaler(), reg)


# 수업에서 학습한 다항회귀·Ridge 회귀를 사용함(model_for).
# 연구자 판단: 수업에서 배운 다항회귀와 Ridge를 사용해 경사각에 따른 생존시간을 예측하고자 함.
# AI 요청 요약: 적은 표본에서 다항식 차수와 alpha 후보를 비교하고 선형회귀 기준 성능도 계산해 줘.
# Leave-one-out 교차검증 및 후보 범위는 AI가 제안한 구현이며 독립 최종 검증은 아님.
def fit_models(X, y, upper):
    # 초기 소규모 각도 데이터에 대해 모델 복잡도를 제한함. LOOCV is for model selection,
    # not an independent final test of the selected model.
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


def save_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# 연구 목적: 회귀 예측값만으로 최적화 성공을 판단하지 않고 후보 각도의 실제 시뮬레이션 결과를 확인하기 위함.
# AI 요청 요약: 예측 후보를 같은 실험 조건으로 재실행할 수 있는 명령을 출력해 줘.
def command(angle, shape, dt=DT):
    return (f'python dynamics_v8.py --shape {shape} --angle {angle:.8g} '
            f'--dt {dt:g} --separation {SEPARATION:g} --duration {DURATION:g} '
            '--vy 0 --no-show')


def main():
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
    # 연구자 판단: 경사각을 독립변수로 두고 두 물체의 공동 생존시간을 최대화하는 각도를 탐색함.
    # AI 요청 요약: 관측 범위 안에서 회귀 예측의 최대 후보와 아직 시험하지 않은 후보를 찾아 줘.
    # Search inside the sampled domain; do not extrapolate.
    low, high = X.min(), X.max()
    grid = np.unique(np.r_[np.arange(low, high + 1e-9, .05), X.ravel(), high])
    grid = grid.reshape(-1, 1)
    targets = [('can_s', 'Tuna can', DURATION),
               ('sphere_s', 'Watermelon', DURATION),
               ('joint_s', 'Both survive' if args.joint == 'min' else 'Sum of lifetimes',
                DURATION if args.joint == 'min' else 2*DURATION)]
    # 연구 목적: 한 물체의 생존시간 증가와 두 물체의 공동 생존시간 증가를 구별해 평가하기 위함.
    # AI 요청 요약: 개별 및 공동 생존시간에 대해 관측 최대값과 예측 최대값을 표와 그래프로 정리해 줘.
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
        pred = np.clip(raw, 0, upper)
        best = int(np.argmax(pred))
        observed = int(np.argmax(y))
        # A new point near the predicted maximum is useful even if the maximum
        # itself coincides with an existing training angle.
        new = np.array([not np.any(np.isclose(a, X.ravel(), atol=1e-8, rtol=0))
                        for a in grid.ravel()])
        untested = int(np.argmax(np.where(new, pred, -np.inf))) if new.any() else best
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
        ax.scatter(grid[best,0], pred[best], marker='*', s=140, label='Predicted maximum')
        ax.set(title=label, xlabel='Belt angle (deg)', ylabel='Survival time (s)',
               xlim=(low, high), ylim=(0, max(1., y.max(), pred.max())*1.12))
        ax.grid(alpha=.25)
        ax.legend()
    fig.suptitle('Survival optimization | Collision ON | layout A (assumed)')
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