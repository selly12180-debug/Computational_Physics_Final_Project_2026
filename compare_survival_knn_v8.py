import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.metrics import mean_squared_error
from optimize_survival_v8 import fit_models, load_data, save_csv


# AI 활용: GPT에 기존 시뮬레이션 CSV를 재사용하고 데이터의 범위를 검증하며,
# 두 물체의 생존시간 중 최솟값을 공동생존시간으로 정리하도록 요청함.
def read_snapshot(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    data = []
    for r in rows:
        angle, c, s = (float(r[k]) for k in ('angle_deg', 'can_s', 'sphere_s'))
        if not (0 <= angle <= 30 and 0 <= c <= 30 and 0 <= s <= 30):
            raise ValueError(f'Invalid simulation row: {r}')
        data.append((angle, c, s, min(c, s)))
    return np.array(sorted(data))


# AI 활용: 수업에서 다룬 KNN 분류를 연속적인 생존시간 예측을 위한 KNN 회귀로
# 확장하고, 이웃 수와 가중치 방식별로 LOOCV를 수행하여 MSE를 비교하도록 GPT에 요청함.
def fit_knn(X, y):
    scores = []
    for k in range(1, min(5, len(X)-1)+1):
        for weights in ('uniform', 'distance'):
            model = KNeighborsRegressor(n_neighbors=k, weights=weights)
            pred = cross_val_predict(model, X, y, cv=LeaveOneOut())
            scores.append((mean_squared_error(y, pred), k, weights))
    mse, k, weights = min(scores)
    model = KNeighborsRegressor(n_neighbors=k, weights=weights).fit(X, y)
    return model, mse, k, weights, scores


def main():
    # AI 활용: GPT에 CSV/JSON 입력 선택 및 실행 옵션을 구현하고,
    # 기존 시뮬레이션 데이터의 누락과 중복 여부를 확인하도록 요청함.
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--folder', type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument('--source', choices=['csv', 'json'], default='csv')
    ap.add_argument('--no-show', action='store_true')
    args = ap.parse_args()
    folder = args.folder.resolve()
    if args.source == 'csv':
        path = folder / 'optimization_sphere_min_data.csv'
        if not path.exists():
            ap.error(f'Missing {path.name}. Use the original optimizer data CSV, or --source json (only matching dt=0.00075 files).')
        data = read_snapshot(path)
        print(f'Source: {path.name} (assumed original dt=0.00075 snapshot; CSV does not store dt)')
    else:
        rows = load_data(folder, 'sphere', 'min')
        data = np.array([[r[k] for k in ('angle_deg','can_s','sphere_s','joint_s')] for r in rows])
        print('Source: JSON; exact matching original parameters including dt=0.00075')
    if len(data) < 5:
        ap.error('At least five matching angles are needed.')
    X = data[:,0].reshape(-1,1)
    if len(np.unique(X)) != len(X):
        ap.error('Duplicate angles: check your input data.')
    print(f'Angles ({len(X)}): {X.ravel().tolist()}')
    if not all(np.any(np.isclose(X.ravel(), a)) for a in (0.5, 1.5)):
        print('WARNING: 0.5 or 1.5 deg missing; smaller-dt run may have overwritten original JSON or CSV was not complete.')
    print('Both models use the same data and LOOCV folds. Selected LOOCV errors are exploratory, not independent test errors.')
    # AI 활용: GPT에 0.05도 간격의 예측용 각도 배열을 구성하고,
    # 기존 표본에서 0.1도 이상 떨어진 새 후보를 구분하도록 요청함.
    grid = np.unique(np.r_[np.arange(X.min(), X.max()+1e-9, .05), X.ravel(), X.max()]).reshape(-1,1)
    # Suggest genuinely new points at least 0.1 deg from training data.
    new = np.min(np.abs(grid-X.T), axis=1) >= .1-1e-9
    # AI 활용: 수업에서 배운 다항회귀·Ridge·KNN을 동일한 데이터 및 LOOCV 조건에서
    # 세 가지 생존시간에 대해 비교하는 분석 구조를 GPT의 도움으로 구현함.
    fig, axes = plt.subplots(3,2,figsize=(12,10), constrained_layout=True)
    summaries, all_scores = [], []
    for i, label in enumerate(('Tuna can','Watermelon','Both survive')):
        y = data[:,i+1]
        poly, degree, alpha, pmse, baseline, pscores = fit_models(X,y,30.)
        knn, kmse, k, weights, kscores = fit_knn(X,y)
        observed = int(np.argmax(y))
        print(f'\n{label} | best simulated = {X[observed,0]:g} deg, {y[observed]:.4f} s')
        all_scores.extend(dict(objective=label,model='Polynomial/Ridge',parameters=f'd={d}, alpha={a:g}',loocv_mse=m) for m,d,a in pscores)
        all_scores.extend(dict(objective=label,model='KNN',parameters=f'k={n}, weights={w}',loocv_mse=m) for m,n,w in kscores)
        curves = []
        for name, model, param, mse in [('Polynomial/Ridge',poly,f'd={degree}, alpha={alpha:g}',pmse),('KNN',knn,f'k={k}, {weights}',kmse)]:
            # AI 활용: GPT에 예측값의 범위를 0~30초로 제한하고,
            # 최대 예측값과 동률인 각도 및 미탐색 후보 각도를 계산하도록 요청함.
            pred = np.clip(model.predict(grid),0,30)
            peak = int(np.argmax(pred))
            # Uniform KNN can have a flat maximum; report ties rather than asserting unique optimum.
            ties = np.isclose(pred,pred[peak],rtol=1e-8,atol=1e-9)
            new_index = int(np.argmax(np.where(new,pred,-np.inf))) if new.any() else None
            candidate = float(grid[new_index,0]) if new_index is not None else None
            # AI 활용: GPT에 모델별 오차와 관측·예측 최댓값, 새 후보를
            # 비교할 수 있도록 결과를 정리하는 코드를 작성하도록 요청함.
            summaries.append(dict(objective=label,model=name,parameters=param,loocv_mse=mse,loocv_rmse=np.sqrt(mse),measured_best_angle=float(X[observed,0]),measured_best_s=float(y[observed]),predicted_peak_angle=float(grid[peak,0]),predicted_peak_s=float(pred[peak]),peak_grid_ties=int(ties.sum()),new_candidate_angle=candidate,new_candidate_s=float(pred[new_index]) if new_index is not None else None))
            print(f'  {name}: {param}; MSE={mse:.4f} s^2, RMSE={np.sqrt(mse):.4f} s')
            print(f'    First predicted max = {grid[peak,0]:g} deg, {pred[peak]:.4f} s ({ties.sum()} tied grid points)')
            if candidate is not None:
                print(f'    New candidate = {candidate:g} deg, {pred[new_index]:.4f} s')
            curves.append((name,param,pred,peak))
        # AI 활용: GPT에 세 예측 대상의 전체 구간과 저각도 확대 구간을
        # 3행 2열의 비교 그래프로 구성하도록 요청함.
        for j, ax in enumerate(axes[i]):
            ax.scatter(X.ravel(),y,c='black',s=24,label='Simulation',zorder=4)
            for name,param,pred,peak in curves:
                line, = ax.plot(grid.ravel(),pred,label=f'{name}: {param}')
                ax.scatter(grid[peak,0],pred[peak],marker='*',s=110,color=line.get_color(),zorder=5)
            ax.set(title=label + (' | full range' if j==0 else ' | low-angle zoom'),xlabel='Belt angle (deg)',ylabel='Survival time (s)')
            ax.set_xlim(float(X.min()),float(X.max()) if j==0 else min(5.,float(X.max())))
            ax.set_ylim(bottom=0)
            ax.grid(alpha=.25)
            ax.legend(fontsize=8)
    fig.suptitle('Polynomial/Ridge vs KNN | Collision ON | common simulation data')
    # AI 활용: GPT에 모델별 요약 및 교차검증 결과와 비교 그래프를
    # CSV 및 PNG 파일로 자동 저장하도록 요청함.
    prefix=folder/'comparison_knn_v8'
    save_csv(prefix.with_name(prefix.name+'_summary.csv'),summaries)
    save_csv(prefix.with_name(prefix.name+'_cv.csv'),all_scores)
    fig.savefig(prefix.with_suffix('.png'),dpi=160)
    print('\nSaved comparison_knn_v8.png, comparison_knn_v8_summary.csv, comparison_knn_v8_cv.csv')
    if not args.no_show:
        plt.show()
    plt.close(fig)

if __name__=='__main__':
    main()
