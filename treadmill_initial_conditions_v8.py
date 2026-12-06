import math
import numpy as np

# 1. 기본 상수 및 물체 특성 --------------------------------------------
GRAVITY = 9.81  # m/s^2
GRAVITY_VECTOR = (0.0, 0.0, -GRAVITY)

# 연구자 판단: 수박과 참치캔의 질량·형상 차이를 비교하기 위해 각각 구체와 원통으로 근사함.
SPHERE_COUNT = 1
SPHERE_MASS = 6.0  # kg, 기존 가정값
# 950 kg/m^3은 구체의 크기를 정하기 위한 모델 가정값이며, 나무 밀도가 아님. (통계 평균 출처 미확인)
SPHERE_DENSITY_ASSUMED = 950.0
SPHERE_RADIUS = (3 * SPHERE_MASS / (4 * math.pi * SPHERE_DENSITY_ASSUMED)) ** (1/3)
SPHERE_INERTIA = (2/5) * SPHERE_MASS * SPHERE_RADIUS**2
SPHERE_INERTIA_DIAGONAL = (SPHERE_INERTIA,) * 3

# 연구자 수행: 참치캔 6개의 총질량 760 g, 지름 7.5 cm, 3개 적층 높이 8.6 cm를 직접 측정함.
# 이 측정치를 개당 질량 및 크기로 환산해 초기 조건에 반영함.
CYLINDER_COUNT = 1
# 원래 참치캔 6개 총질량, 지름, 3개 적층 높이를 실측한 값.
# 시뮬레이션 개수를 바꾸어도 개당 질량은 일정하게.
CYLINDER_MASS = 0.760 / 6
CYLINDER_RADIUS = 0.075 / 2
CYLINDER_HEIGHT = 0.086 / 3
CYLINDER_DENSITY = CYLINDER_MASS / (math.pi * CYLINDER_RADIUS**2 * CYLINDER_HEIGHT)
CYLINDER_INERTIA_PARALLEL = 0.5 * CYLINDER_MASS * CYLINDER_RADIUS**2
CYLINDER_INERTIA_PERPENDICULAR = CYLINDER_MASS / 12 * (3 * CYLINDER_RADIUS**2 + CYLINDER_HEIGHT**2)
# 원통의 자체 좌표계 z축이 대칭축. 전역 y축과 평행하게 눕힘
CYLINDER_INITIAL_AXIS = (0.0, 1.0, 0.0)
CYLINDER_INITIAL_INERTIA_DIAGONAL = (CYLINDER_INERTIA_PERPENDICULAR,
                                    CYLINDER_INERTIA_PARALLEL,
                                    CYLINDER_INERTIA_PERPENDICULAR)
# w,x,y,z 순서의 초기 쿼터니언: x축으로 -90도 회전.
SPHERE_INITIAL_QUAT = (1.0, 0.0, 0.0, 0.0)
CYLINDER_INITIAL_QUAT = (math.sqrt(0.5), -math.sqrt(0.5), 0.0, 0.0)
# 회전 이후 관성텐서는 물체의 방향에 따라 변환해야 한다.
# body-local inertia (원통의 대칭축 = local z)
CYLINDER_BODY_INERTIA_DIAGONAL = (CYLINDER_INERTIA_PERPENDICULAR,
                                 CYLINDER_INERTIA_PERPENDICULAR,
                                 CYLINDER_INERTIA_PARALLEL)

# 2. 외부 환경 --------------------------------------------------------
# 벨트는 공간적으로 고정된 유한 표면이며 표면만 +x로 이동한다.
BELT_START_X, BELT_END_X = -0.50, 2.00
BELT_LENGTH = BELT_END_X - BELT_START_X
BELT_WIDTH = 1.00
BELT_Y_MIN, BELT_Y_MAX = -BELT_WIDTH/2, BELT_WIDTH/2
BELT_THICKNESS = 0.08
BELT_SURFACE_Z = 0.0
BELT_SPEED_X = 0.0
BELT_ACCELERATION = 0.2682  # 벨트 가속도 [m/s^2]
BELT_MAX_SPEED = 6.0       # 최대 벨트 속력 [m/s]
BELT_INCLINE_DEG = 1.0
BELT_VELOCITY = (BELT_SPEED_X, 0.0, 0.0)
BELT_NORMAL = (0.0, 0.0, 1.0)
BELT_MATERIAL = 'rubber'

# 경사면: +x 방향 내리막, -x 방향 오르막. 고정된 표면.
RAMP_START_X, RAMP_END_X = -0.30, 0.0
RAMP_RUN = RAMP_END_X - RAMP_START_X
RAMP_ANGLE_DEG = 30.0
RAMP_ANGLE_RAD = math.radians(RAMP_ANGLE_DEG)
RAMP_LENGTH = RAMP_RUN / math.cos(RAMP_ANGLE_RAD)
RAMP_Y_OFFSET = 0.01
# 폭은 미확정이었으므로 0.96 m로 가정: 가이드 안쪽에 들어가도록 한다.
RAMP_WIDTH = 0.96
RAMP_Y_MIN = RAMP_Y_OFFSET - RAMP_WIDTH/2
RAMP_Y_MAX = RAMP_Y_OFFSET + RAMP_WIDTH/2
RAMP_Z_OFFSET = 0.004  # 벨트 표면보다 4 mm 높음
RAMP_THICKNESS = 0.003  # 법선 방향 두께, 표면 아래로 돌출
RAMP_NORMAL = (math.sin(RAMP_ANGLE_RAD), 0.0, math.cos(RAMP_ANGLE_RAD))
RAMP_TANGENT = (math.cos(RAMP_ANGLE_RAD), 0.0, -math.sin(RAMP_ANGLE_RAD))
RAMP_VELOCITY = (0.0, 0.0, 0.0)
RAMP_MATERIAL = 'wood'

# 연구자 판단: 원본 영상의 벨트 끝 경사면을 모델에 포함하고 경사각을 30도로 설정함.
# AI 요청 요약: 지정한 경사 방향과 끝점 높이를 반영해 경사면 높이를 x의 함수로 구현해 줘.
def ramp_surface_z(x):
    """경사면 상부 표면 높이. 실제 유효 범위는 RAMP_START_X ~ RAMP_END_X."""
    return BELT_SURFACE_Z + RAMP_Z_OFFSET - (x - RAMP_END_X) * math.tan(RAMP_ANGLE_RAD)

RAMP_START_Z = ramp_surface_z(RAMP_START_X)
RAMP_END_Z = ramp_surface_z(RAMP_END_X)

# 가이드 안쪽 면이 벨트 양쪽 경계와 일치하도록 외측에 설치한다.
GUIDE_COUNT = 2
GUIDE_HEIGHT = 0.15
GUIDE_THICKNESS = 0.03
GUIDE_X_MIN, GUIDE_X_MAX = BELT_START_X, BELT_END_X
GUIDE_INNER_Y = (BELT_Y_MIN, BELT_Y_MAX)
GUIDE_CENTER_Y = (BELT_Y_MIN - GUIDE_THICKNESS/2, BELT_Y_MAX + GUIDE_THICKNESS/2)
GUIDE_CENTER_Z = BELT_SURFACE_Z + GUIDE_HEIGHT/2
GUIDE_VELOCITY = (0.0, 0.0, 0.0)
GUIDE_MATERIAL = 'wood'

# 3. 접촉 물성 (마찰계수, 반발계수) -----------------------------------
# 연구자 판단: 실제 재료의 세부 특성보다 질량·형상에 집중하기 위해 접촉 물성을 통일한 근사 모델로 설정함.
# [1] OpenStax, University Physics Vol. 1, Sec. 6.2, Table 6.1.
# https://openstax.org/books/university-physics-volume-1/pages/6-2-friction
# Wood–wood: mu_static=0.5, mu_kinetic=0.3 (근사값).
# [2] Vicovaro & Burigana (2016), Atten Percept Psychophys 78, 618–635.
# https://doi.org/10.3758/s13414-015-1033-z
# p.621 Experiment 1A: 실제 나무 구끼리의 물리적 반발계수 e=0.66.
# 우리 모델에서는 구–원통, 경사면, 가이드에도 동일하게 적용한다고 가정.
# [3] Gierz et al. (2020), Applied Sciences 10(24), 9091, Figure 7(a), p.7.
# https://doi.org/10.3390/app10249091
# Rubber–wood DEM 입력값: mu_static=0.6, mu_dynamic=0.5, e=0.8.
# 이 값들은 실측값이 아니며 실제 재질 전체를 재현하지 않음
# 나무 기준의 접촉 물성만 공통 적용하고 질량·밀도는 별도로 지정
MU_STATIC_BELT, MU_KINETIC_BELT, RESTITUTION_BELT = 0.60, 0.50, 0.80
MU_STATIC_WOOD, MU_KINETIC_WOOD, RESTITUTION_WOOD = 0.50, 0.30, 0.66
MU_STATIC_RAMP, MU_KINETIC_RAMP, RESTITUTION_RAMP = MU_STATIC_WOOD, MU_KINETIC_WOOD, RESTITUTION_WOOD
MU_STATIC_GUIDE, MU_KINETIC_GUIDE, RESTITUTION_GUIDE = MU_STATIC_WOOD, MU_KINETIC_WOOD, RESTITUTION_WOOD
MU_STATIC_OBJECT, MU_KINETIC_OBJECT, RESTITUTION_OBJECT = MU_STATIC_WOOD, MU_KINETIC_WOOD, RESTITUTION_WOOD

# 쿨롱 마찰: |f_static| <= mu_static * N, |f_kinetic| = mu_kinetic * N.
# 반발계수: e = -v_rel_normal_after / v_rel_normal_before.
CONTACT_PARAMETERS = {}
for body in ('sphere', 'cylinder'):
    CONTACT_PARAMETERS[(body, 'belt')] = dict(mu_static=MU_STATIC_BELT, mu_kinetic=MU_KINETIC_BELT, restitution=RESTITUTION_BELT)
    CONTACT_PARAMETERS[(body, 'ramp')] = dict(mu_static=MU_STATIC_RAMP, mu_kinetic=MU_KINETIC_RAMP, restitution=RESTITUTION_RAMP)
    CONTACT_PARAMETERS[(body, 'guide')] = dict(mu_static=MU_STATIC_GUIDE, mu_kinetic=MU_KINETIC_GUIDE, restitution=RESTITUTION_GUIDE)
CONTACT_PARAMETERS[('sphere', 'cylinder')] = dict(mu_static=MU_STATIC_OBJECT, mu_kinetic=MU_KINETIC_OBJECT, restitution=RESTITUTION_OBJECT)

# 4. 모델 가정 --------------------------------------------------------
RIGID_BODY_ASSUMPTION = True
UNIFORM_DENSITY_ASSUMPTION = True
AIR_RESISTANCE = False
OBJECT_DEFORMATION = False
OBJECT_BREAKAGE = False
ROLLING_RESISTANCE = 0.0  # 변형으로 인한 추가 구름 저항을 무시
TORSIONAL_FRICTION = 0.0  # 추가 접촉 비틀림 저항도 기본 모델에서 제외 (가정)
CONSTANT_BELT_VELOCITY = False
ALLOW_VERTICAL_MOTION = True  # z=R은 초기 조건일 뿐, 영구 구속 아님
ALLOW_BOUNCING = True
ALLOW_3D_ROTATION = True

# 최종 실험의 axes는 구체로 설정되어 있으며 타원체 파라미터는 이전 검토의 흔적임.
# 5. 타원체 및 초기 조건 (기존 구는 비교군으로 보존)

# 장형 회전타원체 (Prolate spheroid)
# x축: 벨트 진행 방향
# y축: 장축 및 초기 회전축 방향
# z축: 벨트 수직 방향
# xz 단면은 원형, xy 단면은 타원형

ELLIPSOID_B = 0.135  # y축 장반경 [m]

# 기존 구와 같은 부피 및 질량 유지
# abc = R^3, a = c
ELLIPSOID_A = (SPHERE_RADIUS**3 / ELLIPSOID_B)**0.5
ELLIPSOID_C = ELLIPSOID_A

ELLIPSOID_AXES = (SPHERE_RADIUS,)*3

# 기존 구체 비교군
SPHERE_AXES = (SPHERE_RADIUS,)*3

# 최종 배치에서는 두 물체 모두 벨트 위에서 출발함.
# 초기 x축 중심 간격 [m]
LANE_SEPARATION = 0.30

# 초기 측면 속도 [m/s]
# 음수이면 원통 방향, 기본값은 정지
ELLIPSOID_INITIAL_VY = 0.0

# 연구자 판단: 관측시간을 30초로 설정하고 dt별 생존시간과 충돌 양상을 반복 비교함.
# 최종 분석에 사용한 dt는 0.00075초이며 전체 엔진의 수렴성을 입증한 것은 아님.
# 수치해석 조건
SIMULATION_DURATION = 30.
TIMESTEP = .00075
FALL_Z = -.20

# 연구자 판단: 참치캔은 유지하고 수박의 형상만 변경해 운동 차이를 비교하고자 함.
# AI 요청 요약: 질량과 부피를 유지하는 타원체의 주축 관성모멘트 계산 함수를 작성해 줘.
def inertia_diagonal(axes):
    a,b,c=axes
    return SPHERE_MASS/5*np.array([b*b+c*c,a*a+c*c,a*a+b*b])

# 연구 목적: 구체와 원통이 충돌할 때 회전 방향 및 관성텐서 변화도 고려할 필요가 있음.
# AI 활용: 자세 표현에 쿼터니언을 사용하는 방법은 AI 제안이며, 회전행렬 변환 구현을 요청함.
def rotation(q):
    w,x,y,z=np.asarray(q)/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
        [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
        [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

# 연구 목적: 형상이 다른 강체의 실제 표면 위치를 기준으로 접촉 여부를 판단하기 위함.
# AI 요청 요약: 회전된 타원체에서 지정한 방향으로 가장 돌출된 표면점을 구하는 함수를 구현해 줘.
# 구체적인 support point 계산식은 AI가 제안한 구현임.
def support_offset(axes,Q,n):
    # 방향 n으로 가장 돌출된 표면점. S=Q diag(a^2,b^2,c^2) Q^T.
    # r = S n / sqrt(n^T S n).
    u=Q.T@n; v=np.asarray(axes)**2*u
    return Q@v/math.sqrt(u@v)

# 연구자 판단: 구체(또는 타원체)와 유한 원통의 충돌 여부가 생존시간에 미치는 영향을 비교하고자 함.
# AI 요청 요약: 두 물체의 형상과 자세를 고려해 접촉 간격, 법선, 접촉점을 계산해 줘.
# AI가 투영 반복 계산을 제안함. 접촉 근방의 근사이며 정확한 유클리드 거리 계산은 아님.
def pair_metric(ep,axes,eq,cp,cr,ch,cq):
    # 원통 내부의 점 중 타원체 이차형식이 최소인 점을 구한다.
    # 원통의 로컬 좌표에서 원판 x 구간으로 투영하는 볼록 최적화.
    E=rotation(eq); C=rotation(cq); d=C.T@(ep-cp)
    A=(E/np.asarray(axes)**2)@E.T; H=C.T@A@C
    def project(x):
        x=x.copy(); r=math.hypot(x[0],x[1]); x[:2]*=min(1.,cr/max(r,1e-30)); x[2]=max(-ch/2,min(ch/2,x[2])); return x
    p=project(d); step=min(axes)**2
    for _ in range(40):
        new=project(p-step*(H@(p-d))); diff=new-p; p=new
        if diff@diff<1e-24: break
    pc=cp+C@p; v=A@(ep-pc); l=np.linalg.norm(v)
    if l<1e-12: # 깊은 관통 시 진단용 근사
        v=ep-cp; l=np.linalg.norm(v)
        if l<1e-12: v=np.array([1.,0.,0.]); l=1.
    n=v/l; pe=ep-support_offset(axes,E,n)
    # 접촉 근방 법선 간격 근사. 정확한 유클리드 거리는 아님.
    return float((pe-pc)@n),n,(pe+pc)/2

# def initial_positions(axes=ELLIPSOID_AXES,separation=LANE_SEPARATION):
#     n=np.array(RAMP_NORMAL); z=np.array(BELT_NORMAL); Q=np.eye(3)
#     ez=support_offset(axes,Q,z)[2]; en=n@support_offset(axes,Q,n)
#     ex=RAMP_END_X+(en-n[2]*(ez-RAMP_Z_OFFSET))/n[0]
#     cr=CYLINDER_RADIUS
#     cx=RAMP_END_X+RAMP_Z_OFFSET/math.tan(RAMP_ANGLE_RAD)+cr*math.tan(RAMP_ANGLE_RAD/2)
#     return np.array([ex,RAMP_Y_OFFSET+separation/2,ez]),np.array([cx,RAMP_Y_OFFSET-separation/2,cr])

# 연구자 판단: 충돌이 잘 발생하지 않는 기존 배치를 검토하고 수박이 앞에 있는 배치 A만 사용하기로 결정함.
# AI 요청 요약: 두 물체를 같은 y좌표에 두고 x방향으로 중심 간격을 유지하는 초기 배치를 구현해 줘.
def initial_positions(axes=ELLIPSOID_AXES, separation=LANE_SEPARATION):

    # 배치 A: 수박이 참치캔보다 +x 방향에 위치
    cx = 0.60
    ex = cx + separation

    # 두 객체의 y좌표는 동일
    y = RAMP_Y_OFFSET

    # 두 객체 모두 벨트 위에서 출발
    ez = BELT_SURFACE_Z + axes[2]
    cz = BELT_SURFACE_Z + CYLINDER_RADIUS

    ep = np.array([ex, y, ez])
    cp = np.array([cx, y, cz])

    return ep, cp


# def verify_geometry(axes=ELLIPSOID_AXES,separation=LANE_SEPARATION):
#     ep,cp=initial_positions(axes,separation); n=np.array(RAMP_NORMAL); z=np.array(BELT_NORMAL)
#     eb=ep-support_offset(axes,np.eye(3),z); er=ep-support_offset(axes,np.eye(3),n)
#     cb=cp-CYLINDER_RADIUS*z; cr=cp-CYLINDER_RADIUS*n
#     for bp,rp,yhalf in [(eb,er,0),(cb,cr,CYLINDER_HEIGHT/2)]:
#         assert abs(bp[2])<1e-9 and abs(rp[2]-ramp_surface_z(rp[0]))<1e-9
#         assert BELT_START_X<=bp[0]<=BELT_END_X and RAMP_START_X<=rp[0]<=RAMP_END_X
#         assert BELT_Y_MIN<=bp[1]-yhalf<=bp[1]+yhalf<=BELT_Y_MAX
#         assert RAMP_Y_MIN<=rp[1]-yhalf<=rp[1]+yhalf<=RAMP_Y_MAX
#     assert BELT_Y_MIN<=ep[1]-axes[1] and ep[1]+axes[1]<=BELT_Y_MAX
#     gap,_,_=pair_metric(ep,axes,SPHERE_INITIAL_QUAT,cp,CYLINDER_RADIUS,CYLINDER_HEIGHT,CYLINDER_INITIAL_QUAT)
#     if gap<=1e-9: raise ValueError(f'Initial overlap/contact: {gap:.6g} m. Increase separation.')
#     return gap

# 연구자 판단: 충돌 빈도를 높이기 위해 초기 배치를 수정했으므로 시작 시 겹침이나 벨트 밖 배치가 없는지 확인해야 함.
# AI 요청 요약: 변경된 초기 좌표에서 벨트 경계, 표면 접촉, 물체 간 초기 관통 여부를 검증해 줘.
def verify_geometry(axes=ELLIPSOID_AXES, separation=LANE_SEPARATION):

    ep, cp = initial_positions(axes, separation)

    # 두 객체가 벨트 위에 올바르게 놓였는지 검증
    for p, rx, ry, rz in [
        (ep, axes[0], axes[1], axes[2]),
        (cp, CYLINDER_RADIUS, CYLINDER_HEIGHT / 2,
         CYLINDER_RADIUS)
    ]:
        # 초기 배치가 경사면과 겹치지 않는지 확인
        assert RAMP_END_X <= p[0] - rx

        # 벨트 경계 확인
        assert BELT_START_X <= p[0] - rx
        assert p[0] + rx <= BELT_END_X
        assert BELT_Y_MIN <= p[1] - ry
        assert p[1] + ry <= BELT_Y_MAX

        # 벨트 표면에 접촉하는지 확인
        assert abs(p[2] - rz - BELT_SURFACE_Z) < 1e-9

    # 두 객체 사이 초기 표면 간격 계산
    gap, _, _ = pair_metric(
        ep, axes, SPHERE_INITIAL_QUAT,
        cp, CYLINDER_RADIUS, CYLINDER_HEIGHT,
        CYLINDER_INITIAL_QUAT
    )

    # 초기 관통 및 접촉 방지
    if gap <= 1e-9:
        raise ValueError(
            f'Initial overlap/contact: {gap:.6g} m.'
            ' Increase separation.'
        )

    return gap


if __name__=='__main__':
    print('Initial geometry: OK; gap [mm]:',1000*verify_geometry())
    print('Ellipsoid axes [m]:',ELLIPSOID_AXES)
    print('Inertia [kg m^2]:',inertia_diagonal(ELLIPSOID_AXES))
    print('Initial positions:',initial_positions())