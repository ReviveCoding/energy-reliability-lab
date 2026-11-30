"""Build the unified Korean report, defaults and verification without previews."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import sys
sys.dont_write_bytecode = True
import json
import re
import platform
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
import sklearn

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / 'v12'
NAMES = json.loads((HERE / 'PROJECT_NAMES.json').read_text())['names']


def load(path):
    return json.loads(path.read_text())


def table(frame):
    def cell(value):
        if isinstance(value, float):
            return f'{value:.9g}'
        return str(value).replace('|', '/')
    lines = ['| ' + ' | '.join(frame.columns) + ' |', '| ' + ' | '.join('---' for _ in frame.columns) + ' |']
    lines.extend('| ' + ' | '.join(cell(x) for x in row) + ' |' for row in frame.itertuples(index=False, name=None))
    return '\n'.join(lines)


def build_verification():
    provenance = load(HERE / 'integration/PROVENANCE_VERIFICATION.json')
    statistics = load(HERE / 'integration/INDEPENDENT_STATISTICS.json')
    project_checks = {name: load(HERE / folder / 'VERIFICATION.json') for folder, name in NAMES.items()}
    project_status = {}
    for name, check in project_checks.items():
        if name == NAMES['signal']:
            # This verifier records the number of completed assertions, not a boolean.
            count = check['passed']
            assert type(count) is int and count > 0 and count == len(check['checks'])
            project_status[name] = True
        else:
            project_status[name] = check['passed'] if 'passed' in check else check['all_passed']
    assert provenance['passed'] and statistics['passed'] and all(flag is True for flag in project_status.values())
    extra = {}
    for relative in ['signal/INDEPENDENT_REVIEW.json', 'deviceguard/review/INDEPENDENT_REVIEW.json',
                     'physical/CROSS_REVIEW_TWIN.json', 'deviceguard/REPLAY_VERIFICATION.json',
                     'integration/REPORT_REVIEW.json']:
        path = HERE / relative
        assert path.is_file(), relative
        extra[relative] = load(path)
    result = dict(status='complete', passed=True, all_prespecified_statistics_recomputed=True,
        prespecified_comparisons=46, source_defined_primary_comparisons=36,
        signal_preregistered_stress_comparisons=10, final_seed_count_per_project=16,
        provenance=provenance, independent_statistics=statistics, project_verification=project_checks,
        additional_reviews_and_replay=extra,
        scientific_source_and_policy_choices_locked_before_final=True,
        fitting_and_online_updates_respect_declared_information_boundaries=True,
        declared_online_updates_use_only_matured_labels=True, final_results_used_for_retuning=False,
        production_deployment=False, cpu_only=True, threads_per_process=1,
        environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                         pandas=pd.__version__, scikit_learn=sklearn.__version__),
        generated_file_preview=False,
        interpretation_limits=['External household targets reused, not new-household evidence',
            'Holm families corrected separately, not all46 as one global family',
            'Physical fixed-menu MSE certificate does not guarantee continuous-domain MAE or hardware safety',
            'Device complete metadata predeclared known; raw MSE monitoring has no formal risk certificate',
            'Signal J excludes historical and offline development labels; baseline offline training budget is not matched',
            'Twin gate has no formal coverage or regret guarantee and starts after a long initial direct-only period'])
    (HERE / 'INTEGRATED_VERIFICATION.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    return result


def build_defaults():
    device = load(HERE / 'deviceguard/results/SUMMARY.json')
    market = load(HERE / 'market/DECISION.json')
    signal = load(HERE / 'signal/KEY_FINDINGS.json')
    physical = load(HERE / 'physical/DECISION.json')
    twin = load(HERE / 'twinresolve/results/decision.json')
    result = dict(version='v12', scope='Research method registry only; no external deployment',
        lineage=load(HERE / 'PROJECT_NAMES.json')['lineage'],
        projects={
            NAMES['deviceguard']: dict(new_candidate=device['candidate'], promote=device['promotion_pass'],
                default=device['retained_default'], evidence='deviceguard/results/SUMMARY.json'),
            NAMES['market']: dict(new_candidate='selected_policy', promote=market['promote'],
                default='selected_policy' if market['promote'] else 'v11_input', evidence='market/DECISION.json'),
            NAMES['signal']: dict(new_candidate='v12', promote=signal['default_replacement_passed'],
                default='v12' if signal['default_replacement_passed'] else 'frozen_v10',
                delay_specific_findings_retained=True, evidence='signal/KEY_FINDINGS.json'),
            NAMES['physical']: dict(iid=physical['iid'], correlated=physical['correlated'],
                default_requires_stated_Gaussian_audit_contract=True, evidence='physical/DECISION.json'),
            NAMES['twinresolve']: dict(new_candidate=twin['selected'], promote=twin['promote_all_tracks'],
                default=twin['retained_default'], evidence='twinresolve/results/decision.json')})
    (HERE / 'RESEARCH_DEFAULTS.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    return result


def build_report(comp, verification, defaults):
    cfg = load(HERE / 'deviceguard/protocol.json')['v12']
    device_selected = cfg['selected_candidate']
    def row(folder, candidate, reference, scope=None, delay=None):
        g = comp[(comp.project == NAMES[folder]) & (comp.candidate == candidate) & (comp.reference == reference)]
        if scope is not None:
            g = g[g.scope == scope]
        if delay is not None:
            g = g[g.delay == delay]
        assert len(g) == 1, (folder, candidate, reference, scope, delay)
        return g.iloc[0]
    selections = [
        ('deviceguard', device_selected, 'audit_gate_mean', '5conditions', None, 'heterogeneous/.5/.02의 J'),
        ('market', 'selected_policy', 'v11_input', None, None, '재사용 household MAE,kW'),
        ('signal', 'v12', 'frozen_v10', None, 0, '지연0의 J'),
        ('signal', 'v12', 'frozen_v10', None, 96, '지연96의 J'),
        ('physical', 'selected_iid', 'target108_joint', None, None, 'IID,동일144pair MAE,kWh'),
        ('physical', 'selected_corr', 'target72_block6', None, None, '상관Gaussian,동일144pair MAE,kWh'),
        ('twinresolve', load(HERE / 'twinresolve/selected_parameters.json')['selected_method'], 'latent_direct', 'controlled', None, 'controlled interval score'),
        ('twinresolve', load(HERE / 'twinresolve/selected_parameters.json')['selected_method'], 'latent_direct', 'external', None, '재사용 household interval score'),
    ]
    overview = []
    for folder, a, b, scope, delay, label in selections:
        r = row(folder, a, b, scope, delay)
        overview.append({'프로젝트': NAMES[folder], '평가범위': label, '후보평균': r.candidate_mean,
                         '기준평균': r.reference_mean, '변화%': r.relative_change_percent,
                         'Holm p': r.p_t_holm, '개선seed': f'{int(r.wins)}/16'})
    ds = load(HERE / 'deviceguard/results/SUMMARY.json')
    dv = row('deviceguard', device_selected, 'conditional_adaptive_monitor', '5conditions')
    mv = row('market', 'residual_endpoint', 'direct_endpoint')
    sv = row('signal', 'v12', 'v11_combined', delay=96)
    sx = row('signal', 'v12', 'fixed_certified', delay=96)
    vt = verification['project_verification']
    primary_table = table(pd.DataFrame(overview))
    common = f'''# 다섯 ENERGY 프로젝트 v12 개선 구현·실험·검증 보고서

작성일: 2026-11-27, America/New_York 기준.

## 1. 완료한 범위와 결론

DeviceGuard-Sense, MarketForge-QTR-Energy, SignalForge-QX-Acquire, PhysicalTwin-Audit, TwinResolve-Interval의 개선안을 구현하고 개발 선택, 새 seed 최종 실험, 비용·정보 시점 검사와 독립 재현을 완료했다. v1–v11의 기존 파일2625개는 보존했다. 원자료 누락과 설명 오류는 원본을 고치지 않고 v12의 정정본과 최초 기록을 함께 남겼다.

사전 기준에 따라 연구 기본값을 바꿀 수 있는 것은 PhysicalTwin-Audit의 두 Gaussian 감사 조건이다. 다른 네 프로젝트는 새 부품과 개선된 진단을 보존하되 기존 기본값을 유지한다. 이는 네 프로젝트에 아무 성과가 없다는 뜻이 아니다. Market에서는 잔차 표현의 효과를 같은 입력·추가모형 예산에서 분리했고, Signal에서는 큰 지연에서 구매 낭비를 줄였다. Device는 누락된 null 조건과 기존 거절을 뒤집는 실패를 바로잡았고, Twin은 보정으로 생기던 외부 손해를 크게 줄였다. 전체 교체를 위한 기준까지 통과했는가는 별도의 판단이다.

{primary_table}

음수 변화가 개선이다. 표의 p는 각 사전 family 내부의 paired t Holm 보정이며, 개선 seed는 엄격히 음수인 seed 차이의 개수다. 표본은 조건·시나리오를 먼저 평균한16개 seed다. 서로 다른 단위와 문제의 변화율을 합쳐 총 성능 개선율을 만들지 않는다. 표와 판정의 직접 근거는 PRIMARY_COMPARISONS.csv, RESEARCH_DEFAULTS.json 및 프로젝트별 results다.

본 작업은 독립 ENERGY 연구 코드의 확장이다. 기존 금융·ETF·ACN 원 저장소를 직접 수정했다는 계보 주장은 하지 않는다. 새 이름은 이전에 합의한 이름을 유지했다. 실제 센서·시장 운영 API·배터리 장비에 배포하거나 외부 메시지를 전송하지 않았다.

## 2. DeviceGuard-Sense: 거절 보존과 쓸 수 있는 감시 시점

기존의 sensitivity ranking과 예측 updater, 유료 audit와 강한 v10 gate를 유지했다. 새 조건부 이득은 기존 deployment 승인을 더 좁힐 수 있게 만들었으며, 기존 state 거절 또는 base score≤price인 deployment 행동을 되살리지 못한다. anchor_static, anchor_monitor, anchor_monitor_horizon 세 후보만 개발·선택 단계에서 비교했고 최종16seed를 본 뒤 후보를 추가하지 않았다.

여기서 monitor는 별도의 정보 구매다. 승인된 state의 case 중에는 deployment 가격 기준을 넘지 못하더라도 monitor로 살 수 있는 것이 있다. 모든 monitor 구매까지 기존 deployment 가격 거부에 막힌다는 설명은 정확하지 않다. horizon 필터도 마지막 잠재 eligible 결정 전에 label이 성숙할 수 있는지를 보장할 뿐, 그 label이 실제로 성능을 높이거나 업데이트를 바꾼다는 보장은 아니다. 이 표현의 최초 문구와 정정은 통합 ERRATA에 보존했다.

최종 후보는 {device_selected}다. 주요 J는 {ds['selected_macro_J']:.9f}, v10 gate는 {ds['v10_macro_J']:.9f}, v11은 {ds['v11_macro_J']:.9f}다. v11 대비 변화는 {dv.relative_change_percent:.6f}%다. 새 후보의 기본값 승격은 {ds['promotion_pass']}이며, 기존 {ds['retained_default']}를 유지한다. 상세한 안정 조건·shift별 손해와 비용 분해는 부록에서 확인한다. 강한 v10 대비 .5% 평균 개선과 Holm, 안정 조건1% 손해 제한, 세 shift에서 no-query 대비 .5% 손해 제한을 함께 요구했기 때문에 약한 대조 하나의 유의성으로 승격하지 않았다.

별도의 데이터 정정도 완료했다. pandas 기본 parsing이 문자 null을 결측값으로 처리해 과거 groupby와 CV에서 빠졌던 문제다. v11 원자료7680행 중 null2560행은 원래 존재했다. 정정 aggregate는320→480셀, 과거 CV는480→720행이다. 공통 CV480행과 heterogeneous primary640행은 유지된다. 과거의 최선 설정도 바뀌지 않았으나, 이 사후 정정으로 v11 선택을 소급 교체하지 않았다. v12의 설정은 새 개발·선택 seed로 결정했다. pandas의 결측값 처리 옵션은 [공식 문서](https://pandas.pydata.org/pandas-docs/version/2.2/reference/api/pandas.read_csv.html)와 대조했다.

이번 전체 grid는16×5조건×3response×2예산×2가격×7정책=6720행, 집계420셀이다. 모든 가격·예산에서 monitor 원시 구매를 기록했다. 총비용은 upfront audit, deployment, 추가 monitor query, monitor label을 합치며 중복 query는 한 번만 청구한다. 전체 batch metadata 선공개, synthetic feature 계약, 초기 대기 기회비용과 과거 자료 획득비가 J 밖이라는 한계는 그대로다. 운영 전력계의 완전한 streaming 예측이나 end-to-end DP를 입증한 결과는 아니다.

## 3. MarketForge-QTR-Energy: 잔차 표현과 데이터 배치의 효과 분리

기존 neural bank와 full gate를 유지하고, v11에서 효과가 작았던 입력별 router를 새 후보에서 제거했다. 확보된 router-fit 구간을 잔차 fit에 합치되 최종 shrinkage gate 구간은 별도로 남겼다. 과거의 early legacy 예측기는 동결한다. 원래 full legacy의51200 neural update도 줄이지 않았다.

공정한 대조를 위해 원 target을 직접 학습하는 HGB를 추가했다. 잔차 HGB와 같은 입력 feature19개, 같은 upstream 정보, 같은 fit 행, 같은 가중치와 추가 HGB64회·leaf3 예산을 받는다. 의도한 차이는 target의 offset 표현이다. 추가 모형을 하나의 좁은 계산 예산에서 비교한 것이며, 모든 튜닝된 direct 모형보다 우월하다는 주장은 아니다.

이 matched 비교에서 residual endpoint가 direct endpoint보다 {abs(mv.relative_change_percent):.6f}% 낮은 MAE를 보였고16/16seed가 개선됐다. .5% 실용 상한과 Holm 기준도 통과했다. 따라서 이전의 ‘router가 좋아서 개선됐다’는 설명보다 잔차 표현이 제한된 추가모형 예산에 잘 맞는다는 설명을 더 구체적으로 지지한다.

확장한 raw residual endpoint는 v11 endpoint보다 .458637% 좋아졌지만, 개발에서 선택한 recent guard는 그 endpoint보다 .283068% 나빴다. 최종 selected 전체 후보의 v11_input 대비 개선은 .285906%로 통계적 차이는 있어도 .5% 실용 기준을 넘지 못했다. 최종 결과를 보고 raw endpoint로 사후 교체하지 않았다. 연구 기본값은 v11_input이다.

개발의 Tetouan3zone에서는 선택 후보 평균이 full legacy보다4.203586% 나빴고 최악 zone-state 손해도18.336307%였다. 이를 최종 household의 개선으로 지우지 않는다. 데이터 배치와 gate가 특정 자료에 얼마나 의존하는지 보여주는 실패다. HouseHold2009/2010은 같은 한 가구의 재사용 target이므로 새16학습 seed가16개 가구의 검증이 되지 않는다. 자체 원자료와 [HGB 공식 문서](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html), [MoLE 원 논문](https://proceedings.mlr.press/v238/ni24a.html)을 구분해 해석했다.

## 4. SignalForge-QX-Acquire: 완결된 구매 정책의 가치를 학습

인증된 현재 모델을 먼저 서비스하는 기능과 기존8후보×5prefix의 인증 할당은 보존했다. 새 제어기는 한 번의 구매 이익 대신 horizon 전체의 서비스 손실과 모든 label 비용을 target으로 삼는다. n0에서 기존 anchor, 중단, 바로128, 바로512,32개 관측 후 제한된 후속 선택을 비교한다. n32 이후의 작은 정책 집합도 별도로 학습한다.

재사용96개 학습 seed를 내부 후속가치48개와 외부 정책가치48개로 나누고, 새 calibration32개도16개씩 나눴다. 후속 정책을 학습한 자료에서 그 정책의 외부 성능까지 자기평가하는 편향을 줄이는 구조다. 별도 selection16개에서 delay별 κ를0/0/.1로 선택했고 final16개는 건드리지 않았다. Runtime에는 시나리오 명칭·잠재 true risk·미래 label을 입력하지 않는다.

지연0에서는 frozen-v10 대비 J 감소 .003619가 유의하지 않아 기본 교체에 실패했다. 지연96에서는 v11 대비 J가 {sv.difference:.9f} 낮고, frozen-v10 대비 .027420 낮아졌다. Fixed-certified와는 terminal risk와 기다림 손실이 같은데 평균 label 요청을512→426.4로 줄였다. 이때 J 차이는 {sx.difference:.9f}다. Fixed-certified 및 fixed-supervised에 대한 .01 실용 평균 기준은 넘지 못하므로 모든 지연·대조에 대한 전체 우월성으로 확대하지 않는다.

세부 실패도 보존한다. 지연0 weak-prior에서는 v11보다 J가 약.016571 나빠졌고, 구매 label이488→374로 줄면서 n32에서 미인증 종료한 경우가0→3/16으로 늘었다. 큰 지연의 성과는129/160 case에서 direct512를 고르는 완결정책 선택과 낭비 구매 제거로 설명된다. κ 보수성의 추가 이익은 약.000020으로 유의하지 않았고, 공통 상태에서 잔차 평균 보정 후 RMSE는6개 stage×delay 조합 모두 조금 악화했다. 불확실성 보정과 예측 정확도가 전반적으로 개선됐다고 쓰지 않는다.

J는 평균 서비스 log loss와 신규 label의 .1×개수/1024 비용이다. 역사8192개 channel label,256개 p0 bank와 offline 개발 비용은 별도이며, 새 가치모델의 추가 학습 예산을 기존 대조군과 맞춘 end-to-end 비용 비교도 아니다. Fixed-supervised의 역사 label0 표기는 terminal fit 요구량이고 지연 중 공통 baseline 서비스는 같은 역사 bank를 사용한다. Full cold-start 비용 우월성은 미평가다. [Adachi 등2024](https://proceedings.mlr.press/v238/adachi24b.html)의 batch 비용·속도 문제, [SPIBB](https://proceedings.mlr.press/v97/laroche19a.html)의 baseline 복귀 아이디어와 관련되지만 이 코드에 원 논문의 안전한 개선 정리를 적용하지 않는다.

## 5. PhysicalTwin-Audit: 선택권을 줄여 감사 검정력 확보

기존에 효과가 확인된 target-only fit 예산과12점 감사 menu를 유지했다. 신규 singleton은 full-target gray7을 audit 전에 지정해 네 후보 사이의 사후 선택권을 포기한다. 다른 후보는 오류 예산 .1/.7/.1/.1을 미리 배정하는 가중 Bonferroni다. 개발4seed에서는 IID와 상관 조건 모두 singleton이 선택됐다.

동일144pair에서 IID의 MAE는 .026681795→.026091478, 상관 조건은 .027569943→.026191887로 감소했다. 각각2.212433%,4.998402%이며15/16seed에서 개선했다. 두 경우 모두1% 실용 상한과 Holm 기준을 통과했으므로 해당 감사 가정 아래의 연구 기본값으로 채택한다.

후보가 완전히 같은 target72를 고정한 block3/6 대조도 추가했다. MAE가 .039506340→.027569943로30.213876% 낮아졌지만, 총비용은108→144pair다. 이 비교는 추가36audit pair가 주는 반복 측정 효과이며 동일비용 개선이 아니다. 같은144pair의 singleton 개선과 구별한다.

성능 개선에 대가가 없지는 않다. 새20000회 보정 실험에서 상관 block72 네 후보의 유리한 기하 채택률65.645%는 singleton에서80.745%로 늘었지만, near-zero 기하의 해로운 채택률은 .395%→1.380%, adversarial은 .285%→1.095%로 늘었다. Event failure도 .675%→2.310%다. 동일한 nominal2.5% 가정 아래 보수성을 줄인 것이며 희귀 손해 확률 자체를 더 작게 만든 개선은 아니다. 불확실한 t·family 계약과 보수성 tradeoff를 감추지 않는다.

감사 없는 unchecked72보다 새 IID/상관 후보는 여전히8.772916%/9.191509% 나쁜 MAE이고 관측 비용도 더 많다. 인증이 필요한 조건에서의 비교다. 인증 대상은 고정12점 uniform menu MSE이며 IID 독립 등분산 Gaussian 또는 독립12차원 Gaussian 반복 vector 가정이 필요하다. 연속 영역 MAE나 하드웨어 안전 보장은 아니다. [NIST t구간](https://www.itl.nist.gov/div898/handbook/eda/section3/eda352.htm)과 [Wasserman·Roeder 가중 검정](https://www.stat.cmu.edu/tr/tr830/tr830.pdf)은 기존 이론이며, 이 적용 자체를 새 통계 정리로 주장하지 않는다.

## 6. TwinResolve-Interval: 보정 손해를 줄였으나 direct는 유지

원래 latent 예측기를 유지하고, 첫120개 scored issue의 transient를 보정 학습에서 제외했다. 실제 issue 때의 예측을 저장한 뒤24지연으로 정답이 성숙하면 direct 대비 interval score 이익을 계산한다.48/144개 두 이력에서 이익이 확인될 때만 보정 강도를0/.25/.5/1로 선택한다. Global과 conditional은 같은 penalty .1과 같은 gate c로 비교해 과거의 feature·penalty 혼동을 없앴다.

개발에서 c=0이 선택됐으므로 최종에서 표준오차 벌점은 실제로 꺼져 있다. 두 이력의 최소 평균 이익과 direct score .25% margin이 적용된다. 첫 gate는 clock302부터 가능하며 controlled600 scored origin 중 첫278개,46.33%는 direct 그대로다. 초기 대기 구간을 빼고 개선을 계산하지 않았다.

외부에서는 이전 v11 보정 대비2.396664% 개선했지만 강한 direct보다 .118625% 나빴다. Controlled의 direct 대비 .405650% 감소는 유의해도 .5% 실용 기준을 통과하지 못했다. 같은 penalty에서 conditional이 global을 이긴다는 안정적 근거도 없었다. 따라서 기본값은 latent_direct다. [지연 온라인 학습](https://proceedings.mlr.press/v139/flaspohler21a.html)이나 [온라인 conformal 최적화](https://proceedings.mlr.press/v267/areces25a.html)의 이론을 이 gate가 자동으로 갖는 것은 아니다.

폭과 coverage만 보고 성공이라고 판단하지 않았다. 외부 selected/direct에서는 폭 감소보다 양쪽 miss penalty 증가가 커서 총 score가 나빠졌다. [Gneiting와 Raftery2007](https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jasa.pdf)의 평가 원칙에 맞춰 폭·하단·상단 penalty를 별도로 남겼다. 외부 target은 같은 한 가구의 겨울·여름이며 새 release 난수에 대한 조건부 증거다.

## 7. 실험과 통계에서 바뀐 품질

각 프로젝트는 새 최종 seed16개를 사용했다. 개발·선택과 final은 분리하고, 과학 소스·정책 선택 규칙·설정과 개발에서 선택한 값을 final 전에 잠갔다. 이 잠금은 모든 모델 가중치를 final 전에 학습했다는 뜻이 아니다. Market·Physical의 seed별 모형은 해당 final 실행 중 평가 또는 audit 전에 학습·고정한다. Device·Twin은 규약대로 성숙한 label로 온라인 갱신하고, Signal의 current-fitted 후보는 새 prefix의 even-label fitting과 odd-label audit를 다시 실행한다. 주요 신규 seed 식별자148개가 상호 중복하지 않고 과거에 명시된 정수 seed와 겹치지 않는지도 확인했다. 별도 calibration·debug 난수까지 모두148개라는 뜻은 아니다. 선택과정 전체를 최종 자료로 반복 조정하지 않았다.

사전 지정 비교는 총46개다. Device11,Market5,Signal15,Physical5,Twin10이며, Signal은 지연0의 주분석5개와 지연24/96의 사전등록 stress10개를 구별한다. 각 지연은5개 contrast의 별도 family다. 통합표의 analysis_role 열에도 이 구분을 보존했다. Holm 보정은 각 사전 family 내부에서 시행했다. 전체46개를 한 family로 보정한 전역 성공 주장은 하지 않는다. Seed 내부의 여러 condition·mechanism·noise·fold·operator를 독립 표본으로 더하지 않았다. 재현 실행과 calibration 반복도 final n에 더하지 않는다.

실용 기준은 프로젝트마다 다르다. Device는 .5% 평균 개선과 별도의 손해 제한, Signal은 .01 J 평균 개선이다. 이 둘은 개선 크기의 신뢰구간 보장이 아니다. Market와Twin은 .5% 상대 개선의 양측 family-Bonferroni95구간, Physical은1% 상대 개선의 단측 family-Bonferroni95상한을 사용한다. 통계적 유의성과 충분한 실용 크기를 따로 기록했다.

외부 자료는 [UCI 한 가구 전력](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)과 개발용 [Tetouan3network](https://archive.ics.uci.edu/dataset/849/power+consumption+of+tetouan+city)다. 누적 버전에서 이미 본 target을 재사용하는 한계가 있으므로 새로운 외부 일반화 증거라고 부르지 않는다. [Cawley와 Talbot2010](https://www.jmlr.org/papers/v11/cawley10a.html)의 선택 기준 과적합 문제는 새 seed만 추가한다고 완전히 사라지지 않는다.

## 8. 실제로 확인한 사항

프로젝트별 계약 검사 외에 통합 검증기는 원래 분석 runtime을 import하지 않고 저장 원시 행에서46개 사전 지정 비교의 paired 평균,95%구간,t·sign,Holm,해당 실용 상한을 다시 계산했다. 각 프로젝트의 검증과 통합 검증은 모두 통과했다. 기존2625개 파일959993980byte의 SHA256과 크기도 모두 유지됐다.

| 프로젝트 | 재현·검증 범위 |
| --- | --- |
| DeviceGuard-Sense | 전체6720성능행·420집계셀, 모든 가격·예산의 구매·label 회계, anchor와 성숙시점, 첫 final seed의8개CSV 바이트 일치, 독립 승인state 가격거부 시험 |
| MarketForge-QTR-Energy |32개 최종checkpoint의 예측 MAE·state 기여, 동일fit행·입력·추가HGB용량, 보존 legacy, 첫seed 두fold 재학습과 미래label 교란 |
| SignalForge-QX-Acquire | 사전216·최종81검사,5760policy행,5280trace와480supervised행 독립 계산, 첫seed 실제관측 재생성, 가치모형 전체 재학습 |
| PhysicalTwin-Audit |12480성능행·7680certificate행, 같은후보block3/6, 고정menu 사건과 비용, 첫seed 및 새20000회 calibration 재현 |
| TwinResolve-Interval |1920metric행·16000optimizer행·11372gate로그,10primary 재계산, 첫seed190배열 재현 최대차이0 |

이는 실제 장비 실험이나 전 기간의 무한 스트리밍 보장이 아니다. Runtime은 공유 CPU 환경에서 얻었고, 각 프로세스 thread1을 사용했다. 새 구조의 실행시간이 기존보다 몇 배 빨라졌다는 공정한 end-to-end benchmark를 별도로 했다고 주장하지 않는다.

## 9. 최초 기록과 정정본

Device의 null 누락 원본과 정정본을 모두 보존했다. 개발 검증 출력의 NumPy bool 직렬화 오류는 출력 변환만 바로잡았고, 재현검사의 run module 이름 충돌은 잠긴 과학 코드를 수정하지 않고 명시적 wrapper로 해결했다. 최초 로그와 새 재현 명령은 해당 ERRATA·REPRODUCE에 있다.

Signal의 잠긴 provenance에 있던 forecast_candidates_retrained:false는 범위가 넓은 표현이었다. 후보 알고리즘과 설정은 유지했지만 새 calibration·selection·final seed에서는 기존 even-label fitting과 odd-label audit를 실제 다시 실행했다. 원 잠금 파일은 보존하고 PROVENANCE_ERRATA.json과 보고서에 최초 값과 정확한 실행을 나란히 남겼다.

Physical 보고서 생성기의 선택 의존성 tabulate 누락은 자체 Markdown formatter로 해결했다. 원 계산과 결과는 그대로다. Physical primary 원본의 project 태그는 inherited PhysicalTwin으로 남기고 통합표에서 합의명 PhysicalTwin-Audit로 매핑했다. 원 태그도 별도 열로 보존했다.

통합 seed 탐지기는 최초에 SHA256 문자열의 앞7자리를 seed1221473으로 잘못 탐지했다. 실제 row의 seed는41103이었다. 숫자·영문자·밑줄·소수점의 부분문자열을 제외하도록 검색 경계를 바로잡았다. 기존 파일 보존 검사는 최초부터 통과했고 과학적 계산은 바뀌지 않았다. 초기 코드·실패JSON과 정밀한 설명을 integration/initial 및 ERRATA.md에 함께 남겼다.

## 10. 적용 상태와 남은 확인 조건

Physical의 singleton 집중 검정은 해당 Gaussian 감사 계약과 기존144pair 예산 안에서 적용한다. 다른 네 프로젝트는 연구 기본값을 유지한다. 새 후보·대조·실패 결과를 버리지 않았으며 RESEARCH_DEFAULTS.json에 조건별 판단과 근거 경로를 고정했다.

다음 확인의 우선순위도 이번 증거에서 나온다. Device는 after-audit shift에서 변화 탐지의 시간차와 no-query 손해를 줄여야 한다. Market은 새로운 가구·기간에서 residual 표현과 guard 필요성을 재검증해야 한다. Signal은 weak-prior의 이른 종료와 offline 학습 예산까지 포함한 비용 비교가 남는다. Physical은 늘어난 희귀 harm과 실제 장비의 noise 가정 사이의 차이를 확인해야 한다. Twin은 더 긴 구간과 새 가구에서 direct보다 보정이 필요한 조건을 입증해야 한다. 이것들은 이번에 이미 완료했다고 기록한 성과가 아니다.

보고서의 모든 성능 수치는 이번 코드 산출물이며 선행 논문의 실험 숫자를 옮긴 것이 아니다. PRIMARY_COMPARISONS.csv에 지표·family·대조·실용기준과 source_file을 남겼다. INTEGRATED_VERIFICATION.json은 독립 계산·보존·재현 범위를 담고, 전체 코드 묶음에는 동결된 부모 의존성, 개발·최종 원자료, 선택모형, 최초 오류와 정정, 실행 명령이 들어 있다. 중복 재현 파일의 배포 생략 범위는 PACKAGE_CONTENTS.json에 명시한다.

이후 부록은 각 프로젝트의 자세한 구현, 전체 비교, 비용·정보 계약, 실패 분해와 원전이다.

'''
    parts = [common]
    for idx, (folder, name) in enumerate(NAMES.items(), 1):
        body = (HERE / folder / 'REPORT_KO.md').read_text()
        body = re.sub(r'^(#{1,5}) ', lambda m: '#' + m.group(1) + ' ', body, flags=re.M)
        parts.append(f'\n# 부록 {idx}. {name}\n\n' + body + '\n')
    parts.append('\n# 부록 6. 통합 최초 기록과 정정\n\n' + (HERE / 'integration/ERRATA.md').read_text() + '\n')
    text = ''.join(parts)
    text = re.sub(r'(?<!\]\()(https?://[^\s<>]+)', lambda m: '[' + m.group(1) + '](' + m.group(1) + ')', text)
    lines, clean = text.splitlines(), []
    for idx, line in enumerate(lines):
        if re.match(r'^#{1,6} ', line) and clean and clean[-1] != '':
            clean.append('')
        clean.append(line)
        if re.match(r'^#{1,6} ', line) and idx + 1 < len(lines) and lines[idx + 1] != '':
            clean.append('')
    text = '\n'.join(clean) + '\n'
    assert '**' not in text and '—' not in text
    (HERE / 'REPORT_KO.md').write_text(text)


def main():
    comp = pd.read_csv(HERE / 'PRIMARY_COMPARISONS.csv', keep_default_na=False, na_values=[''])
    verification = build_verification()
    defaults = build_defaults()
    build_report(comp, verification, defaults)
    (HERE / 'README.md').write_text('''# ENERGY methods v12

다섯 연구 가지의 구현·새 seed 실험·독립 재현 묶음이다. 시작 문서는 REPORT_KO.md이며, 합의명은 PROJECT_NAMES.json, 연구 기본값과 채택 조건은 RESEARCH_DEFAULTS.json에 있다.

PRIMARY_COMPARISONS.csv의46개 비교는 각 프로젝트가 사전에 정한 family별로 보정했다. INTEGRATED_VERIFICATION.json은 원시 예측·비용·통계·정보 시점·소스 보존을 확인한 기록이다. 결과를 본 뒤 final 후보를 바꾸지 않았다.

프로젝트별 REPRODUCE.md를 따라 실행한다. 기존 results에 덮어쓰지 않고 새 출력 디렉터리 또는 별도 복사본을 사용한다. 각 Python 프로세스는 CPU만 사용하며 BLAS/OMP/MKL/NUMEXPR thread1이다.

원본 v1–v11은 보존했다. 새 코드·원자료·모형·실패 및 정정본은 v12 아래에 있다. 전체 archive의 파일 목록과 SHA256은 MANIFEST_SHA256.json, 중복 재현 제외 내역은 PACKAGE_CONTENTS.json에 있다. 파일 미리보기나 시각 렌더를 자동 실행하지 않았다.
''')
    print(json.dumps(dict(passed=True, prespecified_comparisons=len(comp), report_bytes=(HERE / 'REPORT_KO.md').stat().st_size,
                         defaults=defaults['projects']), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
