# 1D TFIM의 ML Surrogate: FSS-aware Regression으로 양자 상전이 외삽하기

**v2 (2026-05-18). v1 (2026-05-14)을 완전히 대체한다.** v1은 NN/NNN + ED 학습 + DMRG 검증 등 광범위했으나, 5/14–5/17의 결정으로 **1D NN, BdG 데이터, Pfeuty $L\to\infty$ 검증**으로 scope이 확정되었다. 이 문서는 Nam 트랙만 다룬다. Jin의 FSS-PINN 트랙은 별도 진행 후 추후 cross-comparison.

---

## 0. Executive Summary — 발표 Narrative (2026-05-26 추가)

본 프로젝트의 발표 narrative: **"prior를 점진적으로 줄여가며 ML 모델의 자력 발견 능력을 시험한다."**

### 모델 진화 arc

| 버전 | 핵심 변경 | 의의 |
|---|---|---|
| **v1 (Option A)** | $L=\infty$ Pfeuty 데이터를 학습에 포함 | baseline; 답을 알려줬으므로 외삽 "발견"이 아님 |
| **v2** | $L=\infty$ 데이터 **학습에서 제외**, $f = f_\infty + (1/L)g$ architectural prior 도입 | **$f_\infty$ R²=0.9999** — 학습 데이터 없이 thermodynamic limit emergent extraction |
| **v3a** | 작은 $L$ 제거, L_train 범위 정리 ({10,…,70}) | 모든 metric 개선; scaling 분석 기반 |

### 핵심 발견 3가지

**(i) $f_\infty$ emergent extraction** *(가장 강한 단일 발견)*  
v2/v3a의 $f_\infty$ branch는 Pfeuty $L=\infty$ 데이터 없이 finite-$L$ 학습만으로 thermodynamic limit free energy를 추출. Pfeuty 대비 R²=0.9999. $f = f_\infty + (1/L)g$ 구조가 연속 극한을 구조적으로 강제한 결과.

**(ii) Finite-$T$ thermal saturation의 정확한 재현**  
$\chi_{\max}$의 large-$L$ plateau는 단순한 architectural undershoot가 아니다. 1D TFIM에서 thermal correlation length $\xi_T = 1/T$가 finite-$L$ 효과를 cutoff한다. $LT \gg 1$ 영역에서 $\chi_{\max}$가 $L$-독립적 상수로 포화하는 것은 **물리적으로 올바른 거동**이며, v3a가 이를 정확히 재현한다. plateau ≠ 실패, plateau = thermal saturation의 정확한 재현.

**(iii) $LT$ scaling signature emergent**  
A3 ansatz $\chi_{\max} \approx 0.146 \cdot \log\min(L, 1/T) + \text{const}$ ($a_3=0.146>0$). RG theory의 marginal scaling ($z=1$, scaling variable $LT$)이 모델 출력에서 emergent. Quadrant 분석: A1 (quantum-critical-only)은 T_extrap 영역 3% residual / in_dist 33% 오차 — A2 (thermal-only)는 정반대 패턴 — A3가 두 극한을 통합. 이 상보적 패턴 자체가 발견.

### Architectural limit (honest reporting)

$f = f_\infty + (1/L)g$ 구조는 $L > L_{\text{train}} = 70$에서 $1/L$ correction이 소멸하므로, $\log L$ 발산을 표현할 수 없다. inductive bias와 expressivity의 trade-off의 한 사례로 보고.

---

## 1. 동기

Carrasquilla & Melko (Nature Physics, 2017)는 2D classical Ising에서 spin configuration을 input으로 받는 FFNN/CNN이 phase classification과 $T_c, \nu$ 추출까지 가능함을 보였다. 우리의 질문은 한 발 더 나아간다:

- ML이 *spin configuration의 분류*가 아니라 *자유에너지 함수 $f(T, h, 1/L)$ 자체*를 회귀로 학습할 수 있는가?
- 그 *도함수*로부터 응답함수 $\chi, c_v, s, m$을 자기 일관적으로 도출할 수 있는가?
- 작은 $L \in \{4,6,8,10\}$ 데이터만으로 *학습 분포 외 큰 $L$* ($L=20, 50, 100, 200, 500, \infty$)에서 **양자 상전이의 signature** ($\chi$-peak sharpening, $h_c$ 수렴, FSS exponent)를 재현할 수 있는가?

1D TFIM을 선택한 이유: Pfeuty (1970)의 해석해가 존재하여 ground truth가 명확하고, $h_c = J = 1$의 양자 임계점이 정확하므로 ML의 외삽 능력을 정량적으로 검증 가능.

---

## 2. 시스템과 grid

*(2026-05-26 수정: 실제 실행된 grid로 교체. v1의 $L\in\{4,6,8,10\}$ 설정은 초기 설계안이었으며, 실제 학습에는 더 큰 $L$ 범위가 사용됨.)*

$$H = -J \sum_i \sigma^z_i \sigma^z_{i+1} - h \sum_i \sigma^x_i, \qquad \text{PBC}, \; J = 1, \; h_c = 1$$

- $h$ grid: $[0.1, 2.0]$, 39 pts (등간격, $h_c=1$ 포함)
- $T$ grid: $[0.05, 1.0]$, 20 pts (등간격, $T=0$ 회피)
- $L_{\text{train}} = \{10, 14, 20, 30, 50, 70\}$, $L_{\text{train,max}} = 70$
- $L_{\text{holdout}} = \{12, 24, 40\}$ (보간 검증)
- $L_{\text{test}} = \{100, 150, 200, 500\}$ (외삽 평가, ground truth 없음)
- $L = \infty$: Pfeuty 해석해 ($1/L = 0$) — **외삽 검증용 ground truth만으로 사용; v2/v3a 학습 데이터에 포함하지 않음** (→ Section 0 발견 (i) 참조)

---

## 3. 데이터 생성: 3-way verification (5/17 완료)

세 가지 독립 구현으로 $f = F/L$을 계산하고 상호 검증했다.

**Path A — ED (spin space 직접 대각화)**
$2^L$ 차원 sparse Hamiltonian을 `eigvalsh`로 대각화. $L \le 14$까지 실용적. 검증 anchor 역할.

**Path B — BdG diagonalize + Mbeng 식 (43)**
JW 변환 후 $2L \times 2L$ BdG 행렬을 수치 대각화. Fermion parity의 NS/R sector 분리와 $k=0, \pi$의 4-state block 명시 분리 (식 §4). **학습 데이터 생성 path.**

**Path C — Pfeuty thermodynamic limit (분석적 JW)**
$L \to \infty$ 극한에서 dispersion $\epsilon_k = 2\sqrt{J^2 + h^2 - 2Jh\cos k}$로부터 적분형
$$f_\infty(T, h) = -\frac{T}{2\pi}\int_0^\pi dk \, \log\!\left[2\cosh\!\left(\frac{\epsilon_k}{2T}\right)\right]$$
외삽 검증의 ground truth.

**검증 결과**: Path A와 Path B가 84개 $(L, h, T)$ 조합에서 **1e-15 수준 일치**. Anchor: $L=4, h=0.5, T=0.5 \Rightarrow f = -1.150622103265$.

**데이터 정책**: train/holdout은 모두 Path B로 통일. Path A는 검증 anchor + multi-L $\chi$ motivation plot용. Path C는 외삽 검증용.

---

## 4. 발견: $k=0, \pi$ zero mode 문제와 Mbeng 식 (43)

표준 finite-$L$ JW partition function 식
$$Z_R^\pm = \tfrac{1}{2}\!\left[\textstyle\prod_k 2\cosh(\beta\epsilon_k/2) \pm \prod_k 2\sinh(\beta\epsilon_k/2)\right]$$
은 R sector에서 $k=0$ ($h<J$)와 $k=\pi$ ($h>J$)의 zero mode 때문에 임계점 $h=h_c$ 근처에서 구조적 issue를 가진다.

Mbeng-Russomanno-Santoro 2020 (arXiv:2009.09208) 식 (43)은 $k=0, \pi$의 4-state block을 명시적으로 분리:

$$Z_{0,\pi}^+ = 2\cosh(2\beta h), \qquad Z_{0,\pi}^- = 2\cosh(2\beta J)$$
$$Z_R = Z_{0,\pi}^- \cdot Z_{K_1^+}^{\text{even}} + Z_{0,\pi}^+ \cdot Z_{K_1^+}^{\text{odd}}$$

$h < J, h = J, h > J$의 세 영역을 분기 없이 자동 처리. BdG의 $\epsilon_0 = 2|J-h|$, $\epsilon_\pi = 2(J+h)$가 자연스럽게 절댓값으로 등장.

Path A (ED)와 1e-15 일치로 정확성 확인.

---

## 5. MLP 설계 (Nam 트랙)

*(2026-05-26 수정: 초기 단순 MLP 설계 → SeparatedMLP(v3a)로 확정. 아키텍처 세부 사항 업데이트.)*

**Architecture (v3a — SeparatedMLP, 실제 구현)**:

$$f(T, h, 1/L) = f_\infty(T, h) + \frac{1}{L} \cdot g(T, h, 1/L)$$

- **$f_\infty$ branch**: 입력 $(T, h)$ → MLP → 열역학 극한의 자유에너지. **Pfeuty 데이터 없이 finite-$L$ 학습만으로** thermodynamic limit을 학습 — 구조가 $1/L \to 0$ 극한을 강제하므로 supervision 없이도 수렴. 실제 R²=0.9999 달성이 핵심 발견 (Section 0 (i)).
- **$g$ branch**: 입력 $(T, h, 1/L)$ → MLP → finite-size correction의 $L$-scaled amplitude.
- 구조적 보장: $1/L \to 0$이면 $f \to f_\infty$ (연속 극한 자동 만족).
- Activation: **Softplus** (ReLU 금지 — 2차 미분이 0이 되어 Sobolev loss의 $\chi, c_v$ 항이 죽음).
- $1/L$ 입력 정규화: **정규화 box $[0, 1/10] \to [0, 1]$** ($L=\infty$는 0으로 매핑). 학습 분포의 실제 범위는 $1/L \in [1/70, 1/10] \approx [0.014, 0.1]$. 테스트 inv_L $\in [1/500, 1/100] \approx [0.002, 0.01]$는 **정규화 box 안에 있으나 학습 분포 하한(0.014) 이하로의 진짜 외삽**임.
- $T, h$ 입력 정규화: grid 범위로 min-max.

**Sobolev loss** (필살기):

$$\mathcal{L} = \lambda_0 \|f - f^{\text{true}}\|^2 + \lambda_1 \!\!\sum_{x \in \{T, h\}}\!\! \|\partial_x f - \partial_x f^{\text{true}}\|^2 + \lambda_2 \!\!\sum_{x \in \{T, h\}}\!\! \|\partial^2_x f - \partial^2_x f^{\text{true}}\|^2$$

Ground truth $\chi = -\partial^2_h f$, $c_v = -T \partial^2_T f$, $s = -\partial_T f$, $m = -\partial_h f$는 Path B에서 `jax.grad`로 직접 도출 (해석적 자동미분).

**학습 trick**:
- 2차 미분 항의 weight $\lambda_2$는 *annealing* (초기에 작게 → 점차 증가). 1차 미분이 안정된 후 곡률 학습.
- Optimizer: AdamW.
- $f_\infty$ branch와 $g$ branch의 학습 안정성을 위해 branch별 loss 분리 모니터링.

---

## 6. 검증 계획

*(2026-05-26 수정: 실제 L grid로 업데이트)*

| 단계 | 데이터 | 목적 |
|---|---|---|
| In-distribution fit | train ($L=10,14,20,30,50,70$) | 학습 수렴 |
| Interpolation | holdout ($L=12, 24, 40$) | *FSS 외웠는지 vs 함수 배웠는지* 첫 시험 |
| Extrapolation | test ($L=100, 150, 200, 500$) | ground truth 없음. *매끄러운 연장 + 단조성* 확인 |
| Thermodynamic limit | $1/L = 0$ vs Pfeuty | *외삽의 정량적 sanity check* |
| Self-consistency | $f_{\text{pred}}$의 자동미분 vs ground truth $\chi, c_v$ | 도함수 일관성 |

**완료된 분석 단계 (2026-05-26 기준)**:

- **`04_T_extrapolation_v3a.ipynb`**: $T < T_{\text{train,min}} = 0.05$ 영역에서의 v3a 외삽 거동 분석. 모델 예측값으로부터 $L \in \{10, \ldots, 500\}$, $T \in [0.001, 0.5]$ (15 log-spaced pts) 전체에 대해 $\chi_{\max}(L, T)$와 $h_{\text{peak}}(L, T)$를 수치 추출 → `v3a_text_chi_max_grid.csv` (135 rows) 생성.
- **`05_scaling_analysis.ipynb`**: 위 CSV만을 입력으로 사용하는 순수 data-driven scaling 분석. 4종 ansatz 피팅, 잔차 heatmap, 외삽 경계 분류. JAX/모델 불필요.

---

## 7. 발표 Deliverable: 양자 상전이의 외삽 재현

*(2026-05-26 수정: L 값 수정; (c) power-law → log scaling으로 재정의)*

본 프로젝트의 main deliverable. **세 가지 모두 발표 대상.**

**(a) Multi-$L$ $\chi(h)$ overlay** *(main figure)*
$T = 0.05$ (low-T)에서 train $L \in \{10,14,20,30,50,70\}$ + holdout $\{12,24,40\}$ + **test $\{100, 150, 200, 500\}$** + $\infty$ (Pfeuty)의 $\chi(h) = -\partial^2_h f$를 한 그림에. $L$이 커질수록 peak이 $h=h_c$로 sharpening하는 universal behavior 재현. C-M Fig 1의 직접 평행.

**(b) $C_V, \chi$ heatmap** $(T, h)$ 평면
학습 $L$과 외삽 $L=100$ 비교. **V자 형태의 quantum critical fan**이 $h_c$로 모이는지. 옛 memo의 핵심 시각화.

**(c) χ_max scaling 분석 및 architectural limit 확인** *(실제 결과 기반, 재정의)*

1D TFIM의 $T>0$ 스케일링은 power-law($L^{\gamma/\nu}$)가 **아니라** log 발산:
$$\chi_{\max}(L, T) \sim \log \min(L, 1/T) + \text{const}$$
($z=1$, scaling variable $= LT$; power-law $L^{7/4}$는 $T \to 0$ 극한에서의 근사임.)

각 $L$에서 $h_{\text{peak}}(L, T)$, $\chi_{\text{max}}(L, T)$를 수치 추출(`v3a_text_chi_max_grid.csv`)하여:
- $h_{\text{peak}}$의 $h_c = 1$ 수렴 여부 (모델이 임계점을 locate하는가)
- $\chi_{\max}$ vs $\log \min(L, 1/T)$ 선형성 — log ansatz 계수 $a_3 \approx 0.146$ (양수, 이론 방향 일치)
- Quadrant 분석 — 4종 ansatz의 상보적 패턴:
  - A1 (quantum-critical-only, $\chi \sim a\log L$): T_extrap 영역 ~3% residual / in_dist 33% 오차
  - A2 (thermal-only, $\chi \sim a\log(1/T)$): 정반대 패턴 — in_dist 잘 맞고 T_extrap 망함
  - A3 ($\chi \sim a\log\min(L,1/T)$): 두 극한을 통합 → **unifying ansatz**
  - 이 상보성 자체가 발표용 발견 (슬라이드 한 장 가치)
- $LT \gg 1$ 영역의 $\chi_{\max}$ plateau: architectural undershoot와 **thermal saturation의 정확한 재현이 동시에 작용함**. $\xi_T = 1/T$가 finite-$L$ 효과를 cutoff → $L$-독립 포화는 올바른 물리. 두 효과를 구별하는 것이 Quadrant 분석의 목적.

**확인된 결과 (2026-05-26)**:
- $h_{\text{peak}} \to 1$ 수렴: v3a는 임계점을 locate함 → 발표 climax.
- thermal saturation 정확 재현 ($LT \gg 1$) + log scaling emergent ($a_3=0.146>0$) + $L>70$ undershoot 구조적 설명. **세 가지 모두 finding.**

---

## 8. Scope 외 (Future work, 발표 마지막 30초)

- **Jin의 FSS-PINN 트랙**: $f = f_\infty(T, h) + L^{-(d+z)}\Phi(x_1, x_2)$ ansatz + 학습 가능 $h_c, \nu, z$. 별도 진행. cross-comparison 예정.
- **NNN, 2D TFIM, disorder**: 본 발표 scope 밖.

---

## 9. SeparatedMLP(v3a) 아키텍처: 설계 경위 및 한계 (2026-05-20 작성, 2026-05-26 업데이트)

### 배경 문제: χ_max 값 공간 외삽

초기 단순 MLP 설계(`[T,h,1/L] → MLP → f`) 당시의 우려: 1D TFIM에서 $\chi_{\max}(L)$은 $L$과 함께 단조 증가하는데, 단순 MLP는 이 범위 외 값을 과소평가할 위험이 있었다. (당시 L_train={4,6,8,10} 기준 검토; 이후 L_train={10,14,20,30,50,70}으로 확장됨.)

### 채택된 아키텍처: Option C → v3a SeparatedMLP (**실제 구현, main 모델**)

$$f(T, h, 1/L) = f_\infty(T, h) + \frac{1}{L} \cdot g(T, h, 1/L)$$

초기 검토 단계에서 "시간 여유 시 검토"로 분류됐던 Option C가 실제 main 아키텍처로 구현됨.

**Option C가 채택된 이유**:
- $1/L \to 0$ 극한에서 $f \to f_\infty$ 구조가 물리적으로 올바름
- Pfeuty 데이터 없이도 $f_\infty$ branch가 구조적으로 thermodynamic limit을 학습하도록 강제됨 (supervision이 아니라 architectural prior)
- 단순 MLP + L=∞ 데이터 추가(Option A)보다 근본적인 해결 — 데이터가 아닌 구조로 보장

**Option A** (L=∞ 데이터 단순 추가, v1): v2부터 $L=\infty$ 데이터를 학습에서 제거함. Option C의 architectural prior가 동등한 효과를 데이터 없이 달성 — 이것이 발견 (i)의 내용.

**Option B** (log-scale MSE): 미채택. SeparatedMLP 구조에서 별도 필요성 없다고 판단.

### 발견된 한계: 1/L 소멸에 의한 χ_max 포화 (2026-05-26)

SeparatedMLP 구조는 $L > L_{\text{train,max}} = 70$ 영역에서 **새로운 architectural limit**를 낳는다:

- $g$ branch는 $1/L$ 인수를 곱해서 출력하므로, $L \gg 70$일수록 finite-size correction이 $\to 0$
- 모델은 $f \approx f_\infty(T, h)$로 수렴 → $\chi_{\max}$가 $L$과 무관하게 포화
- 그러나 실제 1D TFIM의 $\chi_{\max}(L, T) \sim \log \min(L, 1/T)$는 $L$과 함께 계속 증가

**`05_scaling_analysis.ipynb` dry-run 결과 (2026-05-26)**:
- `v3a_text_chi_max_grid.csv` (135 pts, $L \in \{10,\ldots,500\}$, $T \in [0.001, 0.5]$)에서 log ansatz 피팅:
  - $\chi_{\max} \approx 0.146 \cdot \log \min(L, 1/T) + \text{const}$ (계수 양수 → log 발산 방향 일치)
  - 135점 중 56.3%(76점)에서 5% threshold 초과 잔차 발생
- **Architectural undershoot**: $L \in \{100, 150, 200, 500\}$에서 **25점** — $g$ branch 소멸로 model이 χ_max를 과소평가
- **Physical crossover**: $LT \sim 1$ 근방 2점 — RG 이론이 예측하는 실제 물리적 crossover

이 한계는 **코드 수정으로 해결 불가** (architecture의 inductive bias 문제).

### 발표 caveat (업데이트)

"SeparatedMLP(v3a)는 $L \le L_{\text{train}} = 70$ 범위에서 $\chi_{\max}$ log 스케일링을 잘 재현하나, $L > 70$에서는 1/L correction 소멸로 인한 systematic undershoot가 발생한다. 이는 $f = f_\infty + (1/L) \cdot g$ 구조의 architectural consequence이며, 발견 자체를 결과로 보고한다."

---
