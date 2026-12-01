# Decentralized Weight Control v2 の設計と実験計画

Decentralized Weight Control（DWC）は、凍結した言語モデルの線形層に、入力ごとに選んだ低ランク更新を適用する。DWC-v2 の目標は、プロンプトだけで更新する $B=0$ では選択式の正答率を上げ、スカラー評価を得られる $B>0$ では同じ基底と同じ評価回数で探索する手法より多くの誤答を訂正することである。学習する変数は全モジュールで共有する 757 個のポリシーパラメータで、ベースモデルには順伝播時の加算で介入する。計画の計算資源はローカルの RTX 3090 1 枚で、Colab の消費は 0 CU とする。

## DWC-v1 から分かったこと

MiniCPM5-1B の $B=0$ 結果を以下に示す。HellaSwag は公式 validation の先頭 1,000 問を固定した評価である。ARC-Challenge と OpenBookQA は公式 test 全件を用いる。正答率は選択肢の継続部分の平均トークン NLL に基づく。 [二段階評価の原本](../results/dwc_unified_two_tier.json)

| 評価集合 | 問数 | 凍結モデル | DWC-v1 seed 42 | seed 101 | seed 202 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ARC-Challenge | 1,172 | 36.26% | 35.84% | 35.92% | 36.18% |
| OpenBookQA | 500 | 34.20% | 35.00% | 33.60% | 34.00% |
| HellaSwag | 1,000 | 43.60% | 43.00% | 43.00% | 42.90% |

HellaSwag では正解 NLL が 3 seed 平均で 0.00447 下がり、正答率は 0.63 ポイント下がった。正解 NLL の改善だけでは、最有力の誤答との順位は決まらない。別プロトコルの SWAG 20（各項目 8 試行）でも、$B=10$ の訂正率は DWC-v1 で $60.2\pm2.9\%$、Elitist (1+1)-ES で $65.4\pm1.9\%$ だった。$B=20$ の 81.9% は別記録の Elitist (1+1)-ES の値である。 [3 seed 集計](../results/dwc_multiseed_summary.json) · [転移・複数タスク評価の原本](../results/dwc_eval_suite.json)

1. **出力方向の制約。** DWC-v1 の $u_k=\operatorname{unit}(Wv_k)$ では、更新後の出力を $W(I+\sum_k\tilde c_kv_kv_k^\top)x$ と書ける。従って各軸の書き込み先は $Wv_k$ に固定され、$W$ の像に含まれる。既存方向の利得を調整する構造なので、同じ入力射影から別の出力方向へ書き込む自由度がない。
2. **予測の情報経路。** 静的な 7 センサーのうち 4 個は深さ・モジュール種別・役割・軸の識別子で、残りは入力射影 RMS、出力スケール、適用可能な層での残差 cosine だった。次トークン分布の不確実性や、どの予測方向にモジュールが出力しているかは観測できなかった。
3. **学習信号と探索。** 正解 NLL だけを下げる報酬は、他の選択肢も同時に改善する更新を許す。全モジュールを一度に摂動する場合、スカラーの変化を個々の摂動へ帰属しにくい。HellaSwag の集計は順位と NLL の乖離を示す。分布平滑化や個別の誤答 NLL 変化は、この集計からは直接測れない。 [DWC-v1 の実装](../src/dwc_controller.py)

## 先行研究と検証する仮説

| 原著と検索語 | 確認できた結果 | DWC-v2 で確かめること |
| --- | --- | --- |
| Hu et al. `LoRA low-rank frozen weights` | 凍結モデルに学習済みの低ランク差分を適用できる。 [LoRA](https://arxiv.org/abs/2106.09685) | 項目ごとに基底を作り直し、共有ポリシーだけを学習した場合の正答率を測る。 |
| Panickssery et al. `contrastive activation addition steering` | 正負の例から集計した残差方向への介入で、Llama 2 Chat の応答を制御した。 [Contrastive Activation Addition](https://arxiv.org/abs/2312.06681) | 単一のプロンプトの予測分布から得る方向で、候補の順位を実際に改善できるかを測る。 |
| Malladi et al. `MeZO non-differentiable objectives` / Niu et al. `test-time adaptation only forward passes` | MeZO は LM の微分不要な目的を順伝播だけで最適化した。Niu らはテスト時に、画像モデルに付けるプロンプトを進化戦略で調整した。 [MeZO](https://arxiv.org/abs/2305.17333) · [Forward-Optimization Adaptation](https://proceedings.mlr.press/v235/niu24a.html) | 凍結 LM の項目単位の少数クエリで、共有制御ポリシーと疎な更新が同基底の探索に勝つかを測る。 |
| Spall / Salimans et al. `two-point SPSA` / `antithetic evolution strategies` | SPSA は各反復で 2 点の観測を使う。ES は共通乱数を使った摂動評価を実装できる。 [SPSA](https://ieeexplore.ieee.org/document/119632/) · [Evolution Strategies](https://arxiv.org/abs/1703.03864) | 各ポーズを実測し、固定予算内で選んだ解を比較する。 |
| Wakayama `test-time training query relevant subspace` | 線形ガウス近似の下で、プロンプトによって更新方向と更新量を適応させる根拠を与えた。 [A Decision-Theoretic View of Test-Time Training](https://proceedings.mlr.press/v306/wakayama26a.html) | 局所線形化で作る方向と、学習したセンサー・探索則を組み合わせると、実際の候補順位が改善するかを測る。 |

主仮説は、予測対比方向、方向と対応する局所センサー、マージンに基づく学習を組み合わせると、正解に対する相対的なスコアが上がるというものである。次の仮説は、限られたフィードバックを少数モジュールの摂動に対応付けると、同じ係数空間での訂正率が上がるというものである。研究の評価単位はこの組み合わせ全体とし、最初の pilot で効果を確認できた場合に各要素を介入で調べる。

## 基底と制御のインターフェース

`BasisProvider.capture(prompt_ids)` は 1 件のプロンプトの整数テンソルだけを受け取る。返す `LocalBasis` は、各線形層の $U_m\in\mathbb{R}^{d_{out}\times R}$、$V_m\in\mathbb{R}^{d_{in}\times R}$、スケール $s_m\in\mathbb{R}^R$、正規化済みセンサー $S_m\in[-1,1]^{R\times16}$ を持つ。`DecentralizedController` は $S_m$、ポリシーパラメータ、探索時のノイズとスカラー評価を受け取る。同じセンサー契約を満たせば、基底の作り方やモジュール数、$R$ を変えられる。`edit_basis` が実際のモジュールと基底を結び付け、順伝播の出力に $(xV_m\odot s_m\odot c_m)U_m^\top$ を加える。 [実装](../src/dwc_v2_controller.py)

テキスト生成では、制御の入口にプロンプトを 1 件渡し、固定した初回ポーズを生成の順伝播に適用できる。

```python
basis = provider.capture(prompt_ids)
pose = controller.reflex(basis.features, theta)
with edit_basis(basis) as editor:
    editor.coefficients = pose.to(model.lm_head.weight.dtype)
    output_ids = model.generate(input_ids=prompt_ids, max_new_tokens=32)
```

### Predictive Contrast Basis

プロンプトの順伝播 1 回で、最終位置の隠れ状態、最終正規化の入力、各モジュールの入出力を取得する。`lm_head` から得た上位トークンを $t_1,\dots,t_8$ とし、$a_j$ を対応する読み出し重みとする。$a_1-a_2$ と $a_1-\sum_{j=2}^{8}\operatorname{softmax}(\ell_{2:8})_j a_j$ の 2 方向を最終正規化の入力へ写し戻し、単位ベクトル $d_1,d_2$ とする。RMSNorm の場合、仮に $g=\gamma\odot d$、$r=\sqrt{\operatorname{mean}(x^2)+\epsilon}$ とおくと、転置 Jacobian 積は $[g-x(x^\top g)/(d_{model}r^2)]/r$ になる。LayerNorm では $x,g$ を中心化して同様に計算する。 [RMSNorm の原著](https://arxiv.org/abs/1910.07467)

| 投影 | 出力空間への対比方向の写像 |
| --- | --- |
| `o_proj`, `down_proj` | 残差ストリームの $d_1,d_2$ を直接使う。 |
| `up_proj`, `gate_proj` | $W_{down}^\top d$ を SwiGLU の局所 Jacobian で写し戻す。`up_proj` は $\operatorname{SiLU}(g)$、`gate_proj` は $u\operatorname{SiLU}'(g)$ を掛ける。 |
| `v_proj` | $W_o^\top d$ を query head に分け、最終位置の attention weight で重み付けし、同じ KV head を使うグループ内で和を取る。 |
| `q_proj`, `k_proj` | $W_o^\top d$ から value との内積を求め、attention softmax と QK 内積を順に写し戻す。最後に RoPE の転置を適用し、`k_proj` では共有 KV head ごとに和を取る。 [Grouped-Query Attention](https://arxiv.org/abs/2305.13245) |

$R=3$ の入力軸を、末尾 16 位置の FP32 入力から作る。$e_0$ は判定位置 $x_{-1}$ の単位方向とし、先行位置の平均を $e_0$ に対して直交化して $e_1$ を得る。最終 2 位置の差 $x_{-1}-x_{-2}$ を $e_0,e_1$ に対して直交化して $e_2$ を得る。先行平均には 2 位置、差分による軸には 3 位置以上を使う。入力が短い場合や方向が退化した場合は、既存軸への射影が最小の座標方向を直交化して補う。得られた正規直交フレーム $E=[e_0,e_1,e_2]$ を Helmert 行列で回転する。

$$
V=E R_3,\qquad R_3=\begin{pmatrix}1/\sqrt{3}&1/\sqrt{3}&1/\sqrt{3}\\1/\sqrt{2}&-1/\sqrt{2}&0\\1/\sqrt{6}&1/\sqrt{6}&-2/\sqrt{6}\end{pmatrix}.
$$

$V^\top V=I_3$ であり、基底を作ったプロンプトの判定位置では、各射影 $x_{-1}^\top v_k$ が $\|x_{-1}\|/\sqrt{3}$ に等しい。入力が非ゼロなら 3 軸とも正になり、正の係数はそれぞれ $+u_k$ 方向の更新を加える。フレームを作る 3 方向が独立なら、位置ごとの投影 $XV$ はランク 3 になる。

出力軸は $We_0$、最上位と 2 位の対比、最上位と重み付き代替トークンの対比の順に直交化する。全軸に共通のスケール $s=0.14\max(\|We_0\|,0.1\|W\|_F/\sqrt{d_{in}},10^{-5})$ を使う。判定位置での出力更新のノルムは $s\|x_{-1}\|\|c\|_2/\sqrt{3}$ となるため、3 係数が 1 の場合はスケール下限を含む判定位置の利得基準の 14% になる。対比成分は $WV$ が張る方向から外へ書き込める。初期の層に使う $d_1,d_2$ は最終残差の方向を共有した局所近似である。

| 凍結モデル | 層・query/KV head・head 幅 | $d_{model}$ | 係数数 | 探索モジュール数 |
| --- | --- | ---: | ---: | ---: |
| MiniCPM5-1B | 24・16/2・128 | 1,536 | 504 | 42 / 168 |
| Qwen2.5-1.5B | 28・12/2・128 | 1,536 | 588 | 49 / 196 |
| Qwen2.5-3B | 36・16/2・128 | 2,048 | 756 | 63 / 252 |

MiniCPM5-1B は query 投影幅 2,048 と残差幅 1,536 が異なるため、head の reshape は残差幅から推定せず、モデルの実投影幅と `head_dim` を使う。MHA は 1 KV head 当たりの query head 数が 1 の場合に当たる。実装は、指定の 3 モデルと同じ投影幅を保った 1 層の CPU テスト、および 2 層 MHA の CPU テストで確認する。

### 予測センサーと探索

各軸のセンサーは役割の 7 次元 one-hot、正規化した層深さと軸番号、入力射影 RMS と $\|Wv\|$ の相対スケール、モジュール出力と $u_k$・第 1 対比・残差方向の cosine、語彙全体で正規化した entropy、`tanh((logit₁ − logit₂)/4)` で構成する。残差と第 1 対比に対する cosine は、その方向を各モジュールの出力空間に写してから測る。出力スケールは方向ごとの重み作用の大きさで、特異値分解は追加しない。

共有ポリシーは静的 16 特徴と探索時の 4 特徴を連結した $z$ を受け取る。幅 16 の 2 本の変換を要素ごとに乗算し、$h=\tanh(zW_u+b_u)\odot\tanh(zW_v+b_v)$ を $hW_o+b_o$ で 5 出力に写す。乗算によって不確実性と対比方向への整列の相互作用を表現できる。パラメータ数は $2(20\cdot16+16)+(16\cdot5+5)=757$ である。

$B=0$ では探索時特徴を 0 にして `0.35*tanh(initial)` を 1 回返す。$B>0$ ではこのポーズを第 1 クエリとし、以降は各軸のドリフト、探索幅、トレース係数をポリシーから得る。ゲート、トレース、Gumbel ノイズから求めた優先度の上位 $k=\max(1,\min(M,\operatorname{round}(0.25M)))$ モジュールだけを incumbent から動かす。$M$ は対象モジュール数で、割合は `--active-fraction` で指定する。評価差を $\Delta f=f(c')-f(c^*)$ とし、方向トレースは $e\leftarrow0.8e+0.2(c'-c^*)\tanh(\Delta f/0.2)$ で更新する。改善したポーズだけを incumbent に採用する。

係数を $[-2.5,2.5]$ に制限する。モデルの本体と正規化・マスク・Attention kernel は既存の decoder で実行する。局所線形化とセンサーは FP32、3090 での順伝播は BF16、スコアと Adam は FP32 とする。基底の利得とセンサーに使う薄い積 $W[e_0,V]$ は重みの dtype で計算する。記録したアクティベーションは射影入力の末尾 16 位置と、attention に使うプロンプト全体の K/V および数点の末尾値である。1 ポーズあたりの追加線形演算はトークンごとに $O(\sum_m R(d_{in,m}+d_{out,m}))$。基底作成時の K/V 演算はプロンプト長に比例する。既定の学習設定では最大 12 ポーズ × 10 入力行 × 256 トークンを 1 バッチに入れ、語彙 logits は採点する位置を 128 個ずつ処理する。係数とモデル重みはいずれも逆伝播で更新しない。

## データ契約と学習目的

バンクの 1 行は `id`、`task_type`、`gold`（0 始まりの選択肢番号）、`sequences` を持つ。各要素は `[token_ids, cut]`。全選択肢の `cut` と `token_ids[:cut]` が一致し、全選択肢に採点する継続部分が存在することを確認する。`.idx` は little-endian の 64 bit バイトオフセットである。バンク、manifest、MiniCPM5-1B の `tokenizer.json` の SHA-256 は `3e065a558a034185fe299917b398685c1facd0169a9eea1e629eb30c171fed81` で一致する。Qwen にはそのモデルの tokenizer で評価問題を入力する。

| 採用バンク | 型と選択肢数 | 基底用プロンプトの境界 |
| --- | --- | --- |
| `sciq`, `race`, `stem_medmcqa` | `mc_letter`、4 | 選択肢リストを除いた問題・文脈と `Answer:` |
| `qasc`, `wino` | `mc_cont`、8 / 2 | 共通 `cut` |
| `boolq`, `mnli`, `anli` | `binary`、2 / `mc_label`、3 / 3 | ラベル列を除いた文脈と `Answer:` |
| `gsm_contrast`, `math_contrast` | `cot_contrast`、2–3 | 最初の `Answer:` まで。共有 prefix 内の解答途中の推論を除く。 |

採点は元の `cut` から行い、基底用のトークン列は上表の境界までに限定する。`stem_nemotron_mc` は 2 行、`cloze` は 1 候補で `gold` がないため、均等な対比データの構成から外した。数学バンクは GSM train と NuminaMath を識別できる ID 系列だけを採用する。ARC、OpenBookQA、HellaSwag、SWAG は全 split を採用元から除外する。加えて、キャッシュ済みの ARC・OpenBookQA・HellaSwag の本文とリポジトリに固定された SWAG の train/test のプロンプトを正規化し、採用候補の prefix に含まれる完全一致を除く。これは出典と完全一致の監査であり、別出典の言い換えは残り得る。 [バンクローダーと評価セットの固定値](../src/dwc_v2_data.py)

1 バンクにつき学習 256 行、holdout 6 行、tuning 4 行を選ぶ。ID と正規化した基底用プロンプトの重複を全バンク・全 split で除く。各候補の最大長は 256 トークンで、全 10 バンクから条件を満たす 266 行を確保した。データ分割と学習の順序はポリシー seed によらず固定する。Stage A の学習は 10 バンクから順番に 600 問を取り出し、各バンク 60 問（10.0%）を使う。holdout は計 60 問、tuning は計 40 問である。実行時に採用比率、除外数、データ fingerprint を表示する。

選択肢 $j$ の継続部分の平均トークン NLL を $L_j$、正解を $y$ とし、マージン $m(c)=\min_{j\ne y}L_j(c)-L_y(c)$ を用いる。選択は最小 NLL の添字とし、同値の場合は先頭の選択肢を採用する。凍結時からのマージン改善に、滑らかな正誤境界項と、誤答から正解へ変わると加点し逆の変化で減点する離散項を加える。

$$
F(c)=m(c)-m(0)+0.25[\sigma(m(c)/0.2)-\sigma(m(0)/0.2)]
+0.25[\mathbf{1}_{correct(c)}-\mathbf{1}_{correct(0)}]-0.5\,\mathrm{KL}(p_0\Vert p_c).
$$

KL は独立した短いアンカー 2 本の最終位置で平均する。候補とアンカーはポーズごとに同じバッチで採点する。学習報酬は第 1 ポーズの $0.6F(c_{B=0})$ と、6 クエリ中の incumbent の $0.4F(c^*)$ の和である。3 つの重み行列を $\mathcal{N}(0,0.08^2)$、バイアスを 0 で初期化する。1 generation あたり 12 組の antithetic ES に同じ 5 問と対内で同じ探索乱数を与える。候補 24 個を `pose_batch=12` で処理するため、1 問の探索 1 ステップを decoder 2 回で採点する。$\sigma_{ES}=0.05$。ES 推定勾配を L2 ノルム 1 に clip し、Adam（LR 0.02、$\beta=(0.9,0.999)$、$\epsilon=10^{-8}$、L2 係数 0.005）に渡す。120 generations の学習中、generation 1 と 10 の倍数で holdout 60 問を採点し、最良チェックポイントを選ぶ。

`best.pt` と `final.pt` は同じディレクトリに原子的に書く。schema 2 は 757 パラメータのポリシー、Adam、generation、`active_fraction` を含む実効設定、ablation、best score、探索 RNG と CPU/Python RNG を記録する。GPU 実行時はデバイスの RNG も保存する。次のデータ位置は `generation × problems_per_gen` で復元する。学習の再開と評価には schema 2 のチェックポイントを使い、再開時はデータ fingerprint と実行設定を照合する。 [学習と保存の実装](../src/dwc_v2_training.py)

## Stage A · seed 42 の Go/No-Go

| 工程 | 固定条件 | decoder 呼び出し計画 |
| --- | --- | ---: |
| 学習 | 120 generations、毎回 5 問、24 ポリシー、$B_{train}=6$ | 8,400 |
| Holdout | 60 問を 13 回、$B_{train}=6$ | 6,240 |
| 比較手法の調整 | tuning split 40 問、2 試行、$B=10,20$。各手法 4 設定 | 6,480 |
| Tier 1 | 固定 2,672 問、凍結・DWC-v1・DWC-v2 を対応付けて採点 | 10,688 |
| Tier 2 | SWAG 20 と Tier 1 各タスクで凍結時に不正解の先頭 32 問、計 116 問。各 4 試行で $B=10,20$ | 9,320 |

Stage A 全体で 41,128 回のバッチ化された decoder 呼び出しを予定する。Tier 2 では公式タスクのプロンプト観測と凍結時の採点を Tier 1 と共有し、SWAG 20 の準備 40 回を別途数える。GPU 所要時間は Stage A の実測で確認する。Tier 2 の 32 問は予備実験用の固定抽出数で、既存評価の最大 200 問/タスクに揃えた確認は Stage B で行う。 [既存評価と採点](../results/dwc_unified_two_tier.json) · [評価器](../src/eval_dwc_v2.py)

Tier 1 は公式データの revision と順序付き `(ID, prompt, gold, choices)` の SHA-256 を固定する。3 手法の正誤、誤答→正解・正解→誤答の件数、マージン、gold NLL、anchor KL を問題ごとに出力する。主指標は 2,672 問の micro accuracy とし、各タスク内で再標本化する paired bootstrap 95% CI を用いる。DWC-v1 は固有の基底と seed 42 の既存チェックポイントを使う。

Tier 2 は 4 手法に同じ Predictive Contrast Basis、係数制約、選択肢、凍結時の基準点、試行ごとの乱数表を適用する。評価器から渡す値は $m(c)-m(0)$ の 1 スカラーである。正解を参照する verifier のシミュレーションで、汎用的なラベルなし推論とは条件が異なる。DWC-v1 には同じプロンプトから取った旧センサーを入力し、旧ポリシーの係数を新基底へ適用する。単一スカラーを最小化形式へ符号反転し、旧ポリシーの KL 補助入力は 0 に固定する。$B=10$ と $B=20$ は最大 20 クエリの同じ軌跡から取り出すので、旧ポリシーの時間特徴も horizon 20 の設定を共有する。

1 クエリは 1 ポーズにおける全選択肢の採点である。プロンプト観測と凍結時の採点は共通の準備として別計上する。試行を束ねるため、クエリ数、採点したポーズ数、物理的な decoder 呼び出し数、入力行数を記録する。Elitist (1+1)-ES は $B$ 個の候補、Two-Point SPSA は $B/2$ 回の ± ペアを評価する。SPSA の返却点は凍結点または観測済みの ± 点の最良点である。調整は ES radius `{.10, .20, .35, .50}`、SPSA step `{.25, .50}` と perturbation `{.10, .20}` の直積。両予算にわたる平均訂正率を最大化し、同値は平均マージン改善で決める。

### 判定

| 条件 | Go の下限 |
| --- | --- |
| Tier 1 の主効果 | DWC-v2 の micro accuracy が凍結モデルと DWC-v1 の双方を **1.0 ポイント以上**上回り、双方との paired 95% CI の下限が 0 より大きい。 |
| Tier 1 のタスク別 | 凍結モデルに対する低下がいずれのタスクでも **1.0 ポイント以内**。 |
| Tier 2 の主効果 | 公式タスク 96 問の平均訂正率で、DWC-v1・Elitist (1+1)-ES・SPSA の最高値に対して **$B=10$ で +5 ポイント、$B=20$ で +2 ポイント**以上。 |
| SWAG 20 の確認 | 両予算で最高の比較手法との差が **−5 ポイント以上**。固定集合の結果を別掲する。 |
| 実験の成立条件 | Tier 1 が 2,672 問、Tier 2 が 116 問で、全 arm の項目順・クエリ台帳・checkpoint と tuning の記録が揃う。 |

全条件を満たしたときだけ Stage B に進む。性能条件を一つでも満たさない場合は No-Go とする。未完了や採点不一致は判定保留とし、欠けた結果を補ってから適用する。Tier 2 の pilot は効果量で判定し、各対照との paired CI も併記する。CI と seed 間変動による確認は Stage B で行う。

### 実行入口

`DWC_MINICPM_DIR` は指定 revision のローカルスナップショット、`DWC_BANK_DIR` は対比バンクの `banks` ディレクトリを指す。公式データは固定 revision のローカルキャッシュから読む。以下の GPU コマンドは 3090 が空いた実験時に直列で実行する。

```bash
python -m src.dwc_v2_controller --device cuda --seed 42 \
  --model-dir "$DWC_MINICPM_DIR" --bank-dir "$DWC_BANK_DIR" \
  --out-dir results/dwc_v2_seed42

python -m src.eval_dwc_v2 --device cuda --trials 2 \
  --model-dir "$DWC_MINICPM_DIR" --bank-dir "$DWC_BANK_DIR" \
  --tune-output results/dwc_v2_seed42/tuning.json

python -m src.eval_dwc_v2 --device cuda --model-dir "$DWC_MINICPM_DIR" \
  --checkpoint dwc_v2=results/dwc_v2_seed42/best.pt \
  --legacy-checkpoint dwc_v1=results/dwc_seed42/best.pt \
  --tuning-json results/dwc_v2_seed42/tuning.json \
  --out-json results/dwc_v2_seed42/stage_a.json
```

引き続き同じ設定で学習する場合は、同じコマンドに `--resume .../final.pt --generations <保存済み generation より大きい値>` を渡す。

## Stage B · 再現性・因果対照・転移

- **3 seed。** Stage A の seed 42 を含め、seed 101 と 202 を追加する。チェックポイント選択、データ順、学習予算、調整済みの探索設定を固定する。Tier 1 は同じ 2,672 問、Tier 2 は各公式タスクで凍結時に不正解の先頭 200 問と固定 SWAG 20 を用いる。`--tier2-items 200` と複数の `--checkpoint` で同じ評価内に束ねる。seed 別の効果、3 seed の平均と標本標準偏差、項目対応の CI を示す。
- **因果対照。** seed 42、同じ乱数・データ・学習・推論予算で下表の arm を再学習する。基底とセンサーの比較では B=0 を、探索の比較では B>0 をまず見る。効果量に加え、誤答→正解と正解→誤答、マージン、gold NLL、KL を確認する。
- **Zero-shot transfer。** MiniCPM5-1B で選んだ seed 42 の `best.pt` と tuning JSON を固定し、`--model qwen25_1_5b`、`--model qwen25_3b` で実行する。各モデル自身の tokenizer とプロンプトから基底を構成する。Tier 1 は同じ 2,672 問、Tier 2 は各凍結モデルで不正解の先頭 32 問/タスクと SWAG 20 とする。凍結モデルおよび同基底の探索法との比較を各モデル内で報告する。

| `--ablation` | 全構成から変える要素 | 主比較 |
| --- | --- | --- |
| `gain-only` | 3 本の出力方向に $\operatorname{unit}(Wv_k)$ を使う | Tier 1 accuracy / margin |
| `no-predictive-sensors` | entropy、logit gap、$u_k$ と第 1 対比への cosine を 0 にする | Tier 1 accuracy / margin |
| `gold-nll` | 報酬を gold NLL 改善 − KL 罰則に戻す | Tier 1 accuracy / gold NLL の乖離 |
| `dense-no-credit` | 同じ MLP の初期ポーズから、ゲートとトレースを使わず全モジュールを探索する | Tier 2 $B=10,20$ の訂正率 / margin |

Stage B の各 arm は Stage A と同じコマンドの出力先を個別に設定し、対象の seed または `--ablation` を指定する。前 3 対照の評価は `--tier1-only`、探索対照は `--tier2-only` で対象の tier に絞れる。局所センサーと基底は相互に作用するため、各対照の差は他の構成を固定した介入の効果として扱う。

## CPU 検証の再現

```bash
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python -W error -m src.dwc_v2_controller --cpu-smoke-test \
  --model-dir "$DWC_MINICPM_DIR" --bank-dir "$DWC_BANK_DIR"
```

CPU テストは警告をエラー扱いにして完走した。MHA と指定 3 モデルと同じ GQA 投影幅を持つランダム初期化モデルで、軸の直交性、判定位置の射影と更新ノルムを確認した。MHA の第 1 generation では、Adam に渡す ES 推定勾配の L2 ノルムは 0.0153378 で、3 つの重み行列すべてで非ゼロだった。24 候補は探索 1 ステップあたり decoder 2 回で採点した。探索モジュール数は 168、196、252 に対してそれぞれ 42、49、63 だった。 [CPU テスト](../src/dwc_v2_smoke.py)

正規化と attention の解析式を有限差分で確認し、候補差し替え時の基底の同一性、凍結状態のバイト一致、順伝播失敗時の hook 解除、ラベルなし生成も確認した。4 手法の $B=20$ は 3 試行で 60 ポーズを採点し、`pose_batch=2` で実 decoder 呼び出しは 40 回だった。2 generation から 3 への再開は連続実行と `theta`、Adam、RNG、保存状態が一致した。 [CPU テスト](../src/dwc_v2_smoke.py)

選んだ 10 バンクの 2,660 行は ID と正規化プロンプトがすべて一意だった。600 回の学習抽出のうち各バンクは 60 回（10.0%）を占め、読み込んだ候補のうち 5 件をベンチマーク本文との完全一致で除外した。固定 2,672 問は 3 tokenizer で読み込めた。MiniCPM5-1B の旧採点境界との差分は 0 件だった。 [バンクローダーと固定評価セット](../src/dwc_v2_data.py) · [実装差分](PARENT_CHANGES.md)
