# Decentralized Weight Control v2.1 の設計と実験計画

Decentralized Weight Control（DWC）は、凍結した言語モデルの線形層に、入力ごとに選んだ低ランク更新を適用する。$B=0$ ではプロンプトから求めた更新で選択式の正答率を測る。スカラー評価を得られる $B>0$ では、同じ基底と同じ評価回数で探索する手法と誤答訂正率を比較する。DWC-v2.1 は基底を作る入力と採点の共通 prefix をそろえ、2 種類のプロンプト形式と 2 種類の評価関数を用いる。学習する変数は全モジュールで共有する 757 個のポリシーパラメータである。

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

予測対比方向と局所特徴を入力に、正解マージンを学習目的に使うことで、選択肢の順位の改善を試みる。探索では、各クエリで限られた数のモジュールだけを変える。対照実験で、同じ係数空間と評価予算を使う探索法に対する訂正率と KL の差を測る。

## 基底と制御のインターフェース

`BasisProvider.capture(prompt_ids, choice_tokens=...)` は 1 件のプロンプトを受け取る。文字選択式では、入力に表示した選択肢のラベルに対応するトークン ID も渡す。返す `LocalBasis` は、各線形層の $U_m\in\mathbb{R}^{d_{out}\times R}$、$V_m\in\mathbb{R}^{d_{in}\times R}$、スケール $s_m\in\mathbb{R}^R$、正規化済み局所特徴 $S_m\in[-1,1]^{R\times16}$ を持つ。`DecentralizedController` は $S_m$、ポリシーパラメータ、探索時のノイズとスカラー評価を受け取る。`edit_basis` が実際のモジュールと基底を結び付け、順伝播の出力に $(xV_m\odot s_m\odot c_m)U_m^\top$ を加える。 [実装](../src/dwc_v2_controller.py)

テキスト生成では、制御の入口にプロンプトを 1 件渡し、固定した初回ポーズを生成の順伝播に適用できる。

```python
basis = provider.capture(prompt_ids)
pose = controller.reflex(basis.features, theta)
with edit_basis(basis) as editor:
    editor.coefficients = pose.to(model.lm_head.weight.dtype)
    output_ids = model.generate(input_ids=prompt_ids, max_new_tokens=32)
```

### Predictive Contrast Basis

プロンプトの順伝播 1 回で、最終位置の隠れ状態、最終正規化の入力、各モジュールの入出力を取得する。文字選択式では全ラベルを最終位置の logit の降順に並べ、その他の入力では語彙の上位 8 トークンを選ぶ。これを $t_1,\dots,t_K$ とし、$a_j$ を対応する読み出し重みとする。$a_1-a_2$ と $a_1-\sum_{j=2}^{K}\operatorname{softmax}(\ell_{2:K})_j a_j$ の 2 方向を最終正規化の入力へ写し戻し、単位ベクトル $d_1,d_2$ とする。RMSNorm では $g=\gamma\odot d$、$r=\sqrt{\operatorname{mean}(x^2)+\epsilon}$ とおくと、転置 Jacobian 積は $[g-x(x^\top g)/(d_{model}r^2)]/r$ になる。LayerNorm では $x,g$ を中心化して同様に計算する。 [RMSNorm の原著](https://arxiv.org/abs/1910.07467)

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

$B=0$ では探索時特徴を 0 にして `0.35*tanh(initial)` を 1 回返す。$B>0$ ではこの係数ベクトルを第 1 クエリとし、以降は各軸のドリフト、探索幅、トレース係数をポリシーから得る。探索幅は出力 $s$ から $0.08+0.72\,\operatorname{sigmoid}(s)$ で求める。ゲート、トレース、Gumbel ノイズから求めた優先度の上位 $k=\max(1,\min(M,\operatorname{round}(0.25M)))$ モジュールだけを現在の最良候補から動かす。$M$ は対象モジュール数で、割合は `--active-fraction` で指定する。評価差を $\Delta f=f(c')-f(c^*)$ とし、方向トレースは $e\leftarrow0.8e+0.2(c'-c^*)\tanh(\Delta f/0.2)$ で更新する。評価が改善した候補を新しい最良候補に採用する。

係数を $[-2.5,2.5]$ に制限する。モデルの本体と正規化・マスク・Attention kernel は既存の decoder で実行する。局所線形化とセンサーは FP32、3090 での順伝播は BF16、スコアと Adam は FP32 とする。基底の利得とセンサーに使う薄い積 $W[e_0,V]$ は重みの dtype で計算する。記録したアクティベーションは射影入力の末尾 16 位置と、attention に使うプロンプト全体の K/V および数点の末尾値である。1 ポーズあたりの追加線形演算はトークンごとに $O(\sum_m R(d_{in,m}+d_{out,m}))$。基底作成時の K/V 演算はプロンプト長に比例する。既定の学習設定では最大 12 ポーズ × 10 入力行 × 256 トークンを 1 バッチに入れ、語彙 logits は採点する位置を 128 個ずつ処理する。係数とモデル重みはいずれも逆伝播で更新しない。

## データと学習目的

バンクの各行は `id`、`task_type`、`gold`（0 始まりの選択肢番号）、`sequences` を持つ。各選択肢は `[token_ids, cut]` の組である。共通 prefix は `sequences[0][:cut]` で、全選択肢がその後に採点対象のトークンを持つ。基底にもこの共通 prefix を使う。表示された選択肢、候補ラベルの一覧、採点開始位置までの共有推論文を含む。正解番号は採点と学習報酬に使い、文字選択式の基底には全候補のラベルを同じ条件で渡す。`.idx` は little-endian の 64 bit バイトオフセットである。バンクに付属する tokenizer とモデルの `tokenizer.json` を、manifest に記録した MiniCPM5-1B の SHA-256 と照合する。 [バンクローダー](../src/dwc_v2_data.py)

| 採用バンク | 採点形式と選択肢数 |
| --- | --- |
| `sciq`、`race`、`stem_medmcqa` | 文字選択式、4 |
| `qasc`、`wino` | 継続文、8 / 2 |
| `boolq`、`mnli`、`anli` | 分類ラベル、2 / 3 / 3 |
| `gsm_contrast`、`math_contrast` | 共有推論文に続く候補、2–3 |

`EXCLUDED` とバンクごとの ID の接頭辞で出典を確認し、ARC、OpenBookQA、HellaSwag、SWAG を採用元から除外する。キャッシュに固定されたデータと SWAG の固定集合から、23,651 種の正規化した問題文・文脈を照合対象とする。共通 prefix 内に正規化後の問題文全体が一致する候補を除外する。監査の範囲は出典と完全一致である。 [除外条件](../src/dwc_v2_data.py)

1 バンクにつき学習 256 件、holdout 10 件、探索設定の調整用に 6 件を選ぶ。最長系列は 256 トークンで、ID と正規化した共通 prefix は全 10 バンク・全 split にわたって一意である。学習は各バンクから順番に取り出し、250 generations で 1,250 件、各バンク 125 件を使う。holdout は計 100 件、調整用の分割は計 60 件である。分割と学習順はポリシー seed から独立しており、実行ログにデータの SHA-256 と除外件数を記録する。

選択肢 $j$ の採点区間の平均トークン NLL を $L_j$、正解を $y$ とし、正解マージンは $m(c)=\min_{j\ne y}L_j(c)-L_y(c)$ とする。予測は最小 NLL の選択肢とし、同値の場合は先頭を採用する。学習報酬 $F(c)$ は、凍結時からのマージン改善、正誤境界付近の滑らかな報酬、正誤が変わったときの離散報酬、アンカー分布の KL 罰則を合わせた値である。

$$
F(c)=m(c)-m(0)+0.25[\sigma(m(c)/0.2)-\sigma(m(0)/0.2)]
+0.25[\mathbf{1}_{correct(c)}-\mathbf{1}_{correct(0)}]-0.5\,\mathrm{KL}(p_0\Vert p_c).
$$

KL は独立した短いアンカー 2 本の最終位置で平均する。学習では初回提案を $0.6$、6 クエリ後の最良候補を $0.4$ で重み付けした $F$ を使う。3 つの重み行列を $\mathcal{N}(0,0.08^2)$、バイアスを 0 で初期化する。各 generation で 5 問を使い、12 組の antithetic ES 候補を対内で共通の探索乱数により採点する。候補 24 個は `pose_batch=12` で処理する。$ \sigma_{\rm ES}=0.05$、推定勾配の L2 ノルム上限は 1、Adam の学習率は 0.02、$\beta=(0.9,0.999)$、$\epsilon=10^{-8}$、L2 係数は 0.005 とする。generation 1 と 10 の倍数で holdout を評価し、同じ $0.6/0.4$ の重み付き報酬でチェックポイントを選ぶ。

`best.pt` と `final.pt` は原子的に書き込む。schema 3 にはポリシーの全パラメータ、Adam の状態、generation、データとモデルの識別情報、実行設定、最良の選択スコア、探索・Python・Torch CPU の乱数状態を保存する。CUDA で実行した場合は使用デバイスの乱数状態も保存する。再開時は実行設定とデータの SHA-256 を照合し、次のデータ位置を `generation × problems_per_gen` から復元する。v2.0 の schema 2 は読み込み時に拒否する。 [学習と保存](../src/dwc_v2_training.py)

## Stage A の結果

seed 42 の v2.0 では、60 問の holdout で凍結モデルが 55.0%、generation 120 の $B=0$ が 63.3% だった。選択スコアは generation 1、40、120 でそれぞれ 0.530、0.610、0.939 だった。公式データから固定した 2,672 問では、継続文形式の micro accuracy が凍結モデルの 38.66% に対し 38.55% だった。v2.1 では学習を 250 generations に増やし、文字選択式でも正答率を測る。 [Stage A の学習ログ](../results/dwc_v2_seed42/train.log) · [Stage A の評価](../results/dwc_v2_seed42/stage_a.json)

旧 DWC-v1 の HellaSwag 200 問での訂正率は $B=10,20$ の順に 13.0%、22.2% だった。Stage A の HellaSwag 32 問では v2.0 が 53.1%、76.6%、固定 SWAG 20 では 93.8%、98.8% だった。旧評価と Stage A では、項目の抽出、係数基底、探索方策、verifier の報酬が異なる。基底の寄与は同一条件の `gain-only` 対照で測る。 [旧評価](../results/dwc_unified_two_tier.json) · [Stage A の評価](../results/dwc_v2_seed42/stage_a.json)

| Stage A の手法 | 公式データ 96 問の訂正率 $B=10/20$ | 平均 anchor KL $B=10/20$（nats） |
| --- | ---: | ---: |
| DWC-v2.0 | 42.7% / 64.1% | 0.29 / 0.61 |
| DWC-v1（予測対比基底） | 46.9% / 60.4% | 0.74 / 1.77 |
| Elitist (1+1)-ES（半径 0.50） | 52.9% / 69.5% | 1.08 / 1.76 |
| Two-Point SPSA | 47.7% / 70.1% | 2.31 / 3.20 |

Stage A では DWC-v2.0 のオフライン学習に KL 罰則を用い、Tier 2 の全手法にはマージン改善だけを返した。この条件では比較法がより高い訂正率と KL を示した。OpenBookQA の $B=20$ では SPSA の KL は 6.11 nats だった。v2.1 は KL 罰則付きとマージンのみの verifier で探索設定をそれぞれ選び、各条件の訂正率と KL を報告する。 [Stage A の評価と調整結果](../results/dwc_v2_seed42/stage_a.json)

## v2.1 の評価

### Tier 1 · プロンプト形式ごとの正答率

ARC-Challenge test 1,172 問、OpenBookQA test 500 問、HellaSwag validation の固定先頭 1,000 問で、同じ 2,672 ID、選択肢順、正解番号を使う。データセット revision と順序付き `(ID, prompt, gold, choices)` の SHA-256 は形式ごとに検証し、JSON に記録する。 [固定データとチェックサム](../src/dwc_v2_data.py) · [HellaSwag データセットカード](https://huggingface.co/datasets/Rowan/hellaswag/blob/218ec52e09a7e7462a5400043bb9a69a41d06b76/README.md)

| `--prompt-format` | 入力と採点 |
| --- | --- |
| `mc_letter`（既定） | 問題または文脈に `A. ...` から順に選択肢を表示し、`Answer:` で終える。`' A'`、`' B'` など、各選択肢を表す 1 トークンを採点する。ARC-Challenge の例外は 3 択が 4 問、5 択が 3 問で、選択肢数を保つ。 |
| `continuation` | DWC-v1 と Stage A の比較に用いたプロンプトと継続文をそのまま使い、継続部分の平均トークン NLL で採点する。 |

文字選択式の `選択肢一覧 → Answer: → 文字トークン` という構成は MMLU の採点形式に沿う。継続文の条件では保存済みの DWC 評価を再現する。例えば HellaSwag の prompt はデータセットにある `ctx` を使い、上流の lm-evaluation-harness は活動名を加えて文脈を整形する。 [MMLU の実装](https://github.com/hendrycks/test/blob/master/evaluate.py) · [lm-evaluation-harness の HellaSwag 整形](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/hellaswag/utils.py)

凍結モデル、DWC-v1、DWC-v2.1 を全件で比較する。DWC-v1 は固有の基底と歴史的なチェックポイントを使う。主指標は micro accuracy とし、各タスク内で再標本化する paired bootstrap の 95% CI を報告する。各項目について正誤、誤答訂正、正答から誤答への変化、マージン、正解 NLL、anchor KL を記録する。

### Tier 2 · 同じ探索予算での誤答訂正

プロンプト形式ごとに、凍結時に不正解の先頭 100 問を各タスクから抽出する。主集計は 300 問で、継続文形式に固定した SWAG 20 を別掲する。各条件の手法は同じ項目、凍結時の基準点、予測対比基底、係数制約、試行ごとの乱数表を共有する。正解番号を使う verifier が、各クエリで次の 1 スカラーを返す。

$$
f_\lambda(c)=m(c)-m(0)-\lambda\,\mathrm{KL}(p_0\Vert p_c).
$$

- **Trust-Region Guided Control** は `--kl-penalty 0.5` を使う。アンカー KL をソフト罰則として扱う。
- **Unconstrained Margin Guided Control** は `--kl-penalty 0.0` を使う。KL を記録し、訂正率との関係を比較する。

DWC-v2.1 と DWC-v1 の学習済みポリシーは両条件で固定する。DWC-v1 には同じプロンプトで取得した旧特徴を入力し、予測対比基底に係数を適用する。旧ポリシーが最小化する値として $-f_\lambda(c)$ を渡し、その KL 補助入力は 0 に固定する。試行ごとに、凍結点と観測済みの候補から同じ $f_\lambda$ で最良点を選ぶ。

Elitist (1+1)-ES は半径 `{0.10, 0.20, 0.35, 0.50}`、Two-Point SPSA はステップ幅 `{0.25, 0.50}` と摂動幅 `{0.10, 0.20}` の直積から設定を選ぶ。調整用の 60 問と両予算で最良点の平均 $f_\lambda$ を最大にし、同値の場合は訂正率で決める。調整 JSON には $\lambda$、データ、予算、全設定のマージン改善と KL を記録する。比較には同じ $\lambda$ の JSON を渡す。調整済み ES に加え、半径を 0.20 に固定した `elitist_es_kl_matched` を毎回実行する。各手法の訂正率と実測 KL を同時に報告し、KL の近さは観測値で判断する。 [評価と探索設定の調整](../src/eval_dwc_v2.py)

1 クエリは 1 係数ベクトルで全選択肢を採点する操作である。ES は $B$ 候補、SPSA は $B/2$ 組の正負の摂動を評価する。$B=10$ と $B=20$ は 20 クエリの同じ軌跡から取り出す。共通のプロンプト観測と凍結時の採点は別計上する。試行をバッチ化するため、採点した係数ベクトル数、decoder の実呼び出し数、入力行数を記録する。

### 実行条件

| 工程 | 既定条件 | decoder 呼び出し数 |
| --- | --- | ---: |
| 学習 | 250 generations、毎回 5 問、24 候補、$B_{\rm train}=6$ | 17,500 |
| Holdout | 100 問を 26 回、$B_{\rm train}=6$ | 20,800 |
| 探索設定の調整 | 60 問、2 手法に各 4 設定、$B=10,20$ | 9,720 / verifier |
| Tier 1 | 2,672 問、凍結モデル・DWC-v1・DWC-v2.1 | 10,688 / 実行 |
| Tier 2 | 320 問、5 比較条件、各 4 試行、$B=10,20$ | 32,040 / 実行 |

同じ実行の Tier 1 と Tier 2 は公式データの準備を共有する。Tier 2 の呼び出し数には SWAG 20 の準備 40 回を含む。RTX 3090 の学習計画では 55–65 分を目安とする。これは Stage A の世代時間に基づく見積もりで、v2.1 の実測は今後の比較で記録する。

`DWC_MINICPM_DIR` は指定 revision のモデル、`DWC_BANK_DIR` は対比バンクの `banks` を指す。公式データは固定 revision のローカルキャッシュから読む。以下は 1 枚の GPU で順に行う実験のコマンドである。

```bash
run=results/dwc_v21_seed42
python3 -m src.dwc_v2_controller --device cuda --seed 42 \
  --model-dir "$DWC_MINICPM_DIR" --bank-dir "$DWC_BANK_DIR" --out-dir "$run"

for kl in 0.5 0.0; do
  python3 -m src.eval_dwc_v2 --device cuda --trials 2 --kl-penalty "$kl" \
    --model-dir "$DWC_MINICPM_DIR" --bank-dir "$DWC_BANK_DIR" \
    --tune-output "$run/tuning_kl$kl.json"

  for prompt_format in mc_letter continuation; do
    python3 -m src.eval_dwc_v2 --device cuda --model-dir "$DWC_MINICPM_DIR" \
      --checkpoint "dwc_v2_1=$run/best.pt" \
      --legacy-checkpoint dwc_v1=results/dwc_seed42/best.pt \
      --prompt-format "$prompt_format" --kl-penalty "$kl" \
      --tuning-json "$run/tuning_kl$kl.json" \
      --out-json "$run/${prompt_format}_kl$kl.json"
  done
done
```

同じ設定で学習を延長する場合は `--resume "$run/final.pt" --generations <保存した generation より大きい値>` を渡す。

## Stage B · seed 間再現性・因果対照・転移

- **Seed 間再現性。** v2.1 を seed 42、101、202 で学習する。データ、実行条件、探索設定は seed 間で固定する。Tier 1 は固定 2,672 問を使い、Tier 2 は各条件で同じ 300 問と SWAG 20 を使う。`--checkpoint` を複数指定して評価し、seed ごとの効果、3 seed の平均と標本標準偏差、項目対応の CI を示す。
- **因果対照。** seed 42 と同じデータ・乱数・学習予算・評価予算で以下の構成を再学習する。基底、特徴、学習信号の比較ではまず $B=0$ の正答率を測る。探索の比較では $B=10,20$ の訂正率と KL を測る。
- **Zero-shot transfer。** MiniCPM5-1B で得た `best.pt` と verifier ごとの調整 JSON を使い、`--model qwen25_1_5b` と `--model qwen25_3b` を実行する。各モデルの tokenizer とプロンプトで基底を構成する。Tier 2 は各モデルの凍結時誤答から抽出し、同じモデル内で各手法を比較する。

| `--ablation` | 変える要素 |
| --- | --- |
| `gain-only` | 3 本の出力方向に $\operatorname{unit}(Wv_k)$ を使う。 |
| `no-predictive-sensors` | entropy、logit gap、$u_k$ と第 1 対比への cosine を 0 にする。 |
| `gold-nll` | 学習報酬を正解 NLL の改善から KL 罰則を引いた値にする。 |
| `dense-no-credit` | ゲートと方向トレースを使わず、全モジュールを探索する。 |

対照実験は出力先を個別に指定する。`--tier1-only` と `--tier2-only` で対象の評価を選べる。

## CPU 検証の再現

```bash
CUDA_VISIBLE_DEVICES="" python3 -W error -m src.dwc_v2_controller --cpu-smoke-test \
  --model-dir "$DWC_MINICPM_DIR" --bank-dir "$DWC_BANK_DIR"
```

CPU テストではリアルバンク各 272 件、計 2,720 件で ID と共通 prefix の重複がなく、23,651 種の保護対象を照合した。5 件をベンチマーク本文との完全一致で除外した。3 tokenizer で固定 2,672 問を両形式で読み込み、項目順と正解番号の一致および文字選択式の 1 トークン採点を確認した。

合成モデルでは両 verifier での調整と探索、5 比較条件の予算、schema 2 の読み込み拒否を確認した。generation 2 から 3 に再開した結果は連続実行と一致し、ポリシーパラメータ、Adam、乱数状態をバイト単位で照合した。MHA と 3 モデルの投影幅を持つ GQA で、基底の直交性、正解番号に対する基底の不変性、モデル重みの不変性を確認した。 [CPU テストの実装](../src/dwc_v2_smoke.py)
