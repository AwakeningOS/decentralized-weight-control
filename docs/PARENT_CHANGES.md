# DWC-v1 から DWC-v2 への変更

比較元は `src/dwc_controller.py` の DWC-v1 と、MiniCPM5-1B revision `777abd79fbb0d0d60c7c7b6d69d3f2c904b2f987` で学習した seed 42 の generation 300 `best.pt` である。比較元の設定はチェックポイントから読み戻した。DWC-v2 の各値は Stage A の実行設定を示す。 [seed 42 のチェックポイント](../results/dwc_seed42/best.pt) · [比較元の評価](../results/dwc_unified_two_tier.json)

| 領域 | DWC-v1 | DWC-v2 と変更理由 |
| --- | --- | --- |
| 構造・情報・勾配 | 各層 7 投影、階層スケール付き rank 3。出力方向は $\operatorname{unit}(Wv_k)$。7 静的特徴、10 動的特徴、状態 8、隠れ幅 16 の共有再帰ポリシー、1,108 パラメータ。 | 各層 7 投影の rank 3 更新を凍結モデルの出力に加える。判定位置、先行位置の平均、最終差分から直交化した入力フレームを Helmert 回転し、判定位置の射影を 3 軸で揃える。出力軸には $We_0$ と 2 本の予測対比を直交化して使い、$We_0$ の利得を基準に全軸をスケールする。静的 16 特徴と探索時の 4 特徴を幅 16 の 2 本の tanh 変換に入れ、要素ごとに乗算して 5 出力に写す（757 パラメータ）。プロンプト順伝播 1 回に `lm_head` の読出しと局所写像を加える。 |
| 初期化・探索 | $\theta$ の重み std 0.10、バイアス 0。密な Gaussian 摂動、深さ方向のメッセージ、incumbent への補間。 | 3 つの重み行列を std 0.08、バイアスを 0 で初期化する。ゲート、方向トレース、Gumbel ノイズの優先度で対象モジュールの 25% を探索する。選択数は MiniCPM5-1B で 42、Qwen2.5-1.5B で 49、Qwen2.5-3B で 63。初回ポーズは $0.35\tanh(\cdot)$、探索係数は ±2.5。 |
| Optimizer | FP32 Adam、LR 0.02、β=(0.9, 0.999)、ε=1e−8。`theta.grad` に 0.005 の L2 項。ランク化した対称差分、ES σ=0.05。 | Adam の単一パラメータグループ、LR、β、ε、ES σ を継承。報酬の対称差分を直接使い、推定勾配をノルム 1 に制限し、Adam の coupled weight decay 0.005 を適用する。 |
| 更新と選択間隔 | 保存された実設定は 4 問 × 16 組、10 クエリ、50 generation ごとに検証。1,000 generations を指定し、最良として generation 300 を保存。 | 1 generation あたり 5 問 × 12 組、6 クエリ。120 generations で 1,440 組の摂動方向を使う。検証は generation 1 と 10 の倍数。固定 LR、最大 12 ポーズごとにバッチ化し、候補 24 個を探索 1 ステップあたり decoder 2 回で採点する。Stage B の追加 seed も設定を揃える。 |
| 報酬 | gold NLL drop に $B=0$ の重み 1.5、guided の重み 1.0。アンカー末尾 8 位置の KL 罰則、初回ポーズの二乗罰則。holdout NLL/KL で選択。 | 全選択肢を使う決定マージンの増分と、滑らかな境界項・符号付き正誤反転・KL 罰則。学習と選択は $B=0$ に 0.6、guided に 0.4。KL は独立アンカー 2 本の最終 1 位置で計算し、候補と同じバッチに入れる。 |
| データ | 8 つのソースを回す継続テキスト学習、holdout 64 問、別の SWAG 20 で評価を記録。 | 型を検証した 10 の対比バンクから `train/holdout/tune` に分割。各バンク 256/6/4、候補長 256 以下。学習の 600 問は各バンクから 60 問ずつ取り出す。holdout は合計 60 問、tuning は合計 40 問。ベンチマーク出典と正規化本文の完全一致を除く。役割ごとの選択肢テキスト・ラベル列・解答途中の推論を基底用プロンプトから外す。 |
| 評価 | 旧 Tier 1 の凍結モデルと DWC-v1、旧 Tier 2 は gold NLL。SPSA は最終中心を別途採点。 | MiniCPM5-1B の同一 Tier 1 2,672 問と採点境界、複数手法の paired CI。Tier 2 は全手法が共有するマージン、予測対比基底、ノイズ、観測済みの incumbent。物理呼び出し数と採点ポーズ数を記録する。 |
| 数値・実行 | CPU FP32、GPU BF16、SDPA。旧評価は候補を別々にバッチ化。 | CPU FP32、GPU BF16、SDPA を使う。基底計算と採点は FP32、薄い積 $W[e_0,V]$ は重み dtype を使う。候補とアンカーを合わせて右 padding する。Stage A は decoder 呼び出しを 41,128 回計画し、GPU 所要時間は実行時に測る。 |
| 保存・再開 | `best.pt` と `final.pt` にポリシー・Adam・generation。探索 RNG は seed と generation から再初期化。 | `best.pt` と `final.pt` を原子的に保存する。757 パラメータと `active_fraction` を含む schema 2 の設定、Adam、generation、RNG、best score、ablation、データ fingerprint を使って再開する。出力先は `results/dwc_v2_seed42`。 |

既存比較コードには、1 回のプロンプト順伝播から旧センサーも観測する入口を加えた。旧投影の参照名、ログ文言、既定のモデル・チェックポイントパスを整理した。性能比較の手続きと v2 の ablation は設計書に記載している。 [設計と実験計画](DWC_V2_DESIGN_AND_PLAN.md) · [機械可読の差分](PARENT_CHANGES.json)

CPU テストでは、MHA と MiniCPM5-1B および 2 つの Qwen2.5 と同じ投影幅の GQA で判定位置の射影と更新ノルムを確認した。第 1 generation の ES 推定勾配は 3 つの重み行列すべてで非ゼロだった。疎な探索の選択数、24 候補のバッチ化、実データ 10 バンクの分割、4 手法のクエリ数、同一 RNG 軌跡での再開も検証した。GPU 所要時間と精度は Stage A/B で測る。 [CPU テスト](../src/dwc_v2_smoke.py)
