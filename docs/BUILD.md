# h3rust — MiniMax H3 Standalone Rust + CUDA C++20 Engine (RTX 5090 / 5070 Ti / 5060 Ti `sm_120a` & RTX 4090 `sm_89`)

Python・PyTorch・ComfyUI を外し、**Rust（edition 2024・外部クレート 0・LTO 有効）＋ CUDA C++20（`sm_120a` Blackwell / `sm_89` Ada 両対応ファットバイナリ）** で実装した MiniMax H3 推論エンジンです。
既存の ComfyUI 環境（`D:\AI\ComfyUI-h3test` / `D:\AI\MiniMax-H3`）のモデル重み（**INT8 ConvRot・公式 W6A8・W4A8**、およびローカル配置の **NVFP4 SVDQuant** を自動判別）を**読み取り専用**でそのまま利用します。

> **紹介・ComfyUI との比較ベンチマーク（動画・画像・グラフ付き）**：[日本語 (README_ja.md)](../README_ja.md) / [English (README.md)](../README.md)
>
> **全 CLI オプション・Manifest 仕様・目的別パラメーター早見表・16 GiB / 24 GiB GPU 実測ベンチ**は **[USAGE_GUIDE.md](../USAGE_GUIDE.md)** を参照してください。

## 主な最適化（RTX 5090 32 GiB / RTX 4090 24 GiB / RTX 5060 Ti・5070 Ti 16 GiB 対応）

- **16 GiB VRAM GPU（RTX 5060 Ti / 5070 Ti）フル自動対応＋多形式量子化自動判別**:
  - **Qwen3-VL-32B ダブルバッファ非同期オフロード**：VRAM 22 GiB 未満（または空き 19 GiB 未満）を自動検出し、空き VRAM に合わせて末尾 LM 層をピン留めホスト RAM へ自動退避（RTX 5060 Ti 16 GiB で `30 層常駐 + 20 層オフロード`、RTX 4090 / 5090 では `0 層オフロード` で無影響）。
  - **DiT 多形式自動判別＋形式別最適オフロード**：ComfyUI 標準 **INT8 ConvRot**（19.5 GiB）に加え、公式 ComfyUI **W6A8 ConvRot**（14.9 GiB、`--model ref2va-w6a8` / `setup_h3rust.bat --w6a8`）・コミュニティ **W4A8 ConvRot**・ローカル **NVFP4 SVDQuant** を自動判別してロード。LoRA マージ・ダブルバッファ非同期オフロードまで全形式で完全対応。
  - **RTX 5060 Ti 16 GiB 実機検証済み**：`E03-10`（141 コマ・`1280×704`・参照画像 3 枚＋141f プリビズ＋キー＋台詞 WAV＋Turbo LoRA＋プリセット B）を標準 INT8 で **261.0 秒（キャッシュ時 約 224 秒）**、OOM ゼロで完走。

- **行列計算**: ComfyUI と同じ INT8 ConvRot（256 次正則アダマール変換）のまま、CUTLASS INT8 TensorCore GEMM の EVT エピローグに `x_scale * (w_scale * gate)` 戻しと残差加算を融合（実効 **871–915 TOPS**）。
- **カーネル融合 + Blackwell PDL**: `RMSNorm + AdaLN + 256pt 正則アダマール + INT8 量子化` および `SwiGLU + 256pt 正則アダマール + INT8 量子化` を各 1 カーネルに融合し、Blackwell PDL（`griddepcontrol`）で起動待ちを隠蔽。
- **INT8 QK^T + FP8 (E4M3) PV ブロック疎 SageAttention2 + 動的 PV-Skip + Previz 時間帯疎マスク（案 3A）**:
  - ハードウェア PTX TensorCore（`mma.sync.aligned.m16n8k32` INT8 QK^T ＋ `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` FP8 PV）を **DiT 用 `head_dim=128`** と **Video VAE 用 `head_dim=64`** に分離実装（`sm_89` RTX 4090 / `sm_120a` RTX 5090 両対応）。
  - **ハイブリッド FP8/BF16 PV（既定 `--fp8-pv-step0`）**：最も重い Step 1（Dense Step 0）は高速な Smooth-V＋2 段 FP32 累積 FP8 PV（＋2 段階 CTA/Warp 動的 PV-Skip `--pv-skip -10.0`）で実行し、目・表情・輪郭を仕上げる Step 2〜3 は **厳密な BF16 PV（PV-Skip 無効）** で描画（`--fp8-pv` で全段 FP8、`--no-fp8-pv` で全段 BF16 へ切替可能）。
  - **厳密保護付き構造疎マスク＋Previz 時間帯（案 3A・既定 `--previz-band-sec 2.0`）**：`blk_meta == -2` により **全テキスト・全参照画像（最大 9 枚）・全キーフレーム（`AddGuide`）・全音声・短い参照動画** を `tau` 疎マスクでも **100% 強制保持** し、さらに生成側 Target Video の **前後 ±2 潜在フレーム（約 ±0.3 秒）** と **時刻一致プリビズ（±1 潜在フレーム）** も常時保持（表情遷移・瞬きでの目崩れを根本防止）。
  - **ComfyUI 完全互換初期ノイズ RNG（既定 `--torch-rng`）**：PyTorch CPU `MT19937` 互換の `TorchCpuRng` を既定採用（`--legacy-rng` で旧 SplitMix64 へ戻せます）。
- **Phase 1 コンディショニング 2 段ディスクキャッシュ（`--cond-cache-dir <dir>` / `H3_COND_CACHE_DIR`）**:
  - プロンプト・メディア指紋（サイズ＋更新時刻＋先頭末尾 64 KiB の SHA-256）・解像度・フレーム数でキー化したフル `PreparedCut` キャッシュ（`cond_<sha256>.h3pc`）により、**シード違い・LoRA 変更・ステップ変更のリテイク時は Video/Audio VAE Enc と Qwen3-VL-32B のロード自体を完全スキップ（Phase 1: `104〜147s → 0.07〜0.22s`）**。
  - プロンプト編集時や別カットでも共通のキャラクター参照画像・キーフレーム・長尺プリビズ動画を再利用するアセット別 Video VAE latent キャッシュ（`media_<sha256>.h3ml`）も併載。
- **LoRA**: デフォルトは INT8 重みに混ぜず **BF16 バイパス**（同一層に複数 LoRA がある場合はランク方向に結合して 1 回で計算、cuBLAS `beta=1.0` でインプレース加算）。`:merge` 指定で GPU 確率的丸めマージにも対応。
- **高速読み込み（Windows）**: スレッドごとに独立ファイルハンドルを開いて 8 並列読み込み + `4 × 2 GiB` ピン留めリングバッファで NVMe 読み込みと H2D DMA を重ね合わせ（19.53 GiB DiT を **1.65 秒 / 11.83 GiB/s** で VRAM 転送）。
- **VRAM エイリアシング＋長尺カット（最大 362 コマ・最大 262,144 トークン）対応**:
  - 通常カット（`S <= 48,000`・〜140 コマ）は `qkv_buf`/`mlp_fc1` および `sage_scratch`/`unrot_buf` の排他ライフタイム共有で最速実行（`1280×704・124 コマ + LoRA` をコールド **51.4 秒**）。
  - 長尺カット（`S > 48,000`・274〜362 コマ＋参照動画・参照画像フル搭載）では **8192 トークンチャンク化 MLP/射影＋4〜8 ヘッド分割 QKV/RoPE/SageAttention** に自動切替（124 コマ同一シード比較で **全画素 100.0000% 完全一致 / `PSNR = ∞ dB`** を確認済み）。
  - RTX 5090 / RTX 4090 長尺 362 コマ（15 秒・`1280×704`・参照画像 9 枚＋362f プリビズ＋キーフレーム 2 枚＋Turbo LoRA＋Express 3 回、`seq_len = 221,456`）実機比較：
    - **RTX 5090（32 GiB / `sm_120a`）**：DiT 3 段 **`597.9s → 429.0s`（1.39×・-169s）**、Phase 1 リテイク **`104.4s → 0.22s`**、Phase 1+2 合計 **`710.5s → 437.9s`（1.62×・4 分 33 秒短縮）**
    - **RTX 4090（24 GiB / `sm_89`・22 層オフロード）**：DiT 3 段 **`798.5s → 582.1s`（1.37×・-216s、最適化前 RTX 5090 の 597.9s より高速！）**、Phase 1 リテイク **`147.5s → 0.20s`**、Phase 1+2 合計 **`963.5s → 599.7s`（1.61×・6 分以上短縮）**
- **RTX 4090（24 GiB / `sm_89`）自動ダブルバッファ非同期レイヤーオフロード**:
  - VRAM 28 GiB 未満の GPU（RTX 4090 など）を自動検出し、DiT 50 層のうち末尾 22 層を 256B アラインのピン留めホスト RAM に配置、GPU 側 2 スロットのステージング領域へ `transfer_stream`（PCIe DMA）と `compute_stream` を CUDA Event で完全オーバーラップ実行（`--offload-layers <N>` または `H3_OFFLOAD_LAYERS=<N>` で手動調整可。RTX 5090 では自動的に `0` 層オフロード＝全層常駐のまま無影響）。
  - RTX 4090 単体実機実績（`--pci-bus 07`、`1280×704・124 コマ + Turbo LoRA + Express 3 回 + Dense Step 0`）：ピーク VRAM **17.6 GiB / 24.0 GiB（空き 6.0 GiB）**、DiT 3 段 **34.8 秒**（Step 2/3 は 10.5 秒/段＝5090 比 1.36×）、VAE デコード **22.3 秒**、コールド総計 **84.6 秒**。
- **`ep03_h3_run.py` 連携**: `--guide-key <frame_idx>:<path>`（複数・負インデックス対応）、`--lock-audio-wav <path>`（`EP07H3LockAudio` 互換の音声 latent 固定）、`--prompt-file <path>`、`--pci-bus <02|04>`（ポート `8196`/`8198` の 5090 厳密ピン留め）に対応。`takes_ep03.json` の各テイクに `"backend": "h3rust"`（または環境変数 `EP03_H3_BACKEND=h3rust`）を指定するだけで、既存の関所・台帳・provenance を一切変えずに `h3rust.exe` へ切り替え可能（未指定時は既定の `"comfyui"` のまま）。
- **Express 3 回（既定プリセット）**: ComfyUI 標準の `ManualSigmas("1.0, 0.96, 0.706, 0.0")` ＋ `euler` 3 ステップを既定スケジュールとして内蔵（`--express3` / `--sigmas "1.0,0.96,0.706,0.0"` / manifest の `"preset": "express3"`）。既定で 1 段目（`sigma=1.0`）のみ密 INT8 SageAttention・2–3 段目を疎アテンション（`tau=0.75`）で実行（`--no-dense-first-step` または manifest の `"dense_first_step": false` で全段疎に切替可能）。
- **GPU BT.709 同時 2 系統書き出し**: VAE 出力を GPU 上で BT.709 の **10-bit 4:4:4（`yuv444p10le` → HEVC NVENC CQ12 原本）** と **8-bit 4:2:0（`yuv420p` → H.264 NVENC CQ16 確認用）** に同時変換し、32 kHz ステレオ WAV と合わせて 2 本の FFmpeg へ並列パイプ出力。

## ビルド方法

`build.rs` が変更された `cuda/*.cu` のみをインクリメンタルコンパイルします（Rust のみの修正なら約 6〜9 秒で再ビルド）。

```powershell
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
cargo build --release
```

## Ref2VA ワークフローでの使い方

### 1. 単発カット生成（`generate`）

4 種類の入力（参照動画 3 本まで・参照画像 9 枚まで・0 コマ目の起点キー＋任意の終わりキー・台詞 WAV または無音 `--silence`）をそのまま指定できます。

```powershell
# 台詞ありカット（1280x704, 24fps, 124コマ, 既定の Express 3 回: ManualSigmas 1.0,0.96,0.706,0 + euler）
.\target\release\h3rust.exe generate `
  --model ref2va `
  --lora "D:\AI\MiniMax-H3\ComfyUI_windows_portable\ComfyUI\models\loras\minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors:1.0" `
  --width 1280 --height 704 --frames 124 --fps 24 `
  --ref-image char_full.png --ref-image char_face.png --ref-image room.png --ref-image start_key.png `
  --ref-video previz_cam.mp4 `
  --first-key start_key.png `
  --dialogue-wav cut01_serif.wav `
  --prompt "<Picture 1> の人物が <Picture 3> の部屋で <Video 1> のカメラワークに合わせて話す。" `
  --express3 `
  --sparse-tau 0.75 --dense-head-blocks 32 `
  --out output\cut01

# 台詞なしカット（無音をアンカーして口を閉じたまま維持・任意の ManualSigmas も --sigmas で指定可能）
.\target\release\h3rust.exe generate `
  --model ref2va `
  --lora "D:\AI\MiniMax-H3\ComfyUI_windows_portable\ComfyUI\models\loras\minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors:1.0" `
  --width 1280 --height 704 --frames 124 --fps 24 `
  --ref-image char_full.png --ref-image room.png `
  --ref-video previz_cam.mp4 `
  --first-key start_key.png `
  --last-key end_key.png `
  --silence `
  --prompt "<Picture 1> の人物が口を閉じたまま静かに振り返る。" `
  --sigmas "1.0,0.96,0.706,0.0" --sampler euler `
  --out output\cut02
```

### 2. 複数カット一括ウォーム実行（`run-manifest`・推奨）

プロジェクトの解像度・FPS・共通参照画像（人物・部屋など）を 1 つの JSON にまとめて渡すと、
1. **Phase 1**: Video/Audio VAE エンコーダ & Qwen3-VL-32B を 1 回だけロードし、共通の参照画像・無音 latent をカット間でキャッシュ（再エンコード 0 秒）。
2. **Phase 2**: DiT + LoRA を 1 回だけロードし、全カットを連続サンプリング（カット間のモデル再読み込み **0 秒**）。
3. **Phase 3**: Video/Audio VAE デコーダを 1 回だけロードし、全カットを BT.709 10-bit 4:4:4 + 8-bit 4:2:0 で同時書き出し。

```powershell
.\target\release\h3rust.exe run-manifest project.json
```

`project.json` の例：

```json
{
  "model": "ref2va",
  "loras": [
    {
      "path": "D:\\AI\\MiniMax-H3\\ComfyUI_windows_portable\\ComfyUI\\models\\loras\\minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
      "strength": 1.0,
      "merge": false
    }
  ],
  "width": 1280,
  "height": 704,
  "fps": 24,
  "preset": "express3",
  "sigmas": [1.0, 0.96, 0.706, 0.0],
  "sampler": "euler",
  "sparse_tau": 0.75,
  "dense_head_blocks": 32,
  "shared_ref_images": ["char_full.png", "char_face.png", "room.png"],
  "cuts": [
    {
      "id": "cut01",
      "frames": 124,
      "seed": 1001,
      "prompt": "...",
      "ref_videos": ["previz_01.mp4"],
      "first_key": "cut01_start.png",
      "dialogue_wav": "cut01_serif.wav",
      "out_prefix": "output/cut01"
    },
    {
      "id": "cut02",
      "frames": 124,
      "seed": 1002,
      "prompt": "...",
      "ref_videos": ["previz_02.mp4"],
      "first_key": "cut02_start.png",
      "last_key": "cut02_end.png",
      "silence": true,
      "out_prefix": "output/cut02"
    }
  ]
}
```

### 3. `ep03_h3_run.py` からの呼び出し（関所・台帳そのまま）

`D:\work\avator\claude_ep03\video\tools\ep03_h3_run.py` にテイク単位の `"backend"` 欄を追加済みです（未指定時の既定は `"comfyui"`）。

- `takes_ep03.json` の対象テイクに `"backend": "h3rust"` を入れるか、実行時に `EP03_H3_BACKEND=h3rust` を指定して実行します。
- ポート指定はそのまま対応する RTX 5090 にピン留めされます（`8196` → PCI バス `02`、`8198` → PCI バス `04`）。
- 起動前に `nvidia-smi` で対象 5090 の空き VRAM（通常 22 GiB 以上・長尺 `NFR > 200` は 30 GiB 以上）と使用率（25% 以下）を自動確認し、ComfyUI 側のジョブが走っている場合は衝突を避けて安全停止します。
- 既存の全関所（`frame_gate` / `key_gate` / `claude_look` / `take_length <= 362` / `ref_person` / `prompt` / `commit_memory` / `H3_GATES_ONLY` / `GO`）および `.ledger.json`・`provenance/` の記録はそのまま維持されます。
- オプションでテイク JSON に `"sparse_tau": 0.75` / `"dense_first_step": false`（既定 `true` を解除する場合、`true` なら `--dense-first-step`） / `"attn": "exact"` を渡すこともできます。
