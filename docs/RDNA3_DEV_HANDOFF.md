# h3rust RDNA3（RX 7900 XTX / `gfx1100` 等）開発移行ガイド

本ドキュメントは、RDNA4（RX 9070 XT / `gfx1201`）向けに完成した `h3rust` HIP バックエンド（`main` / `v0.3.0` / コミット `3e10682` 時点）をベースに、**別 PC（AMD Radeon RX 7900 XTX 24GB 等の RDNA3 環境）で RDNA3 対応版を開発・検証するための移行手順・技術設計・検証基準**をまとめたものです。

人間および AI コーディングエージェント（Antigravity 等）がこのファイルを読めば、そのまま環境構築から実装・ベンチマーク・画質検証まで進められる構成になっています。

---

## 1. 開発前提と厳守ルール

1. **`cuda/` は 100% 無変更を維持すること**（NVIDIA CUDA 版への影響をゼロに保つ）。
2. **外部 Rust クレート依存ゼロを維持すること**（`Cargo.toml` および `web_studio/Cargo.toml` に外部 crate を追加しない）。
3. **RDNA4（`gfx1200` / `gfx1201`）の速度・精度を一切劣化させないこと**。
   - HIP カーネル内のアーキテクチャ差分は `#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__)`（または共通マクロ `H3_RDNA3` / `__AMDGCN_WAVEFRONT_SIZE`＋`__gfx11*__` 判定）で明確に分離し、既存の `gfx12` コードパスをそのまま維持する。
   - 最終的には `H3_HIP_ARCH=gfx1100,gfx1101,gfx1102,gfx1200,gfx1201` の **Fat Binary**（単一バイナリで RDNA3 / RDNA4 両対応）またはターゲット別ビルドの両方で成立させる。
4. **モデルディレクトリ（`ComfyUI/models` 等）は読み取り専用**として扱う。
5. **【重要】Windows WDDM + AMD Adrenalin 環境での終了ルール**:
   - HIP カーネル実行中の `h3rust.exe` を強制終了（`TerminateProcess` / `Stop-Process -Force` / `taskkill /F`）しないこと。WDDM の 3D パフォーマンスカウンタ異常によりタスクマネージャ上で GPU 100% 張り付きが発生することがある。
   - 中断が必要な場合は必ず `--cancel-file` 経由、または正常終了を待つこと。

---

## 2. RX 7900 XTX PC での開発環境セットアップ

### 2-1. 必要ソフトウェア
- **OS**: Windows 10 (1803+) / Windows 11 x64
- **GPU ドライバ**: AMD Software: Adrenalin Edition 最新版
- **ビルドツール**:
  - Rust（`x86_64-pc-windows-msvc`）
  - Visual Studio 2022 Build Tools（C++ によるデスクトップ開発）
  - Git / Python 3.12（ROCm 7.2.1 SDK 取得・検証スクリプト用）

### 2-2. ROCm 7.2.1 Windows SDK の準備
AMD 公式の Windows 向け ROCm 7.2.1 Python wheel 群を使うと、`hipcc.exe`・ヘッダ・ランタイム DLL・Tensile ライブラリが一式揃います。

> **確認済みの重要事実**:
> `rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl` には、RDNA4（`gfx1201`）だけでなく **RDNA3（`gfx1100`: 96 ファイル / `gfx1101`: 96 ファイル / `gfx1102`: 96 ファイル）および `gfx1150` / `gfx1151` の rocBLAS Tensile ライブラリがすでに同梱済み**です。

```powershell
# 例: 専用 venv に ROCm 7.2.1 SDK を導入
mkdir C:\work\rocm721_env
cd C:\work\rocm721_env
python -m venv .venv
.\.venv\Scripts\pip install --no-cache-dir `
  https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_core-7.2.1-py3-none-win_amd64.whl `
  https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl `
  https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl
```

導入後のパス例:
- `ROCM_PATH`: `C:\work\rocm721_env\.venv\Lib\site-packages\_rocm_sdk_devel`
- ランタイム DLL: `...\_rocm_sdk_core\bin` / `...\_rocm_sdk_libraries_custom\bin` / `...\_rocm_sdk_devel\bin`
- Tensile ライブラリ: `...\_rocm_sdk_libraries_custom\bin\rocblas\library`

### 2-3. リポジトリ取得と環境変数

```powershell
cd C:\work
git clone https://github.com/namakosan3/h3rust.git
cd C:\work\h3rust
git checkout -b rdna3-hip
```

開発用シェルでの環境変数設定例:
```powershell
$rocmDevel = "C:\work\rocm721_env\.venv\Lib\site-packages\_rocm_sdk_devel"
$rocmCore  = "C:\work\rocm721_env\.venv\Lib\site-packages\_rocm_sdk_core"
$rocmLibs  = "C:\work\rocm721_env\.venv\Lib\site-packages\_rocm_sdk_libraries_custom"

$env:ROCM_PATH = $rocmDevel
$env:H3_HIP_ARCH = "gfx1100"   # RX 7900 XTX / XT / GRE（7800XT は gfx1101、7600 は gfx1102）
$env:PATH = "$rocmDevel\bin;$rocmLibs\bin;$rocmCore\bin;$env:PATH"
$env:ROCBLAS_TENSILE_LIBPATH = "$rocmLibs\bin\rocblas\library"

# モデル・トークナイザの配置場所に合わせて設定
$env:H3_MODELS_DIR = "C:\work\ComfyUI\models"
$env:H3_TOKENIZER_DIR = "C:\work\ComfyUI\comfy\text_encoders\qwen25_tokenizer"
```

ビルドコマンド:
```powershell
cargo build --release --no-default-features --features hip
```

---

## 3. 技術設計：RDNA4 (`gfx12`) → RDNA3 (`gfx11`) の差分

### 3-1. そのまま流用できる部分（変更不要）
- Rust 本体（ローダー、スケジューラ、LoRA マージ、動画・音声エンコード／デコード、CLI、ワーカー）
- 以下の HIP ファイル（WMMA 未使用のため、`gfx1100` でそのままコンパイル可能）:
  - `hip/h3_common.cuh`
  - `hip/h3_runtime.hip`
  - `hip/h3_ops_common.hip`（RoPE / RMSNorm / Conv / 要素演算 / Softmax 補助等）
  - `hip/h3_dit_kernels.hip`（FWHT / ConvRot / INT8 量子化 / AdaLN / SwiGLU / LoRA マージ）
  - `hip/h3_qwen.hip`（Qwen3-VL-32B 系カーネル）
  - `hip/h3_vae.hip`（Audio/Video VAE の rocBLAS / 補助カーネル）
- `web_studio`（Studio UI / MCP サーバー本体。RDNA3 オプション連携のみ最後に必要なら追加）

### 3-2. 書き換えが必要な 3 ファイルと ISA の決定的な違い

RDNA4 固有の命令を使っているのは **以下の 3 ファイルのみ**です:
1. `hip/h3_int8_gemm.hip`
2. `hip/h3_sparse_attn.hip`
3. `hip/h3_vae_conv3d.hip`

#### RDNA4 (`gfx12`) vs RDNA3 (`gfx11`) Wave32 WMMA（16×16×16）比較

| 項目 | RDNA4 (`gfx1200`/`gfx1201`) | RDNA3 (`gfx1100`/`gfx1101`/`gfx1102`) | 実装上の注意点 |
|---|---|---|---|
| **Wave サイズ** | Wave32 (`-mno-wavefrontsize64`) | Wave32 (`-mno-wavefrontsize64`) | 共通 |
| **INT8 WMMA 命令** | `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12` | `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32` | 引数順は同じだが型幅が違う |
| **BF16 WMMA 命令** | `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12` | `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32` | 同上 |
| **FP16 WMMA 命令** | `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12` | `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32` | 同上 |
| **FP8 WMMA / 変換命令** | `wmma_f32_16x16x16_fp8_fp8_w32_gfx12`, `cvt_pk_fp8_f32` | **非搭載** | **RDNA3 では INT8 QK^T + FP16/BF16 PV へ置換** |
| **A / B フラグメント型** | `v2i32`（INT8×8）/ `v8f16` / `v8bf16`<br>*(lane0..15 が K=0..7、lane16..31 が K=8..15)* | **`v4i32`（INT8×16）/ `v16f16` / `v16bf16`**<br>*(全 32 lane が `lane16` 行の K=0..15 全 16 要素を重複保持)* | **VGPR 消費 2 倍・LDS ロードは全 16 要素（128-bit/256-bit）** |
| **C / D アキュムレータ型** | `v8i32` / `v8f32` | `v8i32` / `v8f32` | 型は同じだが**行マッピングが異なる！** |
| **C / D の行配置（超重要）** | `row = klane * 8 + r`（連続 8 要素） | **`row = r * 2 + klane`**（偶数行を `klane=0`、奇数行を `klane=1` が保持するインターリーブ配置） | **エピローグの書き出し＆ Attention Softmax→PV のパック処理で必須修正** |

> **最重要ポイント（C/D の行配置）**:
> - `gfx12` では `acc[r]`（`r=0..7`）が連続する 8 要素 `klane*8 + 0..7` だったため、128-bit 連続ストアやそのままのパックが可能でした。
> - `gfx11` では `klane=0`（lane 0..15）が **偶数番目 `0, 2, 4, 6, 8, 10, 12, 14`**、`klane=1`（lane 16..31）が **奇数番目 `1, 3, 5, 7, 9, 11, 13, 15`** を持ちます。
> - **GEMM エピローグ**: 1 回の `__shfl_xor(..., 16)` で偶数・奇数を交換するか、LDS 経由またはスカラー/ペア書き出しで row-major の連続 16 列に並べ替えます（`h3_int8_gemm.hip` は 128-bit 連続書き込みを維持するため、レジスタ内シャッフル or 小 LDS ステージングが高速）。
> - **Attention（Transposed Trick の維持）**:
>   - GEMM1 (`S^T = K @ Q^T`) では `lane16 = query q` のまま、各 lane が 16 個の kv のうち偶数 8 個（`klane=0`）または奇数 8 個（`klane=1`）を持ちます。
>   - Online Softmax の行 max / rowsum リダクションは `gfx12` と全く同じく **`__shfl_xor(v, 16)` 1 回のみ**で完結します！
>   - GEMM2 (`O^T = V^T @ P^T`) に渡す `P` フラグメントは、`gfx11` の B フラグメントが「全 16 要素（`kv = 0..15`）」を要求するため、各 lane が自分の 8 個の確率（偶数 or 奇数）を `__shfl_xor(..., 16)` で相方から受け取り、インターリーブ合成して `v16bf16` / `v16f16`（16 要素）を作ります（LDS 不要・レジスタシャッフルのみで完結！）。

---

### 3-3. ファイル別実装ガイド

#### (1) `hip/h3_int8_gemm.hip`
- **現状**: `rdna4_int8_gemm_128x128_kernel`（128×128×64、8 waves、Fused Epilogue + 8-way L2/L3 swizzle + interior CTA split）と、フォールバックの `rocblas_gemm_ex`（`H3_GEMM_ROCBLAS=1`）を持つ。
- **RDNA3 実装方針**:
  1. まず `gfx11` 用の `g_wmma_i32_s8` を `v4i32`（16 バイト = 16 個の `int8_t`）入力の `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false)` として定義。
  2. `a` / `b` フラグメントが 2 倍の VGPR を使うため、レジスタスピル（`hipcc -Rpass-analysis=.*` や VGPR 数確認）に注意。必要なら 1 wave あたりの担当タイルを `32×64`（2×4）から `32×32`（2×2、CTA 64×128 or 128×64）へ調整して occupancy を確保する。
  3. エピローグは `n_col = n_tile + r * 2 + klane` に対応させ、`w_scale[n_col]` / `bias_f32[n_col]` を乗算・加算して書き出す（偶数・奇数を `__shfl_xor` で並べ替えると 128-bit 連続ストアが可能）。
  4. **検証**: `h3rust.exe bench-gemm` で `H3_GEMM_ROCBLAS=1` とネイティブカーネルの速度・精度（max abs diff = 0）を比較。RX 7900 XTX（理論ピーク 246 TOPS）で **160〜200+ TOPS** を目標とする。

#### (2) `hip/h3_sparse_attn.hip`（最重要・性能の要）
- **現状**:
  - `sage_wmma_attn_bf16_dense_kernel`（BF16 QK^T + BF16 PV）
  - `sage_wmma_attn_fp8v_dense_kernel`（INT8 QK^T + FP8 PV）
  - `sage_wmma_attn_fp8qk_fp8v_dense_kernel`（FP8 QK^T + FP8 PV、RDNA4 の主力）
  - Sparse SageAttention2 カーネル群
- **RDNA3 実装方針（2 段階）**:
  - **Stage A（必須・基準実装）: `gfx11` Pure BF16 / FP16 Dense Attention**
    - `wmma_f32_bf16_16x16x16`（`v16bf16`）および `wmma_f32_f16_16x16x16`（`v16f16`）で Dense Attention を実装。
    - これで全ステップ・最終段（Step 4 BF16-PV）・全プリセットが正確に動く状態を作る。
  - **Stage B（RDNA3 高速化の本命）: `gfx11` INT8 QK^T + FP16/BF16 PV Dense Attention**
    - RDNA3 には FP8 WMMA が無いが、**INT8 WMMA（246 TOPS）は FP16/BF16 WMMA（123 TF/s）の 2 倍の演算スループット**を持つ。
    - 既存の `sage_quantize_q_i8` / `sage_quantize_k_i8`（`h3_sparse_attn.hip` に実装済み！）をそのまま使い、
      - **GEMM1 (`S^T = K_i8 @ Q_i8^T`)**: `wmma_i32_16x16x16_iu8_w32`（2 倍速！）
      - **GEMM2 (`O^T = V_bf16/f16^T @ P_bf16/f16^T`)**: `wmma_f32_16x16x16_bf16_w32` または `f16_w32`（V スムージング不要・量子化劣化ゼロ！）
    - これにより Pure BF16 比で **約 25〜30% 高速化**しつつ、V が非量子化なので FP8 PV よりむしろ画質精度は高い。
    - `--dense-fp8` / `--dense-fp8-hq` が指定された際、`gfx11` では自動的に「Step 1–3: INT8-QK + BF16/FP16-PV、最終ステップ（HQ）: Pure BF16（またはそのまま INT8-QK + BF16-PV）」へディスパッチする。
    - オプトインの PV-Skip（`--pv-skip` / `--rdna4-pv-skip` 相当）も Wave32 `__all` で同様に効かせられる。

#### (3) `hip/h3_vae_conv3d.hip`
- **現状**: FP16 Implicit-GEMM Conv3D（`wmma_f32_16x16x16_f16_w32_gfx12`）で Video VAE を高速化。
- **RDNA3 実装方針**:
  - `gfx11` の `v16f16` 入力 + `r*2 + klane` 出力書き出しへ分岐実装。
  - 初期フェーズでは `src/vae_video.rs` の既存 im2col + rocBLAS 経路に一時フォールバックしても動作するため、GEMM と Attention の後に仕上げて OK。

#### (4) VRAM 常駐チューニング（`src/dit.rs` / `src/qwen.rs`）
- RX 7900 XTX は **24 GiB VRAM**。
- 現在の `src/dit.rs`（687–703 行目）の自動オフロード設定:
  - `Int8ConvRot`: `total_gib >= 20.0` → **22 層オフロード（28 層常駐 ≒ 10.2 GiB）**
  - `PackedW4A8ConvRot (W6A8)`: `total_gib >= 20.0` → **8 層オフロード（42 層常駐）**
- **要実測チェック**: Windows WDDM 上の 24 GiB AMD GPU で、長尺（294f、`S=173623`）実行時に `28 層常駐 + ワークバッファ` が WDDM の専用 VRAM 常駐上限（推定 ~20–21 GiB）を超えないか確認すること。
  - もし `step 1` の GEMM が不自然に遅い場合（PCIe ページング発生の兆候）、`--offload-layers 32` や `50` と比較して最適値を `src/dit.rs` の `cfg!(all(feature = "hip", windows))` 分岐に反映する。

#### (5) ビルド・パッケージ・Studio 対応（最終仕上げ）
- `build.rs`:
  - `H3_HIP_ARCH` は既にカンマ／スペース区切りで複数アーキテクチャ（例: `gfx1100,gfx1101,gfx1102,gfx1200,gfx1201`）に対応済み。
  - `find_rocm_path()` に汎用的なパス候補や分かりやすいエラーメッセージがあれば適宜調整。
- `setup_h3rust_amd.bat`:
  - 現在 `gfx120*` の Tensile ファイルのみを展開するフィルタになっているため、RDNA3 対応時は `gfx110*`（必要に応じて `gfx115*`）も展開対象に含める。
- `web_studio/src/engine.rs`:
  - 必要であれば RDNA3 向け高速化フラグ（`is_rdna3` 等）の扱いを検討（既存 `is_rdna4` の仕様を壊さないこと）。

---

## 4. 段階的実装ロードマップ

| Phase | 目標 | 完了条件（ゲート） |
|---|---|---|
| **Phase 0** | `H3_HIP_ARCH=gfx1100` でクリーンビルド＆デバイス認識 | `cargo build --release --no-default-features --features hip` 成功、`h3rust.exe info` で `RX 7900 XTX (gfx1100)` 表示 |
| **Phase 1** | `h3_int8_gemm.hip` の `gfx11` WMMA 実装 | `h3rust.exe bench-gemm` で `H3_GEMM_ROCBLAS=1` と出力一致（誤差 0）、目標 160〜200+ TOPS |
| **Phase 2** | `h3_sparse_attn.hip` の `gfx11` BF16 Dense → INT8-QK + BF16/FP16-PV 実装 | `h3rust.exe bench-attn` で `cos > 0.999` / `rmse` が許容範囲内、BF16 単体比 +25〜30% 高速化 |
| **Phase 3** | `h3_vae_conv3d.hip` の `gfx11` WMMA 実装＆実カット品質・速度検証 | 全ユニットテスト通過（13/13）、Cut #46 (39f) / Cut #37 (158f) / Cut #41 (294f) で完走・画質／プリビズ追随性／音声確認 |
| **Phase 4** | Fat Binary 化・RDNA4 回帰確認・配布スクリプト更新 | `gfx1100` と `gfx1201` 両ターゲットのビルド確認、ポータブル ZIP 更新 |

---

## 5. 検証コマンド集と性能ベースライン

### 5-1. ユニットテスト・マイクロベンチマーク
```powershell
# 1. 全ユニットテスト
cargo test --release --no-default-features --features hip

# 2. GPU 認識確認
.\target\release\h3rust.exe info

# 3. INT8 GEMM ベンチマーク（ネイティブ WMMA vs rocBLAS）
.\target\release\h3rust.exe bench-gemm
$env:H3_GEMM_ROCBLAS="1"; .\target\release\h3rust.exe bench-gemm; Remove-Item Env:H3_GEMM_ROCBLAS

# 4. Attention ベンチマーク（精度 cos/rmse & TF/s）
.\target\release\h3rust.exe bench-attn
```

### 5-2. 実カット比較ベースライン（1280×704・INT8 ConvRot）

他 GPU での実測値と、**RX 7900 XTX（24GB / `gfx1100`）での目標レンジ**です。

| カット・設定 | RTX 5070 Ti 16GB<br>*(CUDA 実測)* | RX 9070 XT 16GB<br>*(HIP 最適化後)* | RTX 5060 Ti 16GB<br>*(CUDA 実測)* | **RX 7900 XTX 24GB**<br>**(RDNA3 目標見込み)** |
|---|---:|---:|---:|---:|
| **Cut #37 `E03-33b` (158f)** 速度優先 (`Express3`, `scale 0.5`, INT8-VAE, コールド) | 131.1 s | 186.9 s | 237 s | **約 210〜260 s** |
| **Cut #37 `E03-33b` (158f)** バランス (`Turbo4`, `scale 0.5`, INT8-VAE, キャッシュ有) | 158.0 s | 221.6 s | 286 s | **約 250〜310 s** |
| **Cut #41 `E03-35` (294f)** 速度優先 (`Express3`, `scale 0.5`, INT8-VAE, キャッシュ有) | ~275 s *(コールド 311.0 s)* | 400.4 s *(+PV-Skip: 388.7 s)* | — | **約 520〜650 s**<br>*(純 BF16 のみなら 700〜850 s)* |
| **Cut #41 `E03-35` (294f)** バランス (`Turbo4`, `scale 0.5`, INT8-VAE, キャッシュ有) | 433.8 s | 567.3 s *(+PV-Skip: 557.3 s)* | — | **約 720〜880 s** |

### 5-3. 品質検証チェックリスト（Cut #41 `E03-35` 推奨）
- **画質一致**: RDNA4 / CUDA の既存出力と比較し、視覚的な破綻・色ズレ・ブロックノイズが無いこと（PSNR / SSIM 計測）。
- **プリビズ追随性**: `E03-35` で正面構図が左ドリフトしないこと（`scale 0.5` / `0.75` / `1.0` で確認）。
- **音声一致**: ステレオ音声トラックにノイズやクリップが無いこと。
- **終了後の GPU 解放**: 生成完了後にタスクマネージャ上で GPU 使用率・専用 GPU メモリが 0% / ベースラインへ即座に戻ること。

---

## 6. 参考：RDNA4 で有効だった最適化の知見（RDNA3 にも流用可）

1. **`-ffast-math -fgpu-flush-denormals-to-zero`**（`build.rs` に設定済み）:
   - 非正規化数（subnormal）のソフトウェア補正命令を除去し、`exp2f` 等の Attention Softmax 計算を大幅高速化。
2. **Dense 専用カーネル分離 & FMA スケール畳み込み**:
   - Sparse 用のブロックマップ参照・分岐を持たない Dense 専用カーネルに分け、Softmax の `exp2f(s * scale - max)` を FMA 1 命令化。
3. **`v_perm_b32`（`__builtin_amdgcn_perm`）による高速 BF16 パック**:
   - `gfx11` でも共通命令として利用可能。
4. **Windows WDDM での VRAM 常駐上限と `stage_bufs` 先行確保**:
   - オフロード用の `stage_bufs` を大バッファより先に確保して専用 VRAM 内に固定し、PCIe 帯域（~25–28 GB/s）をフル活用して転送を演算の裏に隠蔽する設計（`src/dit.rs` に実装済み）。
