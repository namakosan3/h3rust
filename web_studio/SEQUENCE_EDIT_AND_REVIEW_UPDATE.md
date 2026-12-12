# h3rust Web Studio — NLE カット編集・外部動画差し込み・指摘事項＆更新歴・仮想キュー強化 更新まとめ

対象: `web_studio`（`h3rust-web.exe` / Streamable HTTP MCP `http://127.0.0.1:7860/mcp`）  
更新日: 2026-12-12  
対象範囲: 前回コミット（`fc1bc0c` / `9546a4d`）以降の全修正内容

---

## 1. 変更概要

1. **素材ネガティブプロンプト対応**（キーフレーム・参照画像・効果音ごとの `negative_prompt` 保存、`.txt`/`.md` 読込・緑枠 D&D・Markdown RAW/プレビュー・MCP `asset_prompt` 拡張）
2. **分散仮想キューの耐障害性強化**（ポーリング再試行延長＋指数バックオフ、出力ファイルダウンロード自動リトライ、キャンセル転送リトライ）
3. **トップバー設定メニュー整理＆オフライン仮想キューのグレイアウト**（エンハンサー設定・仮想キュー設定・言語設定を `⚙` サブメニューへ集約、接続不可ノードを `disabled` 表示＆自動フォールバック）
4. **連続レンダリング：プロジェクト出力サイズ・FPS 設定＆カット既定連動**（`render_width`, `render_height`, `render_fps` をプロジェクト詳細で設定し、新規カット既定へ自動反映）
5. **連続レンダリング：NLE タイムライン式カット編集・外部動画差し込み・Pad / Crop 選択**（OP・カット間・ED の外部動画差し込み、開始・終了秒トリム、ダブルバッファリング連続再生、スクラブ、クリップ左右端ドラッグトリム、`🔗 つなぎ目確認`）
6. **カット「指摘事項」＆プロジェクト「脚本・脚本更新歴・プリビズ更新歴」＋一元参照・分析用エクスポート**（Markdown RAW/プレビュー、更新内容ごとの 1 件追記、トップバー `📋 履歴・指摘` ビュー、Markdown / JSON ダウンロード）
7. **MCP インタフェース拡張（33 → 35 ツール）**（`sequence_edit`, `project_review_summary` 追加、`project_details` / `cut_details` / `asset_prompt` / `render_sequence` 拡張）

---

## 2. 機能別詳細

### 2-1. 素材ネガティブプロンプト（`store.rs`, `main.rs`, `mcp.rs`, `remote.rs`, UI）
- `AssetMeta` に `negative_prompt: String` を追加（空時は JSON 省略・後方互換あり）。
- `PATCH /api/projects/:pid/assets/:aid` および MCP `asset_prompt` で `prompt` / `negative_prompt` を部分更新可能。
- `#assetPromptModal` にネガティブプロンプト欄（`.txt`/`.md` ファイル読込、緑枠ドラッグ＆ドロップ、Markdown `RAW` / `プレビュー` 切替）を追加。

### 2-2. 分散仮想キューの耐障害性強化＆UI 整理（`engine.rs`, `remote.rs`, UI）
- **ポーリング再試行強化**：リモートジョブ監視の連続失敗許容回数を `6 → 18` 回へ引き上げ、指数バックオフ `remote_poll_backoff_ms()`（`500ms → 1s → 2s → 4s → 5s` 上限）と再接続ログを導入。
- **出力ダウンロード自動リトライ**：生成完了後のファイル取得を最大 3 回リトライ（`1s → 2s` バックオフ、恒久 `4xx` は即エラー）。
- **キャンセル転送確実化**：リモートキャンセル送信を HTTP `200` / `202` / `204` / `404` 応答まで最大 5 回再試行。
- **歯車サブメニュー集約**：トップバーの `✨ エンハンサー設定`・`🌐 仮想キュー`・言語設定を `⚙` ボタン配下のポップオーバー（`#settingsPopover`）へ整理。
- **オフライン仮想キューのグレイアウト**：`GpuInfo` に `online: bool` を追加。接続不可の有効仮想キューを `#gpuSelect` で `[<node>] オフライン（接続不可）` として `disabled`（グレイアウト）表示し、選択中だった場合はオンライン GPU へ自動切替。

### 2-3. 連続レンダリング：NLE タイムラインカット編集・外部動画差し込み・プロジェクト出力サイズ/FPS
- **データモデル（`store.rs`）** — 旧 `project.json` との完全後方互換あり：
  - `ProjectData`：`render_width`, `render_height`, `render_fps`（偶数正規化 `64..=3840` / `1..=120fps`、設定時は新規カット既定 `default_width` / `default_height` / `default_fps` へ H3 用 32 倍数補正で自動反映）、`sequence_edit: SequenceEditConfig`
  - `CutSequenceEdit`：`cut_id`, `trim_start_sec`, `trim_end_sec`, `fit_mode`（`"pad"` | `"crop"`）
  - `SequenceInsertClip`：`id`, `name`, `asset_id`（`kind: "seq_video"`）, `position`（`"opening"` | `"after_cut"` | `"ending"`）, `after_cut_id`, `after_cut_number`, `order`, `enabled`, `trim_start_sec`, `trim_end_sec`, `fit_mode`（`"pad"` | `"crop"`）
  - `RenderRecord`：`width`, `height`, `fps` を記録
- **FFmpeg 連結エンジン（`media.rs`）**：
  - `build_segment_video_filter()` で開始・終了秒トリム（`trim=start=...:end=...` / `atrim=...`）、**Pad（黒帯で全体を収める）**／**Crop（切り抜いて埋める）**、`setsar=1`、目標解像度・FPS 統一、無音クリップの自動無音トラック補完を実施。
  - `build_sequence_edit_overview()` で全カット・外部動画の尺・解像度・自動連結トリム点を一括取得。
  - 外部差し込み動画は `store.rs::delete_takes()`（GC 保護）および `main.rs::collect_cut_referenced_asset_ids()`（履歴なしバックアップ ZIP 保持）の対象へ追加。
- **NLE タイムライン UI（`index.html`, `style.css`, `app.js`, `i18n.js`）**：
  - 左ペイン「複数カット連続レンダリング」に **`✂ カット編集`** ボタンと現在の出力設定・編集サマリーバーを追加。
  - ポップアップ上部に **ダブルバッファリング `<video>` 方式のプログラムモニター** と **尺比例ビジュアル・タイムライン** を搭載：
    - タイムライン上の任意位置クリック／ドラッグ（スクラブ）から **前後カット・外部動画を跨いだシームレス連続再生**
    - クリップ左右端ドラッグによる **リアルタイム・フレーム確認付き開始／終了トリム**
    - **`🔗 つなぎ目確認`（境界 ±2 秒連続再生）**、`-1f / +1f` コマ送り、前後クリップ移動、音量、縮尺ズーム＆`全体表示`
    - ショートカット：`Space`（再生/停止）、`←` / `→`（1フレーム送り、`Shift` で ±0.5s）、`I` / `O`（開始点/終了点セット）、`Home`（先頭）
  - 外部動画は緑色点線枠への **ドラッグ＆ドロップ** またはファイル選択で登録可能。

### 2-4. カット「指摘事項」＆プロジェクト「脚本・脚本更新歴・プリビズ更新歴」＋一元参照ビュー
- **データモデル（`store.rs`）** — 後方互換＆バックアップ ZIP 完全対応：
  - `HistoryEntry`：`{ id, created_at, content }`（Markdown 形式の更新エントリ）
  - `CutRecord.review_notes: String`：取り直し理由・リテイク記録（Markdown）
  - `ProjectData.script: String`（プロジェクト脚本・Markdown）、`script_history: Vec<HistoryEntry>`（脚本更新歴）、`previz_history: Vec<HistoryEntry>`（プリビズ更新歴）
- **Web UI**：
  - **カット詳細モーダル**：**「⚠ 指摘事項（取り直し理由・リテイク記録）」**（Markdown `RAW` / `プレビュー`＋タイムスタンプ付き 1 行クイック追記バー）を追加。`修正内容歴` にも同じクイック追記バーを追加。指摘事項のあるカットカードには **`⚠ 指摘`** バッジを表示。
  - **プロジェクト詳細モーダル**：**「⚙ 基本・出力設定」** と **「📜 脚本・更新歴」** の 2 タブ構成に拡張。プロジェクト脚本（Markdown `RAW` / `プレビュー`）、脚本更新歴・プリビズ更新歴を **更新内容ごとに 1 件ずつ Markdown で追加・整形表示・個別削除** 可能。
  - **一元参照・分析ビュー（トップバー `📋 履歴・指摘` → `#reviewSummaryModal`）**：プロジェクト脚本更新歴・プリビズ更新歴・全カットの指摘事項＆修正内容歴を 1 画面に Markdown 整形で一覧表示。フィルタ（`すべて` / `指摘事項あり` / `修正歴あり` / `記録ありのみ`）、キーワード検索、プロジェクト脚本表示トグル、各カット詳細への直接ジャンプ、および分析・スキル学習向けの **`📋 Markdown コピー` / `⬇ Markdown` / `⬇ JSON`** エクスポートに対応。

---

## 3. REST API 変更（`web_studio/src/main.rs`）

| エンドポイント | 変更内容 |
|---|---|
| `PATCH /api/projects/:pid` | `render_width`, `render_height`, `render_fps`（カット既定自動連動）、`script`, `script_history`, `append_script_history`, `remove_script_history_id`, `previz_history`, `append_previz_history`, `remove_previz_history_id` を追加。 |
| `PATCH /api/projects/:pid/cuts/:cid` | `review_notes`, `append_review_note`（タイムスタンプ付き追記）を追加。 |
| `GET /api/projects/:pid/sequence-edit` | 全カット・外部差し込み動画のプローブ結果・自動連結終了点・保存済みトリム／フィット設定を返却。 |
| `PUT /api/projects/:pid/sequence-edit` | カット別トリム／`pad`・`crop` と外部差し込み動画一覧を検証・保存。 |
| `POST /api/projects/:pid/render-sequence` | 保存済み `sequence_edit` とプロジェクト出力サイズ・FPS を自動適用（`include_inserts`, `width`, `height`, `fps` の実行時上書き対応）。 |
| `GET /api/projects/:pid/review-summary` | 脚本・脚本更新歴・プリビズ更新歴・全カットの修正内容歴＆指摘事項歴を一元取得（`format=json|markdown`, `download=1`, `only_with_entries`, `cut_filter`, `include_script`）。 |

---

## 4. MCP インタフェース変更（`web_studio/src/mcp.rs`）

ツール総数: **33 → 35 ツール**（すべてコンパクト設計・使い方のみ記述）

| ツール名 | 種別 | 内容 |
|---|---|---|
| `sequence_edit` | **新規** | `action`（`get` / `set_cut` / `add_insert` / `update_insert` / `remove_insert`）でカット別開始・終了トリム・`pad`/`crop` および外部動画差し込み（`opening` / `after_cut` / `ending`、`file_path` / `asset_id` / `data_base64` 対応）を操作。 |
| `project_review_summary` | **新規** | プロジェクト更新歴と全カットの `revision_history` / `review_notes` を `json` または `markdown` で一元取得（`sections`, `only_with_entries` 既定 `true`, `cut_filter` で無駄なトークンを抑制）。 |
| `project_details` | 拡張 | `render_width`, `render_height`, `render_fps`, `default_*`, `script`, `script_history`, `previz_history`, `append_script_history`, `remove_script_history_id`, `append_previz_history`, `remove_previz_history_id` に対応（既定読み取り時は長文 `script`・配列を省き件数のみ返すコンパクト形式、`fields` 指定で必要キーのみ取得）。 |
| `cut_details` | 拡張 | `review_notes`, `append_review_note` に対応（`list_cuts` からは除外してコンパクト性を維持）。 |
| `asset_prompt` | 拡張 | `negative_prompt` の取得・更新に対応。 |
| `render_sequence` | 拡張 | 保存済み `sequence_edit`・プロジェクト出力サイズ/FPS を自動反映（`include_inserts`, `width`, `height`, `fps` 上書き対応）。 |

---

## 5. 検証結果

- `cargo test --manifest-path web_studio\Cargo.toml`：**15 / 15 PASS**（警告 0 件、旧 `project.json` 後方互換・バックアップ資産保護・`pad`/`crop` フィルタ生成・履歴＆サマリー生成テスト含む）
- `cargo build --manifest-path web_studio\Cargo.toml --release`：成功（警告 0 件）
- 実 FFmpeg ＋ MCP ＋ REST E2E 検証：
  - `project_details` 出力サイズ／FPS → カット既定 32 倍数自動連動を確認
  - OP（無音 1:1・`pad`・トリム）＋ ED（有音 16:9・`crop`・トリム）の実連結 MP4 を `ffprobe` で検証（解像度・FPS・尺・音声一致）
  - `project_details` 脚本＆エントリ単位更新歴、`cut_details` 指摘事項追記、`project_review_summary`（JSON / Markdown）、履歴なしバックアップ ZIP の保持、および既存回帰テスト全項目 PASS
