# h3rust Web Studio — 詳細情報・採用チェック・素材プロンプト・効果音スロット 更新まとめ

対象: `web_studio`（`h3rust-web.exe` / Streamable HTTP MCP `http://127.0.0.1:7860/mcp`）  
更新日: 2026-12-12

このドキュメントは、**プロジェクト詳細・カット詳細の追加以降**に実施した機能追加・UI 整理・REST API 拡張・MCP インタフェース修正をまとめたものです。

---

## 1. 変更概要

1. **プロジェクト詳細の追加**（`work_title`, `comment`, `created_at`, `updated_at`）
2. **カット詳細の追加**（`scene_number`, `scene_name`, `script`, `dialogue`, `revision_history`, `comment`, `adopted`, `created_at`, `updated_at`）
3. **Markdown `RAW` / `プレビュー` 対応**（カット詳細の `脚本` / `修正内容歴` / `コメント` の 3 欄＋素材プロンプト編集欄）
4. **セリフの構造化 JSON 対応 ＆ 整形プレビュー**（`フォーム` / `JSON` / `プレビュー` の 3 モード切替）
5. **キーフレーム／参照画像／効果音ごとの生成プロンプト管理**（`AssetMeta.prompt`、`.txt` / `.md` 読込・緑枠 D&D、Markdown `RAW` / `プレビュー`、同一 SHA-256 素材間で自動共有）
6. **効果音（WAV）を中央ペインのマテリアル欄へ統合**（`slot_sfx_files`：キーフレーム／参照画像と同じ緑色点線枠 D&D・名前編集・`📝` プロンプト管理・再生・ダウンロード・削除、カット詳細モーダルからは効果音欄を削除して整理）
7. **カットごとの「採用」チェックボックス追加**（連続レンダリングで未採用カットを除外）
8. **カット一覧の「番号/名」ボタンを「詳細」へ統合**（ボタン構成を `[詳細] [×]` に整理）
9. **MCP インタフェースの追加・コンパクト化**（ツール数 `27 → 30`：`project_details`, `cut_details`, `asset_prompt`）

---

## 2. データモデル変更（`web_studio/src/store.rs`）

既存 `project.json` との後方互換を維持しています（新フィールド欠損時は空文字または既定値で補完）。

### 2-1. `ProjectData`
| フィールド | 型 | 既定値 | 説明 |
|---|---|---|---|
| `work_title` | `String` | `""` | 作品名 |
| `comment` | `String` | `""` | プロジェクトコメント |

※ `id`, `name`, `created_at`, `updated_at` は既存フィールドをそのまま使用（重複なし）。

### 2-2. `CutRecord`
| フィールド | 型 | 既定値 | 説明 |
|---|---|---|---|
| `scene_number` | `String` | `""` | シーン番号（例: `"1"`, `"2A"`） |
| `scene_name` | `String` | `""` | シーン名 |
| `script` | `String` | `""` | 脚本（Markdown 対応） |
| `dialogue` | `String` | `""` | セリフ（構造化 JSON 配列 `[{speaker,text,emotion_tags,style_tags}]` または互換テキスト） |
| `sound_effects` | `String` | `""` | 互換用テキストフィールド（API / MCP 経由で利用可、UI からは効果音スロットへ一本化） |
| `sfx_files` | `Vec<SfxFileEntry>` | `[]` | 効果音名付き WAV ファイル一覧 `[{name, asset, prompt?}]`（`proj.assets` の SHA-256 重複排除・バックアップ対象・GC 保護） |
| `revision_history` | `String` | `""` | 修正内容歴（Markdown 対応） |
| `comment` | `String` | `""` | コメント（Markdown 対応） |
| `adopted` | `bool` | `true` | 連続レンダリングに含めるか（採用チェック） |
| `updated_at` | `u64` | `created_at` | 最終更新日時（Unix 秒・更新時に自動更新） |

※ `id`, `number`, `name`, `created_at` は既存フィールドをそのまま使用（重複なし）。  
※ ゼロ依存の `format_unix_iso(ts)`（UTC `YYYY-MM-DDTHH:MM:SSZ`）および `append_revision_line(existing, note, ts)` を追加済み。

### 2-3. `AssetMeta`
| フィールド | 型 | 既定値 | 説明 |
|---|---|---|---|
| `prompt` | `String` | `""` | キーフレーム／参照画像／効果音の生成プロンプト（空時は JSON 省略、同一 SHA-256 素材間で自動共有） |
| `negative_prompt` | `String` | `""` | 素材のネガティブプロンプト（空時は JSON 省略、同一 SHA-256 素材間で自動共有） |

---

## 3. Web UI 変更（`index.html`, `app.js`, `style.css`, `i18n.js`）

- **トップバー**：**`📝 詳細`** ボタン（`#btnProjectDetails`）を追加し、プロジェクト詳細モーダル（`#projectDetailsModal`）で `プロジェクト名` / `作品名` / `コメント` を編集、`作成日時` / `最終更新` を表示。
- **カット一覧**：
  - 各カットカードに **「採用」チェックボックス**（既定 ON）を追加。変更時は即座に `PATCH /api/projects/:pid/cuts/:cid`（`{ "adopted": bool }`）で保存。OFF のカットは半透明表示＋「連続レンダリング対象外」を表示。
  - シーン番号・シーン名が設定されている場合、緑色の **`S<番号> <シーン名>`** バッジを表示。
  - **`番号/名` ボタンを削除し、`詳細` モーダル（`#cutDetailsModal`）へ統合**。ボタン構成を **`[詳細] [×]`** に整理。
- **中央ペイン（マテリアル欄）**：
  - **キーフレーム／参照画像の生成プロンプト（`#assetPromptModal`）**：開始キー・終了キー・任意コマキー・参照画像の各チップに **`📝` ボタン**（登録済みは緑色）を追加。`.txt` / `.md` ファイル読込・緑枠 D&D・Markdown `RAW` / `プレビュー` 編集に対応。
  - **効果音スロット（`#slot_sfx_files`）**：キーフレーム／参照画像と並ぶ緑色点線枠 D&D スロットとして追加。効果音名入力＋`+ WAV追加`／複数ファイル D&D・名前インライン編集・`📝` プロンプト登録（`#assetPromptModal` 共通）・再生・ダウンロード・削除に対応（自動保存）。
- **カット詳細モーダル（`#cutDetailsModal`）**：`カット番号` / `カット名` / `シーン番号` / `シーン名` / `脚本` / `セリフ` / `修正内容歴` / `コメント` を編集、`作成日時` / `最終更新` を表示（効果音欄は中央ペインへ移設し詳細から削除）。
  - **Markdown 対応**：`脚本` / `修正内容歴` / `コメント` の 3 欄は **`RAW` / `プレビュー`** 切替に対応（ゼロ依存・HTML エスケープ済み安全レンダラー）。
  - **構造化 JSON セリフ**：`セリフ` は **`フォーム` / `JSON` / `プレビュー`** の 3 モード切替に対応。各行に `speaker`・`text`・`emotion_tags`・`style_tags` を保持し、プレビューでは話者名・感情タグ・スタイルタグをバッジ付きで整形表示。
- **多言語対応**：日本語 / 英語 / 中国語（`i18n.js`）に全ラベルを追加。

---

## 4. 連続レンダリングの挙動変更（`web_studio/src/media.rs`）

- `media::render_cut_sequence()` の対象フィルタを以下に更新（Web UI・MCP 共通）：
  ```rust
  .filter(|c| c.number >= lo && c.number <= hi && c.adopted)
  ```
- `adopted == false` のカットは連結対象から除外されます。
- 範囲内に採用済み・生成済みのカットが 1 つも無い場合、明確なエラーメッセージ（`採用済み（採用チェックON）の生成済み動画が見つかりません`）を返します。

---

## 5. REST API 拡張（`web_studio/src/main.rs`）

| エンドポイント | 変更内容 |
|---|---|
| `PATCH /api/projects/:pid` | `name`, `work_title`, `comment`, `default_width`, `default_height`, `default_fps`, `last_selected_cut_id` の部分更新に対応。更新後の詳細と `created_at` / `updated_at` を返却。 |
| `POST /api/projects/:pid/cuts` | `scene_number`, `scene_name`, `script`, `dialogue`（配列または文字列）, `sound_effects`, `sfx_files`, `revision_history`, `comment`, `adopted`（既定 `true`）の指定に対応。 |
| `PATCH /api/projects/:pid/cuts/:cid` | 上記全フィールドおよび `append_revision`（タイムスタンプ付き 1 行追記）に対応し、`cut.updated_at` を自動更新。 |
| `PATCH /api/projects/:pid/assets/:aid` | キーフレーム／参照画像／効果音などの素材に紐づく `prompt` / `negative_prompt` を更新・保存。 |

---

## 6. MCP インタフェースの追加・修正（`web_studio/src/mcp.rs`）

設計方針:
- マニフェストには **使い方のみ** を簡潔・一貫に記述（内部設計情報は含めない）。
- LLM のトークン消費を抑えるため、**コンパクト JSON** で **重複なし・必要最小限のフィールドのみ** を返却。
- 日時は LLM が直接解釈しやすい **ISO-8601 UTC（`YYYY-MM-DDTHH:MM:SSZ`）** で返却。

### 6-1. 新規ツール：`project_details`
プロジェクト詳細の取得／部分更新を行います（更新フィールド省略で取得、`fields` で返却キー限定）。
- パラメーター: `project_id`, `fields` (`name`, `work_title`, `comment`, `created_at`, `updated_at`), `name`, `work_title`, `comment`

### 6-2. 新規ツール：`cut_details`
カット詳細の取得／部分更新を行います（更新フィールド省略で取得、`fields` で返却キー限定）。
- パラメーター: `project_id`, `cut_id` / `cut_number`, `fields`, `number`, `name`, `scene_number`, `scene_name`, `script`, `dialogue`（`[{speaker,text,emotion_tags,style_tags}]` または文字列）, `sound_effects`, `sfx_files`（`[{name, asset, prompt?}]`）, `revision_history`, `append_revision`, `comment`, `adopted`
- 返却例（`fields` 指定時）:
  ```json
  {"dialogue":[{"emotion_tags":["穏やか"],"speaker":"セレン","style_tags":["ささやき"],"text":"おはよう"}],"id":"cut_xxx","sfx_files":[{"asset":"abc123","name":"扉が開く音","prompt":"wooden door creak"}]}
  ```

### 6-3. 新規ツール：`asset_prompt`
キーフレーム／参照画像／効果音などの素材（`asset_id`）に紐づく `prompt` / `negative_prompt` を取得／更新します（更新フィールド省略で取得）。
- パラメーター: `project_id`（任意）, `asset_id`（必須）, `prompt`（任意）, `negative_prompt`（任意）
- 返却例: `{"asset_id":"abc123...","negative_prompt":"...","prompt":"..."}`

### 6-4. 既存ツールの修正
| ツール名 | 修正内容 |
|---|---|
| `list_cuts` | トークン節約のため、長文フィールド（`script`, `dialogue`, `sound_effects`, `sfx_files`, `revision_history`, `comment`）を除外して返却（`scene_number`, `scene_name`, `adopted` は含む）。長文は `cut_details` で取得。 |
| `render_sequence` | マニフェスト説明を「`adopted=true` のカットの採用テイクのみを連結」に更新（実処理も `media::render_cut_sequence()` で除外済み）。 |
| `update_cut` | 既存互換のため維持（更新時に `cut.updated_at` も自動更新）。 |

---

## 7. 検証結果

- `cargo test --manifest-path web_studio\Cargo.toml`：**12/12 PASS**（旧 `project.json` の後方互換＋新項目全往復＋履歴なしバックアップ時の `sfx_files` 保護テストを含む）
- `cargo build --manifest-path web_studio\Cargo.toml --release`：**成功（警告 0）**
- ライブ確認（`http://127.0.0.1:7860` / `/mcp`）：UI 要素（`slot_sfx_files`, `assetPromptModal`, `cdDialoguePreview`）配信、および MCP **30 ツール**（`project_details`, `cut_details`, `asset_prompt`）の正常応答を確認済み。
