# h3rust Studio MCP 利用マニュアル

## 1. 接続設定

- **トランスポート**: Streamable HTTP
- **エンドポイント URL**: `http://127.0.0.1:7860/mcp`（ホスト・ポート変更時は設定値に合わせる）

クライアント設定例：
```json
{
  "mcpServers": {
    "h3rust-studio": {
      "url": "http://127.0.0.1:7860/mcp"
    }
  }
}
```

---

## 2. 基本操作手順

1. **GPU・仮想キュー・モデル維持・エンハンサーの確認**
   - 他の PC 上の h3rust Studio を使う場合は、`register_virtual_queue` で仮想キューを登録し、`list_virtual_queues` で接続状態を確認します。
   - `list_gpus` で利用可能な GPU 一覧（ローカル GPU および仮想キュー GPU の `pci_bus`, 空き VRAM, ロード状態）を確認します。
   - `configure_runtime` で使用する `gpu_pci_bus`、`keep_model`、必要に応じて `rdna4_fast_mode`（AMD RDNA4 GPU 向け）を設定します。
   - プロンプト強化を使う場合は `get_enhancer_status` で接続状態（`connected`）を確認します。
2. **プロジェクトとカットの準備**
   - `list_projects` / `create_project` / `select_project` で対象プロジェクトを選択します。
   - `list_cuts` / `create_cut` / `select_cut` / `update_cut` / `delete_cut` でカットを管理します。
3. **生成設定と素材の登録**
   - `list_presets` でシステムプロンプト・自動プロファイル・利用可能モデル／LoRA 一覧を確認できます。
   - `configure_cut` で解像度・尺・FPS・プロンプト・ネガティブプロンプト・シード・CFG・自動／マニュアル設定を更新します。
   - `set_cut_materials` で開始／終了キーフレーム・参照画像・参照動画・音声を設定します。
4. **動画生成とキュー管理**
   - `generate_video` で生成を実行します（`mode: "queue"` は即時にキュー投入、`mode: "sync"` は完了まで進捗通知付きで待機）。
   - `get_queue` で各 GPU ごとの実行中・待機中・直近完了結果を確認し、`cancel_generation` でキャンセルします。
5. **履歴管理・ダウンロード・連続レンダリング**
   - `list_takes` で履歴一覧と当時の設定・出力 URL を取得します。
   - `select_take` で履歴からカットを選択・採用（設定復元・現在の GPU 選択は維持）し、`delete_takes` で不要な履歴を削除します。
   - `render_sequence` で `start_cut`〜`end_cut` を連続レンダリングし、`download_media` で動画・素材を保存または URL 取得します。

---

## 3. ツール一覧

### 3-1. GPU・仮想キュー・モデル維持・エンハンサー

| ツール名 | 用途 | 主なパラメーター |
|---|---|---|
| `list_gpus` | 利用可能なローカル／仮想キュー GPU 一覧、選択中 GPU、`keep_model`、`rdna4_fast_mode`、モデルロード状態を取得 | なし |
| `configure_runtime` | 使用 GPU 選択、`keep_model` / `rdna4_fast_mode` 設定、モデルの即時解放を実行 | `gpu_pci_bus`, `keep_model`, `rdna4_fast_mode`, `unload_now`, `unload_all` |
| `list_virtual_queues` | 登録済み仮想キュー（別 PC の h3rust Studio）一覧と接続状態・利用可能 GPU を取得 | `check_connection` (既定 `true`) |
| `register_virtual_queue` | 別 PC の h3rust Studio を仮想キューとして登録／更新 | `id` (必須), `url` (必須), `name`, `gpu_pci_bus`, `token`, `enabled`, `test_connection` (既定 `true`) |
| `remove_virtual_queue` | 仮想キューの登録を削除（実行中・待機中ジョブがある場合は不可） | `id` (必須) |
| `get_enhancer_status` | プロンプトエンハンサーの設定内容と接続可否（`connected`）を確認 | `check_connection` (既定 `true`) |
| `enhance_prompt` | プロンプト（およびネガティブ）を事前強化 | `project_id`, `cut_id`, `prompt`, `negative_prompt`, `system_prompt`, `enhance_style`, `apply_to_cut` |

- `keep_model: false` の場合、動画生成の完了ごとに GPU メモリが解放されます。
- `keep_model: true` の場合、別 GPU へ切り替えても他 GPU のモデルは解放されず、`keep_model: false` または `unload_now: true` の明示指定時に解放されます。
- 対象 GPU に実行中またはキュー待機中のジョブが残っている間は、その GPU の `keep_model` 解除およびモデル解放はできません（先に `cancel_generation` でキューを取り消してください）。
- `rdna4_fast_mode: true` を指定すると、AMD RDNA4 GPU 利用時に追加の高速化オプションを有効にします（既定 `false`、非対象 GPU では無視されます）。
- 仮想キューを登録すると、その GPU は `id@PCI` 形式（例: `pc-5070ti@01`）の `gpu_pci_bus` として `list_gpus` に表示され、ローカル GPU と同様に `configure_runtime` や `generate_video` で指定できます（素材と生成結果は呼び出し元 Studio 側で一元管理されます）。トークン認証を使わない場合は `token` を省略または空文字にして登録できます。

### 3-2. プロジェクト・カット管理

| ツール名 | 用途 | 主なパラメーター |
|---|---|---|
| `list_projects` | プロジェクト一覧と選択中プロジェクトを取得 | なし |
| `create_project` | プロジェクトを新規作成 | `name` (必須), `default_width`, `default_height`, `default_fps`, `select` |
| `select_project` | 操作対象プロジェクトを選択 | `project_id` (必須) |
| `project_details` | プロジェクト詳細（プロジェクト名・作品名・コメント・脚本・脚本更新歴・プリビズ更新歴・全体レンダリング出力サイズ/FPS・カット既定・作成/更新日時）をコンパクトに取得／部分更新 | `project_id`, `fields` (`name`\|`work_title`\|`comment`\|`script`\|`script_history`\|`previz_history`\|`has_script`\|`script_history_count`\|`previz_history_count`\|`render_width`\|`render_height`\|`render_fps`\|`default_width`\|`default_height`\|`default_fps`\|`created_at`\|`updated_at`), `name`, `work_title`, `comment`, `script`, `append_script_history`, `remove_script_history_id`, `append_previz_history`, `remove_previz_history_id`, `render_width`, `render_height`, `render_fps`, `default_width`, `default_height`, `default_fps` |
| `project_review_summary` | プロジェクトの脚本更新歴・プリビズ更新歴・全カットの修正内容歴＆指摘事項歴（取り直し理由）を分析用に一元取得（JSON / Markdown） | `project_id`, `sections` (`script`\|`script_history`\|`previz_history`\|`cuts`), `only_with_entries` (既定 `true`), `cut_filter` (`all`\|`review_notes`\|`revision_history`), `format` (`json`\|`markdown`) |
| `backup_project` | プロジェクトのバックアップ ZIP ダウンロード URL を取得（任意でローカル保存も可） | `project_id`, `include_history` (既定 `true`), `include_renders` (既定 `false`), `save_to` |
| `delete_project` | プロジェクトを削除 | `project_id` (必須) |
| `list_cuts` | プロジェクト内のカット一覧（カット番号昇順・コンパクト形式：`script`/`dialogue`/`sound_effects`/`sfx_files`/`revision_history`/`comment` は除外）を取得 | `project_id` |
| `create_cut` | カットを新規作成 | `project_id`, `number`, `name`, `select` |
| `select_cut` | 操作対象カットを選択し、現在の設定と採用テイクを取得 | `project_id`, `cut_id` または `cut_number` |
| `update_cut` | カットの番号・名前を更新 | `project_id`, `cut_id` / `cut_number`, `number`, `name` |
| `cut_details` | カット詳細（番号・名前・シーン番号・シーン名・脚本・セリフ・効果音・効果音WAV・修正内容歴・指摘事項・コメント・採用フラグ・作成日時・最終更新）をコンパクトに取得／部分更新 | `project_id`, `cut_id` / `cut_number`, `fields`, `number`, `name`, `scene_number`, `scene_name`, `script`, `dialogue`, `sound_effects`, `sfx_files`, `revision_history`, `append_revision`, `review_notes`, `append_review_note`, `comment`, `adopted` |
| `delete_cut` | カットを一覧から削除（生成済み履歴は保持） | `project_id`, `cut_id` / `cut_number` |

- `project_details` で `render_width` / `render_height` / `render_fps` を設定すると、連続レンダリング出力サイズ・FPS が決まると同時に、新規カットの既定サイズ（H3 用 32 倍数補正）・FPS も自動連動します。
- `project_details` / `cut_details` は、更新フィールドを省略すると読み取り、指定すると部分更新を行います。
- `fields` に欲しいキー配列だけを渡すと、そのキーと `id` のみをコンパクト JSON で返します（更新のみ指定時は変更キー＋`id`・`updated_at` のみ返却）。日時は ISO-8601 UTC（`YYYY-MM-DDTHH:MM:SSZ`）です。
- `append_revision` / `append_review_note` を使うとカットの `revision_history` / `review_notes` の末尾にタイムスタンプ付き 1 行を追記できます。また `project_details` の `append_script_history` / `append_previz_history` でプロジェクトの脚本更新歴・プリビズ更新歴をエントリ単位で追記できます。
- `dialogue` は `[{"speaker":"話者","text":"セリフ","emotion_tags":["穏やか"],"style_tags":["ささやき"]}]` の JSON 配列（または JSON/プレーン文字列）を受け付け、有効な JSON 配列はそのまま配列で返します。

### 3-3. 生成設定・素材設定

| ツール名 | 用途 | 主なパラメーター |
|---|---|---|
| `list_presets` | システムプロンプト、自動プロファイル、モデル／LoRA 一覧、音声・強化モードを取得 | なし |
| `configure_cut` | カットの生成パラメーターを設定し、解決済み実行プランを取得 | `width`, `height`, `duration_mode` (`frames`\|`seconds`), `frames`, `duration_sec`, `fps`, `seed`, `cfg`, `system_prompt_id`, `system_prompt`, `prompt`, `negative_prompt`, `auto_enhance` (既定 `false`), `enhance_style`, `enhanced_prompt`, `enhanced_negative_prompt`, `audio_mode`, `param_mode` (`auto`\|`manual`), `priority` (`fastest`\|`speed`\|`balanced`\|`quality`\|`max_quality`), `seed_manual_from_auto`, `manual_params` |
| `set_cut_materials` | キーフレーム（開始／終了／任意コマ `keys`）・参照画像・参照動画・音声を設定／追加／有効化・無効化／抽出／クリア | `slot` (`first_key`\|`last_key`\|`keys`\|`ref_images`\|`ref_videos`\|`audio`), `action` (`set`\|`add`\|`clear`\|`enable`\|`disable`\|`extract_prev_cut_last`\|`extract_next_cut_first`\|`extract_from_take`), `file_path`, `file_paths`, `asset_id`, `asset_ids`, `data_base64`, `filename`, `frame_idx`, `index`, `indices`, `strength` (既定 `1.0`), `keys`, `source_take_id`, `extract_mode`, `time_sec`, `audio_mode` |
| `asset_prompt` | キーフレーム／参照画像／効果音ごとの生成プロンプト・ネガティブプロンプトを取得／設定（省略で取得） | `project_id`, `asset_id` (必須), `prompt`, `negative_prompt` |

- `action: "enable"` / `"disable"` で、素材を削除せずに生成への利用 ON/OFF（画面のチェックボックスと共通）を切り替えられます。`keys` は `frame_idx` / `indices`、`ref_images` / `ref_videos` は `index` / `indices` / `asset_id` で個別指定（省略時はスロット全体）できます。

- `slot: "keys"` では 0 始まりの任意コマ番号 `frame_idx` に何枚でもキーフレームを配置できます（カットの実尺 `17k+5` コマ以上の `frame_idx` はエラー。同一 `frame_idx` の重複のみ禁止し、参照画像 `<Picture 1>` との同一画像併用は許可されます）。
- `param_mode` を `"auto"` から `"manual"` へ切り替えると、現在の自動設定内容が `manual_params` の初期値に自動反映されます。
- `first_key` に `action: "extract_prev_cut_last"` を指定すると前カットの最終フレームを、`last_key` に `action: "extract_next_cut_first"` を指定すると次カットの先頭フレームを自動抽出して設定します。

### 3-4. 動画生成・GPU 別キュー・キャンセル

| ツール名 | 用途 | 主なパラメーター |
|---|---|---|
| `generate_video` | 動画生成を実行（同期待機または GPU 別キュー投入） | `project_id`, `cut_id` / `cut_number`, `mode` (`queue`\|`sync`, 既定 `queue`), `gpu_pci_bus`, `keep_model`, `rdna4_fast_mode`, `auto_enhance`, `enhance_style`, `seed`, `cfg`, `priority`, `prompt`, `negative_prompt`, `timeout_sec` |
| `get_queue` | GPU ごとの実行中・待機中・完了報告一覧、または指定 `job_id` の詳細ログを取得 | `gpu_pci_bus`, `job_id` |
| `cancel_generation` | 指定ジョブのキャンセル、または待機中キューの一括キャンセル | `job_id`, `clear_waiting`, `gpu_pci_bus` |

- キューは `gpu_pci_bus` ごとに独立して動作するため、異なる GPU へ投入したジョブは並列実行されます。

### 3-5. 履歴・ダウンロード・連続レンダリング

| ツール名 | 用途 | 主なパラメーター |
|---|---|---|
| `list_takes` | 生成履歴の一覧（全設定情報・使用 GPU・素材詳細・ダウンロード URL 付き）を取得 | `project_id`, `cut_id` / `cut_number`, `status`, `limit` |
| `select_take` | 履歴から採用テイクを更新（既定ではカット設定を上書きしない。`restore_settings: true` 指定時のみ当時の設定と素材を復元・GPU 選択は維持） | `project_id`, `take_id` (必須), `adopt` (既定 `true`), `restore_settings` (既定 `false`) |
| `delete_takes` | 履歴を削除（採用中・実行中・待機中の履歴は自動保護） | `project_id`, `take_ids` (必須) |
| `download_media` | 生成動画・音声・サムネイル・素材・連続レンダリング動画を取得／ローカル保存 | `project_id`, `target` (`take_video_preview`\|`take_video_master`\|`take_audio`\|`take_thumb`\|`asset`\|`render`), `take_id` / `asset_id` / `render_id`, `save_to`, `include_base64` (10 MiB 以下のみ) |
| `sequence_edit` | 連続レンダリングのカット別トリム（開始・終了秒）・フィット方式（`pad` / `crop`）と外部動画差し込み（`opening` / `after_cut` / `ending`）を参照・編集 | `project_id`, `action` (`get`\|`set_cut`\|`add_insert`\|`update_insert`\|`remove_insert`), `cut_id` / `cut_number`, `clear`, `insert_id`, `file_path` / `asset_id` / `data_base64`, `filename`, `name`, `position` (`opening`\|`after_cut`\|`ending`), `after_cut_id` / `after_cut_number`, `order`, `enabled`, `trim_start_sec`, `trim_end_sec`, `fit_mode` (`pad`\|`crop`) |
| `render_sequence` | `start_cut`〜`end_cut` の採用カットと有効な外部差し込み動画をプロジェクト出力サイズ・FPS・保存済みトリム／Pad・Crop 設定で連結 | `project_id`, `start_cut` (必須), `end_cut` (必須), `name`, `include_inserts` (既定 `true`), `width`, `height`, `fps`, `out_overrides`, `save_to` |
| `list_renders` | 連続レンダリング済み動画の一覧・パス・ダウンロード URL を取得 | `project_id` |
| `delete_render` | 連続レンダリング済み動画を削除 | `project_id`, `render_id` (必須) |
