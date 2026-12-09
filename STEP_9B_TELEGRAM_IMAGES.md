# Step 9B: Telegram image analysis

## Scope

This patch adds single-photo and JPEG/PNG-file input to the Step 9A manual selector. The caption is the maintenance question. Without a caption, it requests an identification with citations. Manual selection is preserved; `/san`, `/brocade` and `/auto` may be used in a caption as one-request overrides. The image is handed to the existing `run_request(..., image=bytes, manual_id=...)` pipeline, so its OCR, figure matching, optional CLIP/vision, ACL, safety and verification policies remain in force. No new provider, database migration, ticket write or Streamlit change.

The bot accepts only mapped private senders, validates authorization before downloading and again before inference and returning content, bounds downloaded and decoded input (8 MiB, 16 million pixels, 8192 pixels per side), rejects albums/animations, decodes JPEG/PNG and strips metadata. File downloads use Telegram's fixed HTTPS origin via `getFile`; no redirects or arbitrary URLs. Images are handled in memory by the Telegram client; downstream processing follows existing project behavior. Telegram itself retains messages according to its service policies and bot conversations are not end-to-end encrypted. Only use approved public or synthetic test data. Optional cloud vision can transmit image content to a provider; do not enable it for confidential photos.

## Validation

From the repository root, with the Step 9A manual-selector patch already installed:

```powershell
uv run python -m pytest -q tests/test_step9a_telegram.py tests/test_step9a_telegram_fix.py tests/test_step9a_manual_selector.py tests/test_step9b_telegram_images.py
```

Expected: 173 passed (112 existing and 61 new offline tests). These tests use fakes for Telegram, the agent, and database export. Live Telegram, provider calls, actual OCR/CLIP accuracy, database paths and the Windows runtime need local verification.

## Four fixtures (two per manual)

The SAN alarm panel is synthetic, created by the existing `scripts/make_demo_photos.py`. The other three figures are existing benchmark references (`eval/benchmark_v1.jsonl`, V08-1, V06-1 and V07-1), not regenerated diagrams. The original indexed image files are local data and not included in this patch.

With the usual database available and the existing Telegram mapping configured:

```powershell
if (-not (Test-Path data/demo/panel_AL-01.png)) { uv run python scripts/make_demo_photos.py }
uv run python -m scripts.export_telegram_test_images
```

If several different MaintiDoc usernames are mapped, add `--account YOUR_MAINTIDOC_USERNAME`. The exporter uses the selected mapped account's existing ACL groups and the indexed figure files. It does not call models, write the database or send files to Telegram. Files are exported under `data/telegram_image_tests/`. If a figure file is missing, use a screenshot cropped to the stated figure in your local PDF instead (do not include its caption or surrounding explanatory text for an identification test).

| File stem | Select | Caption to send | Expected evidence |
|---|---|---|---|
| 01_SAN_AL01 | SAN-MAN-001 | What alarm is shown, and what does it mean? | AL-01, orange degraded FC path, p. 5. |
| 02_SAN_architecture | SAN-MAN-001 | What does this diagram represent? Cite the figure. | Logical SAN architecture, not physical vendor wiring, FIG-01 p. 2. |
| 03_Brocade_port_LEDs | Brocade G620 | What does this diagram show? Identify the indicators using the manual. | Port-side LEDs, FIG-27 p. 65. |
| 04_Brocade_power_fan | Brocade G620 | What component and operation are shown in this diagram? Cite the figure. | Insertion of an AC power supply and fan assembly, FIG-31 p. 77. |

## Run

```powershell
$env:MAINTIDOC_GROQ_VISION="0"
uv run python telegram_bot.py
```

Use the manual keyboard and send each single image with its caption in the same message. Telegram's photo upload may compress the image; use Send as file for exact figure tests. No caption means generic identification, not ongoing conversational context. Run the first tests with Groq image upload disabled to exercise local OCR and existing near-duplicate matching; Groq may still receive question and text evidence for answer generation and verification. CLIP image matching is optional and controlled by the existing `MAINTIDOC_CLIP_PHOTO` setting; it depends on a compatible local figure index. For approved demo images only, restart with `MAINTIDOC_GROQ_VISION=1` if testing the existing cloud vision path. That can consume additional quota. A correct answer must be supported by the selected manual; unclear images should yield clarification or insufficient evidence rather than guessing.

Telegram API reference: https://core.telegram.org/bots/api#getfile
