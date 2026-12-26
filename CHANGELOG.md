# Changelog

All notable changes to FXTD Radiance will be documented in this file.

## [4.1.0] - 2026-12-26

4.1 is where new features go since 4.0.0 (released 21 Nov 2026, branch `release/4.0`,
which takes fixes only). Fixes made on `release/4.0` are merged forward into it.

### Security and privacy
- **Mac and NVIDIA: no more false "GPU/Accelerator not supported" conflict.** The
  package named CUDA and Metal as `Environment :: GPU` classifiers; ComfyUI's Manager
  compares their full text with "Metal" or "CUDA" and never finds a match
  (Comfy-Org/ComfyUI_frontend #15364, #17428). Radiance now declares no limit: it runs
  on CUDA, Metal and the CPU.
- **The Viewer runs no typed text as code.** The script panel and terminal `eval`
  command, unused since 3.x, are removed, and so is a "ShotGrid sync" command that
  only pretended to upload.
- **Audio Transcribe uploads only when you pick `openai_api`.** `Auto` could send the
  audio to OpenAI when a key was set; it now runs openai-whisper on this machine only.
  A key typed into the node is no longer used, because ComfyUI saves it in the workflow
  and in every image: set `OPENAI_API_KEY`. `openai_api_key_env` accepts only names that
  contain OPENAI. `whisper_cli` now runs the same local package.
- **Radiance starts fewer programs.** Deliver's Launch Folder is removed, Master Write
  reads its build commit without running git, and the whisper command is no longer run.
  What is left: ffmpeg and ffprobe, and Python for the DaVinci Resolve import.
- **The Registry package is smaller:** `install.py`, the training scripts, the
  model-pinning tools and OpenColorIO's Node.js build stay on GitHub. RUDRA ACES 2
  (2.2 MB) downloads the first time a node needs it. `RADIANCE_ALLOW_DOWNLOADS=0` still
  stops every download.
- `tests/test_registry_policy.py` keeps these rules.

### Changed
- **Licence: Radiance is now Apache-2.0** (was GPL-3.0-only). `LICENSE` holds the
  Apache 2.0 text and a new `NOTICE` file lists third-party notices. Releases up to
  4.0.x stay available under GPL-3.0. Model weights keep their own licences.
- **SDR → HDR Analytic: masters look different from 4.0's**, as RUDRA 1.3.1 to
  1.5's do.
  - New nodes start on **BT.1886 shoulder** (RUDRA's default since 1.3.3): BT.1886
    up to SDR code 165, then the highlight roll-off most video looks carry, rolled
    back out (+2 stops at white). A saved graph keeps its own Source curve.
  - **Clean skies** is on: an 8-bit source's steps are smoothed before the curve
    stretches them into bands. A 10-bit, 16-bit or resized source is untouched.
  - The highlight fill now lifts the Source curve's own baseline, takes no colour
    from a much darker room beside a window, and holds a partly clipped speck to
    its own band. In Python, `AnalyticOptions(source_curve="bt1886",
    legacy_4_0=True)` makes 4.0's default master; for another one, give its own curve.
- **AI Fill Re-render starts at 20 steps** (30 before), as RUDRA 1.5 does: about a
  quarter faster.
- **AI fill prompts:** a region prompt at strength 1, with no other region to fill,
  drives the fill in one pass
  (RUDRA 1.3.2), so it costs no more time than no prompt, and the fill moves very
  slightly. RUDRA Fill Prompt's presets describe more of the area and end with the
  words the LoRA was trained under; a new prompt is embedded once more.

### Added
- **SDR → HDR Analytic, from RUDRA 1.3.1 to 1.5:** the Source curves BT.1886
  shoulder, Reinhard and ACES 2 (SDR 100 nits, experimental); `clean_skies`; and
  `compressed_source` for JPEG, WebP, H.264 and HEVC sources, which smooths codec
  noise near white inside the fill and calms it from frame to frame. On the
  shoulder, bright saturated colours keep their hue. Checked against RUDRA's own
  native core: worst pixel 0.025 stop.
- **AI Fill and AI Fill Re-render, from RUDRA 1.3.1 to 1.5:**
  - The report measures flicker inside the fill (limit 0.10 stop) and horizontal
    stripes (0.03 stop), and says when either is over.
  - The blend weight settles where the source holds still, so the soft edge of a
    small lamp pumps less.
  - A batch that cuts to another shot is filled shot by shot; nothing carries over.
  - AI Fill's `fallback` has a new choice, `regions`: only the lamp, arc or window
    that flickers goes back to the master.
  - A new prompt is read in seconds on the CPU instead of minutes, and a prompt
    cache file cut short by a stopped run is made again.
- **SDR → HDR AI Fill Re-render runs RUDRA AI fill v5** (RUDRA 1.3.0, 24 Nov
  2026), and v4.3 (RUDRA 1.2.4) on request (`region_model`). It draws a whole
  bright region again (a window, an open door, a sky just under white, a
  practical lamp, sun glare) and is finished as RUDRA 1.3's app does it: windows
  drawn from the source alone and crossfaded, the last one whole, a jump on
  still pixels held, and with v5 the thin hold (a strip light, a tube, a small
  lamp held steady) and the crossfade's mix settled against the codec's noise.
  On the learned route (`condition` aces) the master's share is capped at the
  fill and a newly clipped pixel joins the mask at its first frame. The v5 and
  v4.3 LoRAs (263 MB each, Apache 2.0, Hub commit `6fd8893`, SHA-256 checked)
  download on first use. The node is in the menu again (4.0 hid it), with a new
  `keep_detail` switch (RUDRA 1.2.7: a grating, a railing, a practical lamp keep
  their picture). The 12 Nov research build stays as `region_model` v4 research.
  Experimental: about 16 GB of GPU memory; plausible, not recovered.
- **SDR → HDR Analytic workflow:** an optional AI Fill Re-render (v5) node,
  bypassed; Ctrl+B turns it on for a bright region the photo parks at white.
- RUDRA AI fill v3 also leaves clipped specks smaller than 1/20 000 of the frame
  alone (RUDRA 1.2.6: a hazy door with scattered clipped pixels got its fill in
  the specks only).

### Fixed
- **Read: a cut-off "web-optimised" video is refused.** A half-copied MOV or MP4 whose
  index comes first came back short without a word; Read now says how many frames are
  missing.
- **Mac (Metal):** Plate alignment, depth normalisation, Multipass's lighting fit and the
  Viewer's change check asked Metal for 64-bit floats, which it does not have. They now
  do that step on the CPU.
- **SDR → HDR Analytic keeps the SDR's saturation** (RUDRA 1.3.1). The master took
  its level from the Source curve but its colour from the sRGB curve, so BT.1886
  masters were less saturated in the shadows and mid-tones.
- **SDR → HDR Analytic (RUDRA): BT.1886 masters are no longer too dark in the
  shadows** (RUDRA 1.3.0, 24 Nov 2026; also on `release/4.0` for 4.0.1). A still
  or a video frame in ComfyUI holds the source's own 8-bit codes, and BT.1886 and
  BT.1886 shadows now read each one as the BT.709 video code it is (BT.1886 gives
  code^2.4). They went through the sRGB decode and then the BT.709 OETF: 0.36 stop
  dark at code 128, 1.3 stops at 51 and 2.8 at 26. The other Source curves are
  unchanged; `AnalyticOptions(own_codes=False)` keeps the RUDRA command line's
  video path.

### RUDRA 1.5 and licences
- Checked against RUDRA 1.5.1 (25 Dec 2026). Everything above comes from RUDRA
  commit `c70b2b9` (15 Dec 2026), the last one under Apache 2.0. RUDRA's code is
  AGPL-3.0 from 16 Dec 2026 and none of that later code is in Radiance.
- RUDRA 1.5.1 has no new model: ACES 2, AI fill v4.3 and v5 are the files Radiance
  already pins, at Hub commits published under Apache 2.0. RUDRA 1.5 retired AI
  fill v3; Radiance keeps it.

### RUDRA 1.3 models
- Checked against fxtdstudios/rudra-models on 25 Nov 2026 (RUDRA 1.3.0, Hub
  commit `6fd8893`): RUDRA ACES 2 and AI fill v3 are byte-identical to the files
  Radiance pins, so nothing changes for them. AI fill v4.3 and v5 are pinned to
  `6fd8893` (see Added).

## [4.0.2] - 2026-11-25

Comfy Registry scan. The Registry flagged 3.5.0–3.5.4 ("command-injection",
"arbitrary-file-launch"). Every finding was informational, but two came from
Radiance starting programs on its own, and those are now gone or opt-in.

### Changed
- **`install.py` no longer runs pip.** ComfyUI-Manager and the Registry install
  `requirements.txt` / `pyproject.toml` themselves; `install.py` now only checks
  OpenEXR, OpenColorIO 2.5+, diffusers 0.35+ and accelerate and, if one is
  missing or too old, prints the exact `python -m pip install -U ...` line to
  run. Prefetching RUDRA ACES 2 is unchanged.
- **Deliver: Launch Folder is opt-in per machine.** Opening the output folder in
  Explorer / Finder / the desktop file manager after an export now needs
  `RADIANCE_ALLOW_REVEAL=1` in ComfyUI's environment. Without it the Viewer's
  Launch Folder box does nothing (the server logs why) and the export is
  otherwise unchanged.

## [4.0.1] - 2026-11-25

### Fixed
- **SDR → HDR Analytic (RUDRA): BT.1886 masters are no longer too dark in the
  shadows** (RUDRA 1.3.0, 24 Nov 2026). A still or a video frame in ComfyUI holds
  the source's own 8-bit codes, and BT.1886 and BT.1886 shadows now read each one
  as the BT.709 video code it is (BT.1886 gives code^2.4). They went through the
  sRGB decode and then the BT.709 OETF: 0.36 stop dark at code 128, 1.3 stops at
  51 and 2.8 at 26. Masters made with the default Source (BT.1886) since 4.0.0 come
  out brighter below mid-grey; the other Source curves are unchanged.
  `AnalyticOptions(own_codes=False)` keeps the RUDRA command line's video path.

## [4.0.0] - 2026-11-21

**RUDRA models in this release** (fxtdstudios/rudra-models, checked against the
Hub on 21 Nov 2026): RUDRA ACES 2 (2.0, lock `lock_dqs050g`) and AI fill v3
are byte-identical to the published files, pinned to commits `ab8da1b` (ACES 2)
and `78a0b21` (tag v1.0.0, AI fill v3), each file SHA-256 checked. AI fill v4
is not included: see "SDR → HDR AI Fill v4 Re-render" below.

A major release because saved graphs and studio scripts can see it: four
hidden placeholder nodes and Read Mask are gone, delivered file names change, a remote DCC
bridge needs signed requests, and three controls that did nothing now work. Everything
else is fixes. Read the upgrade notes before moving a production setup.

### Upgrade notes
- **Your library and gizmos move to `ComfyUI/user/radiance/`.** A Registry or
  Manager update replaces the package folder, and the workflow library
  (projects, versions, bins, thumbnails) and saved gizmos used to live inside
  it. The first start of 4.0 copies them to `user/radiance/workflows` and
  `user/radiance/gizmos`; the originals stay where they were until you delete
  them. The shipped library cards are kept in step in
  `user/radiance/workflows/official`. `RADIANCE_USER_DATA_IN_PACKAGE=1` keeps
  the old layout.
- **Read has two new outputs, `fps` and `audio`,** appended after `info`, so
  saved graphs keep their links. Wire them to Write: with fps on Auto, Write
  used to write a 25 or 30 fps clip at 24 fps, without sound. The shipped
  clip workflows are wired.
- **Higher dependency floors**, past published security advisories:
  Pillow 13.0.0, aiohttp 3.14.4, tqdm 4.66.3, opencv-python 4.8.1.78,
  opencolorio 2.5.1, diffusers 0.38.0, transformers 4.53.0 (still 4.x).
- **Deliver writes an AMF for ACES masters only** (ACEScg, ACES2065-1,
  ACEScct). For another colour space it now writes none and says so; the old
  sidecar named the wrong transforms.
- **SDR → HDR Auto no longer uses the RUDRA 3.x models** (RUDRA 1.0.3's
  rule: their weights are non-commercial). Auto runs RUDRA ACES 2 (Apache
  2.0); if it cannot run, Universal falls back to deterministic expansion
  and says why in its report, and Recover stops with the reason. Auto never
  downloads the 3.x models. A graph that wants them chooses Direct Pixel or
  Temporal (Universal) or Pixel / Temporal (Recover); "Legacy RUDRA" graphs
  keep the pixel model.
- **RUDRA ACES 2 is now 2.0** (RUDRA 1.2, released 8 November 2026), with the
  lock it was released with. An installed 1.0 (the preview) is replaced on
  first use (about 3 MB); with downloads off, the node says the package is the
  older one instead of running it. Masters change slightly in partially
  clipped highlights, where the lock holds the recorded channels to the
  source.
- **37 nodes are deprecated.** They are hidden from the node menu (120 nodes
  show; 43 are hidden in all, counting older aliases), and a saved graph
  that uses one still opens and runs; each one's
  description says what to use instead. They are the manual SDR → HDR chain
  from before RUDRA and the HDR LoRA chain (no HDR LoRA was published), the
  older all-in-one video family, wrappers that other nodes replaced (DPX Read
  and Write, HDR Analysis, Split View, HDR Monitor, ACES Transform and more),
  and Relight Engine and Camera Sync. The list and the replacements are in
  `nodes/deprecations.py`; the nodes go in a later release.
- **Colours.** Radiance colours only its own nodes, from their category; other
  packs' and ComfyUI's nodes keep their own colours, and node colours are no
  longer saved into workflows (an old saved theme colour is replaced on load).
  Groups use ComfyUI's own colours, one code for Smart Backdrop, the Studio
  presets and the shipped workflows: blue generation, yellow HDR / RUDRA,
  green SDR output, cyan colour, brown VFX, purple optional (bypassed), black
  I/O and review. Radiance's own group drawing is off by default (Settings >
  Radiance > Backdrops).

- **ComfyUI 0.40.0 or newer** (`requires-comfyui = ">=0.40.0"`). The Prompt,
  Write, Loader and Sampler gained inputs in the middle of their widget lists,
  and a graph saved by 3.x is restored by widget name, which ComfyUI's
  frontend does from 0.40.0 (frontend 1.54.2). An older ComfyUI restores by
  position, so those nodes would load with values in the wrong menus.
- **Removed nodes.** SAM Loader, SAM Mask Generator, HDR Latent Encoder and
  HDR Turbo Encoder were hidden placeholders that raised when run. A saved
  graph that still holds one loads with that node missing; delete it. Use
  ComfyUI's SAM nodes and the HDR VAE Encode node instead. ACES 2.0 Output
  Transform (Legacy) stays, hidden. Read Mask is removed too: it was an old
  copy of ComfyUI's Load Image, whose mask editor now does the same job. Its
  companion masks (`<name>_radmask.png`) are no longer read; replace the node
  with Load Image.
- **Delivery file names** carry one version suffix: `Shot_v0002.mov`, where
  3.x wrote `Shot_v02_v0001.mov`. The counter continues from 3.x names in the
  same folder. Smart versioning off writes `Shot_v0001`. The reported version
  is four digits too (`v0002`).
- **DCC bridge on a network address** (`RADIANCE_ALLOW_REMOTE_BRIDGE=1`):
  `queue` must be signed with the shared DCC token from
  `RADIANCE_DCC_AUTH_TOKEN` or `~/.radiance/dcc_token` (the one the Nuke
  listener already uses): `ts`, a single-use `nonce` and `sig`, as
  `radiance.core.dcc_auth.sign_queue` builds them. The token itself is never
  sent. Loopback, `ping` and `status` are unchanged.
- **The DCC bridge refuses HTTP.** A connection whose first line is an HTTP
  request is closed, so a web page can no longer queue a prompt through a
  loopback bridge with `fetch()`.
- **Controls that now act:** Bit Depth Degrade `restore_from_quantized`,
  Sampler CFG++ (Perpendicular), and Denoise `motion_compensation` (only with
  `temporal_blend` above 0, which is not the default). A saved graph that set
  them gets a different result from 3.x, which ignored or under-did them.
- **One default OCIO config.** The Write/Read colour options, the HDR OCIO
  nodes and the OCIO manager now all use `$OCIO` when it loads, else the ACES
  studio config Radiance sets up. Before, two of them fell back to the bundled
  CG config, whose colour space names differ.
- **HDR video needs 10 bits.** PQ or HLG with "MP4 (H.264)" or "MOV (DNxHR
  HQ)" now stops with an error naming H.265 10-bit, ProRes 422 HQ and ProRes
  4444; before, it wrote an 8-bit file tagged as HDR. PQ H.265 files are now
  HDR10: a mastering display (P3-D65 or Rec.2020, 1000 or 4000 nits; P3-D65
  1000 by default, chosen in Write's `hdr10_mastering_display` or Deliver's
  HDR10 Display) and MaxCLL / MaxFALL measured from the frames.
- **Viewer Deliver is back:** File > Deliver Master… opens the graded-master
  export as a dialog (it had no way in since the Pro viewer layout). It offers
  PQ (HDR10) and HLG; with either one the 8-bit formats are disabled and an
  8-bit choice moves to MP4 (H.265 10-bit), and the server refuses an 8-bit
  HDR master too. The format and colour space lists are now exactly what the
  server accepts: ProRes 4444 XQ, HDR Log, JPEG, GIF and WEBP are gone, and
  ACES2065-1, ACEScct, V-Log, Canon Log 3, RED Log3G10 and DaVinci
  Intermediate, listed but refused before, now deliver. HDR QC reports the
  peak in nits (scene-linear 1.0 = 203 nits) and flags PQ above 10,000 nits;
  no AMF sidecar is written for a PQ or HLG master.
- **Deliver refuses NaN and infinite pixels** (HTTP 422, nothing written) and
  names the first bad frame; QC used to pass them as "peak ≈ nan nits".
- **Deliver's "Soft Clip Highlights" is now "Legal Range (16–235)", off by
  default.** It always was an RGB clamp to 16–235, not a highlight roll-off,
  and being on by default put black at 16 in every PNG master. It no longer
  applies to PQ or HLG images at all. An API client that relied on the old
  server default sends `soft_clip: true`.
- **HDR QC measures clipping where the encoder clips:** each frame in linear
  Rec.2020, against PQ's 10,000 nits or HLG's 1000-nit display (a saturated
  colour clips in HLG below 1000 nits). HLG above its range was a QC pass.
- **Restoring the oldest version at the 50-backup limit** no longer deletes
  it: the pre-restore backup evicts the next-oldest, and the swap is atomic.
- **Workflow previews** obey the .rad archive limits (entry count, expanded
  size) and an 8 MB preview cap, answering 413 instead of expanding them.
- **Image sequences:** a write that leaves frames of the same name from an
  earlier, longer or differently numbered render in the folder now says so
  (log, and a Deliver warning); the frames are not deleted. A stream of
  unknown length with overwrite off no longer overwrites a later frame of an
  existing sequence.
- **ffmpeg deadlines cover the pipe:** a decode or encode with a timeout now
  stops at it even when ffmpeg stalls mid-stream (a blocking read or write
  used to wait forever).
- **Camera log input** (`apply_input_transform`, used by HDR Analysis on log
  and ACEScct) now converts the camera gamut to Rec.709 primaries after the
  curve; it decoded the curve only. Neutrals are unchanged, saturated colours
  and the measured peak and clipping on saturated log content change.
- **Installed upscale and face models are checked once.** The first run after
  upgrading hashes each one against its pinned SHA-256 (records the pass in
  `<file>.radiance-sha256`, tied to the file's inode and change time). A file
  that does not match is moved to `<file>.radiance-mismatch` and the pinned
  one downloaded, or reported when downloads are off; it is never used
  silently or overwritten.
- **Nuke push** reports `UNCONFIRMED` when Nuke does not reply before the read
  timeout, drops the connection, or is busy (the listener now answers
  `PENDING` after 10 s); it reported `OK`, or `FAILED` for a busy Nuke whose
  command still ran. Update `scripts/start_nuke_server.py` in Nuke too.
- **Downloads.** The ACES config manager's download needs download consent
  (`RADIANCE_ALLOW_DOWNLOADS=0` refuses it) and is checked against a pinned
  SHA-256. Whisper model downloads ask for consent too (weights already in
  whisper's cache, including `large` as `large-v3.pt`, need none).
- **Viewer grade controls mean something different.** Contrast is a power
  curve about 18% grey (pivot default 0.18, was 0.5 linear), Temperature and
  Tint are white-balance gains in stops (were added colour), and printer
  lights are 12 points to the stop (were 50). The same grade now looks
  different from 3.x; re-check any grade you rely on. Deliver masters and the
  Grade Apply node use the same maths, so they still match the screen.
- **Viewer exports.** Grade `.cube` files are 65-point LUTs with ACEScct (AP1)
  in and out, so HDR survives (about 7 MB); the domain and input transform are
  in the title, comments and file name. CDLs fold in exposure, white balance,
  contrast and printer lights, use Power = 1/gamma, and list what they could
  not hold. Save PNG names end in `_sRGB` or `_DisplayP3`.
- **Viewer temp files** are named `<prefix>_<token>_<frame>` and no `.rpick`
  is written. Saved workflows keep a small reference to the result instead of
  every frame entry; workflows saved by 3.x still load.
- **Viewer keys and tools moved.** Full Screen is Shift+F (browsers keep
  F11), the Ref Wipe tool is Shift+R, Alt+1 to Alt+6 open the panel tabs,
  numpad 0 to 8 zoom (they nudged printer lights), 2 zooms to 200%, and P
  does nothing. Blade, Adjust (which added a hidden contrast and saturation)
  and the V1/V2 target are gone from the timeline. Fit now fits the picture
  above the floating transport, so it is a little smaller. Double-click on
  the f/ or gamma box selects its text; Alt+click resets it.
- **Nuke listener protocol 3.** `tools/nuke_connector.py` and
  `scripts/start_nuke_server.py` now sign a timestamp and a single-use nonce
  with each command. Update the listener inside Nuke together with the
  package: protocol 2 is refused (it could be replayed), and an old listener
  does not understand protocol 3.
- **Write `filename`** may not leave `output_path`: an absolute path, a drive
  letter or `..` is refused. A subfolder inside `output_path` still works.
- **Viewer workspaces.** The Simple / Advanced switch is now Review, Color
  and Inspect. Review is the old Simple layout; the others use the Advanced
  layout and each shows the panel tabs it needs (a shortcut to a hidden tab
  moves to the workspace that has it). A graph saved in Advanced opens in
  Color; one saved in a 4.0 beta's Compare or QC workspace opens in Inspect.

### Added
- **New shot in the Project Manager.** Inside a project, **New shot** (the
  header button and the Shots page) asks for the shot name, with the next free
  one filled in (SH010, SH020…; "40" becomes SH040, a taken or malformed name
  is refused). The shot joins the project at once as *Not started*, and the
  canvas opens a new empty workflow tab (the graph that was open is kept), so
  the artist starts from any template. The shot stays selected: its first
  **Save canvas as a version** writes `SH040_v001`. With no project, New opens
  the Starter as before. Routes: GET/POST `/radiance/projects/{id}/shots`.
- **Delete a gizmo straight from the library**: a trash button on each tile of
  the Gizmos page (shown on hover or focus), and the Delete key on a focused
  tile. As before, the file moves to gizmos/.trash after a confirmation.
- **First-start checks** on the Models page and the tour's Set up page, each
  with a status and, where it can, a fix: the OCIO config and its ACES 2.0
  SDR/HDR views; ffmpeg's H.265 10-bit and ProRes encoders; Write's default
  folder (`~/radiance_output`), with free space and a Make the folder button;
  Hugging Face reachability, whether a token is set (never the token) and
  which gated licences still need accepting; the display (HDR, P3) and WebGL 2
  with float targets. POST `/radiance/setup/fix` makes the server-side fixes.
- **Gizmos page** in the Radiance page: every saved gizmo with its inputs,
  outputs, knobs and the nodes inside, whether it is in the node menu yet,
  and Add to canvas, Export, Import and Delete (to a trash folder).
- **Models page and a Set up step in the welcome tour.** They check the GPU,
  memory, disk and PyTorch/CUDA, create `models/radiance`, download RUDRA
  ACES 2, and list and download what each local workflow needs into the
  folders ComfyUI reads, each file pinned to the Hub's commit and checked
  against its SHA-256 (`config/model_catalog.json`,
  `tools/build_model_catalog.py`).
- **Read `fps` and `audio` outputs** (see the upgrade notes).
- **One Radiance page** (`js/studio.html`): Home, Workflows, Assets,
  Shots and Renders in the Viewer V5 look. It replaces the Workflow Library,
  Project Manager and Assets dashboards and uses the same routes and the same
  canvas messages. Home shows what to continue, what needs you (shots in
  review, retakes, failed renders) and three ways to start. Workflows shows
  every card with filters (Make HDR, Generate, Video, Deliver, API, Saved by
  you) and opens or adds one to the canvas. Assets takes dropped files and
  bins. Shots shows statuses, versions, outputs and notes, and approves or
  asks for changes. Renders reads ComfyUI's history. The GPU card frees memory.
  Every launcher (the top-bar button, the Project Manager node, the canvas menu,
  the tour) opens it.

- **Workflows use the RUDRA features.** New **SDR → HDR Analytic** (Load Still
  → Region → Analytic → Viewer with Rebuilt by AI → RUDRA Master Write: EXR,
  mattes, brackets, sidecar; no model). **HDR delivery** now peak-fits the HDR10
  output to 1000 nits and writes HDR10+ / Dolby Vision metadata, carried into
  the H.265 file. **SDR remaster** gets suggested AI fill prompts, Shot Hold
  and a flicker report. 40 workflows, each with its Library card.
- **SDR → HDR Analytic (RUDRA)**, RUDRA's model-free route, ported from the
  RUDRA desktop app (Apache 2.0, commit 74f03b6): the inverse of the curve that
  made the SDR (BT.1886, RUDRA's default; BT.1886 shadows; ACES; Hable; AgX;
  camera log; plain clip), clipped highlights rebuilt with no model (partial
  channels from the ones that survived, a smooth fill and dome for a blown sky,
  a peak and falloff for lamps and the sun, `clip_peaks` to set a region's
  peak in nits), Highlight detail, the anchor to source exposure, chroma carry,
  grain settle and the master exposure. Outputs the filled and estimated
  (fully clipped) masks and a report. Held to RUDRA's own native output on
  committed goldens (worst pixel 0.06 stop; tests/test_rudra_analytic.py).
  Measured at about 15 s per 4K frame on the CPU when much of the frame is clipped.
- **RUDRA Region, RUDRA Calibrate and HDR Region EV (RUDRA)**, the rest of
  RUDRA's reconstruction controls, wired into SDR → HDR Analytic. Region:
  limit the reconstruction to a range of the SDR's brightness (Highlights +
  shadows, each with its level, softness and strength, or one Band); outside
  it the plain inverse, bit for bit. Calibrate: up to three anchors (an SDR
  code or a position on the frame, and its nits) over the source curve, or a
  fit to a graded HDR reference of the same frame (refuses anchors that are
  not monotone). Region EV: three bands of nits pushed in stops with soft
  edges, each optionally limited to a mask, after the exposure. SDR → HDR
  Analytic also takes a `mask`: the reconstruction acts only inside it. All
  held to RUDRA's native output (tests/test_rudra_analytic.py).
- **RUDRA Master Write**, and SDR → HDR Analytic's new `mattes` and `regions`
  outputs: the master written the way RUDRA 1.1 delivers one. Beside
  `<name>.exr` (stamped with `rudra:*` provenance and its chromaticities):
  `<name>.mattes.exr` (rudra.highlight, shadow, changed, region, class,
  confidence, and rudra.generated split into highlight / shadow when an AI Fill
  mask is connected), `<name>.regions.png` (each pixel preserved, follows,
  reconstructed, estimated or generated, in colour), EV brackets at −2 / 0 /
  +2 EV read back from the EXR with a preview-to-export check, and
  `<name>.json` with the source and checkpoint SHA-256, build commit, settings
  and the class shares. Mattes and classes held to RUDRA's native output.
- **HDR Peak Fit, HDR Dynamic Metadata, HDR Flicker Report and HDR Shot Hold
  (RUDRA)**, RUDRA's delivery steps for a master or a movie batch. Peak Fit:
  the shoulder to a display peak, and for a colour still too bright for it,
  Keep luminance (RUDRA's default: saturation given up) or Scale (brightness
  given up). Dynamic Metadata: MaxCLL / MaxFALL, Dolby Vision L1 per shot
  (`_dovi_generate.json` for dovi_tool, profile 8.1), HDR10+ per shot
  (`_hdr10plus.json` for x265 / hdr10plus_tool, and the scene analysis) and
  `_hdr_analysis.json` in nits and PQ codes; shots from Scene Cut Detect or
  RUDRA's own test. Flicker Report: the HDR's exposure change beyond the
  source's, frame to frame and per area, in EV. Shot Hold: where the source
  is still, the HDR's gain is held across the shot and reset at each cut.
  Held to RUDRA's own output (tests/test_rudra_delivery.py).
- **Load Still (RUDRA)** and a `source_primaries` / `source` input on SDR →
  HDR Analytic: a still's EXIF orientation is applied and its colour tag read
  (ICC profile, PNG cICP / sRGB / cHRM: Rec.709, Display P3, Rec.2020, Adobe
  RGB), and the master is made from those primaries, as RUDRA does, so a
  Display P3 phone photo keeps its colours and a portrait one is upright. A
  profile RUDRA does not know is reported and read as Rec.709.
- **RUDRA Fill Prompt**: RUDRA's nine AI fill prompt presets and its
  suggestion from the shot's clipped areas (sky, sun, lamp, window, glints,
  flame, shadow detail), with no model, for SDR → HDR AI Fill's prompts.
- **Write: `hdr10plus_json`**. PQ into MP4 (H.265 10-bit) carries the HDR10+
  JSON from HDR Dynamic Metadata (its new `hdr10plus_path` output) as ST
  2094-40 dynamic metadata (x265 `--dhdr10-info`), checked before writing
  (a file, one entry per frame); the receipt says whether the video carries it
  (an x265 built without HDR10+ writes HDR10 only, with a warning).

- **RUDRA ACES 2.0 and its lock** (SDR → HDR Universal and Recover). The
  model that passed RUDRA's held-out test: at the delivered exposure within
  0.1 code RMS of the plain ACES 2.0 inverse (not better), better at −3 and
  +3 EV and in highlight colour; one production and one camera. The lock
  (stage 6b, registered arm `lock_dqs050g`) is ported from RUDRA's oracle and
  matches RUDRA's own golden. The package (contract major 3) is pinned to the
  Hugging Face commit that published it, each file checked by SHA-256. A
  replaced file of the same size as its predecessor is now told apart by hash,
  so an installed 1.0 is not taken for 2.0. Universal's report counts the
  pixels the lock held.
- **ACES 2.1.** On OpenColorIO 2.6 the ACES 2 reference transforms (the ACES
  2.0 Output Transform node and the display previews) use the built-in studio
  config v5.0.0 (ACES 2.1), else v4.0.0 (ACES 2.0) on OCIO 2.5; Write's
  default was already the newest built-in config. Its Output
  Transforms give the same values as ACES 2.0's (every shared view checked);
  it adds Apple Log 2 and renames the P3-D65 display. RUDRA ACES 2 keeps the CG
  config v4.0.0 it was trained on. The browser Viewer's OpenColorIO
  (WebAssembly) is now 2.5.2, the version RUDRA ACES 2 pins (was 2.5.0).

- **RUDRA 1.1.0's stages in RUDRA ACES 2** (SDR → HDR Universal and Recover):
  the highlight ceiling (nothing in the master is brighter than the ACES 2.0
  view's inverse of display white, about 128 in ACEScg; always on, as in
  RUDRA), the highlight / shadow bands (`aces2_bands`, `aces2_tau_high`
  254, `aces2_tau_low` 5: the model's result only there, the exact plain
  inverse between) and Clean shadows (`aces2_clean_shadows`, edge-preserving
  denoise of source codes 40 and below). Bands and Clean shadows are off by
  default; the inputs are appended, so saved graphs are unchanged. Universal's
  report gives the pixels capped, constrained and still off and, apart from
  those, the pixels where the ACES 2.0 view itself cannot hold the source
  (its plain inverse is off there too).
- **ACES Metadata File beside ACES EXRs** (Write, `aces_amf`, off by
  default): an AMF v2.0, as RUDRA writes, one per sequence or image, naming
  the ACES 2.0 SDR Rec.709 output transform and, for ACEScg, the ACEScg to
  ACES2065-1 input transform. RUDRA's document byte for byte for the same
  request, and valid against the Academy's schema (vendored for the tests).

- **API workflows with RUDRA** (25): one per provider's current image or
  video API node: Nano Banana 2.1, Seedream 5, GPT Image 2.5, FLUX 3, Qwen
  Image 3, Wan, Ideogram V4, Recraft V3, Kling 3.0, Grok, Luma UNI-1 for images;
  Seedance 2.5, Wan 2.7, Veo 3.1, Kling 3.0, MiniMax H3, Runway Gen-4, Luma Ray
  3.2, Vidu Q3, PixVerse V6, LTX 2.5, FLUX 3 Video and Grok Video for video; and
  Nano Banana stills animated by Seedance and by Wan 3.0. Each lifts the result
  with SDR → HDR Universal (RUDRA ACES 2) and has AI Fill bypassed and ready.
  Built in ComfyUI 0.43's own frontend and validated by its server.
  They sit in `workflows/` as `api_*.json`, so ComfyUI's Templates menu lists them
  (it reads only the top level of `workflows/`), and the README lists the two
  kinds separately.
- **Local workflows for LTX 2.3, LTX 2.5 and still images** (5), each with its
  card in `workflows/official/Local/`. `ltx23_hdr.json` and `ltx25_hdr.json`
  (two passes) and their `*_3stage_hdr.json` versions (two 2x upscales; the
  LTX 2.3 one has a switch for its Detailer LoRA) turn text or an image into
  video with sound, Dev or Distilled, then an EXR master through SDR → HDR
  Universal (RUDRA ACES 2); keyframes, a low-res preview, HDR10 and SDR MP4s
  and AI Fill are ready but bypassed. `t2i_i2i_hdr.json` runs the still-image
  models in one file: text to image, edit with up to two references, or image
  to image, into an SDR PNG and an HDR EXR master.
- **Smart Backdrop reads each node's category:** Read and Write make an
  Inputs / Outputs backdrop (it was a grey "Backdrop"), the Prompt counts as
  generation (it counted as HDR, for "Encoder" in its name), and a selection
  that is mostly bypassed makes an Optional one. Native nodes count too.
- **Lock Backdrop works with Nodes 2.0:** a selected backdrop has a lock
  button in the selection toolbar (and Lock / Unlock in the canvas menu, for
  the backdrop under the pointer or selected). Hold Ctrl, Shift or Alt to
  select a locked one.
- **A welcome tour.** On first install Radiance opens a six-page tour (what's
  new, workflows, the Viewer, backdrops, gizmos, where to learn more), each
  page with one thing to try; after an update it opens one What's new page.
  It waits for ComfyUI's own first-run dialog to close. "Don't show at
  startup" (also Settings > Radiance > Welcome) turns it off, and Radiance
  Tour opens it any time: in the ◎ Radiance menu at the top (with Project
  Manager, Workflow Library and Assets), in Help, and in the canvas
  right-click ◎ Radiance menu.
- **Project Manager node:** its fallback buttons opened a broken address
  (`${_EXT_BASE}` was in plain quotes); they open the Manager, Library and
  Assets again, as do the Studio node's.
- **A loaded graph opens the viewer the way it was saved.** Loading a graph
  switched the viewer to Advanced without rebuilding its panel, so it showed
  all seven tabs on Inspector (the 3.x layout) and ignored the saved
  workspace. It now opens in the saved workspace with that workspace's tabs;
  a graph saved before workspaces existed opens in Color.
- **Shipped workflows open the viewer in Review.** In a 620 x 540 node, Color
  left the picture a strip beside the 520 px panel. Review gives the node to
  the picture; Color, Inspect and Review are one click away. The Starter's
  large viewer stays in Color.
- **The Starter has a Library card** like the other workflows, and a test
  checks that every shipped workflow has one.
- **The Workflow Library ships its official cards.** Every API workflow and
  the local ones have a card in `workflows/official/API/` and
  `workflows/official/Local/` (.rad v3: the same graph as the JSON in
  `workflows/`, a cover, and the title, kicker and tags the Library shows), so
  a clean install opens a full Library instead of an empty one. A test keeps
  each card's graph equal to its JSON.
- **Removed `workflows/official/wan22_t2v_hdr_universal.json`.** It described
  v3.1.2 with retired checkpoints and the Templates menu could not reach it;
  `wan22_hdr_shot_plates.json` is the WAN 2.2 workflow. Video workflow notes
  now say what SDR → HDR Universal does: Hybrid runs RUDRA ACES 2 on every
  frame, Expand is the math path.
- **RUDRA 1.0 in SDR → HDR (RUDRA ACES 2, Apache 2.0).** Universal and
  Recover run RUDRA's learned ACES 2.0 model by default (`learned_backend`
  Auto, or `RUDRA ACES 2`): the staged contract `rudra_native_aces_v2_staged`
  v2 ported from RUDRA 1.0.1 (OCIO's built-in ACES 2.0 CG config, the
  TorchScript network stage, compose, hybrid64 clipped smoothing, the
  appearance constraint), matching RUDRA's own reference bit for bit on the
  test frames. The result is an ACEScg master (diffuse white = 1.0 = 203 nits)
  whose ACES 2.0 SDR view keeps the source's 8-bit codes; Linear and AP0 carry
  it unclamped, PQ and HLG go to Rec.2020 straight from AP1. New inputs
  `aces2_strength`, `aces2_saturation` (RUDRA's trims) and `aces2_package`;
  a new last output `reconstructed_mask` (RUDRA's `rudra.reconstructed`) on
  both nodes. The package (~3 MB, pinned commit, SHA-256 checked) downloads on
  first use into `models/radiance/RUDRA_ACES_2`. The 3.x pixel and temporal
  models stay as fallbacks, labelled non-commercial in the report.
- **SDR → HDR AI Fill (RUDRA v3).** New node: Wan2.1-VACE-1.3B with the FXTD
  LoRA draws the shape inside fully clipped highlights of an ACES 2 master and
  RUDRA's estimator sets their brightness (±3 stops offset), in 33-frame
  windows overlapping by 8. Highlight and shadow prompts. No 8-bit code of the
  master's ACES 2.0 SDR view changes and untouched pixels are bit-identical;
  `generated_mask` marks what was drawn. Its package (271 MB) and the Wan base
  model (7.7 GB; the 11.4 GB text encoder only for a custom prompt) download on
  first use, pinned, hash-checked and resumable. Needs about 16 GB of VRAM.
  Experimental.
- **AI Fill (RUDRA v3) catches up with RUDRA 1.1 and 1.2.** Three inputs,
  added after the old ones so saved graphs keep their values: `focus`
  (`region`: one box round what the shot fills; `areas`: one box per group of
  clipped areas, each drawn at up to the working size, so two lamps at
  opposite edges of a 4K frame each keep their detail), `fallback` (`spikes`:
  a frame whose fill flickers is returned as the master's own frame) and
  `prompt_strength` (0 to 2; 1 is the gated behaviour). The report gives the
  boxes, their detail gain and the frames that fell back. Defaults are v3's.
- **SDR → HDR AI Fill v4 Re-render (RUDRA, experimental).** New node, from
  RUDRA's `feat/genfill-v4-finish` (12 Nov 2026): Wan VACE with the v4 LoRA
  draws a whole bright region again (a window, an open door, a sky parked just
  under white), not only fully clipped pixels. The regions come from the SDR
  source wired into `source`; the finish is RUDRA's app's (source colour,
  3.3 x SDR white crossfaded in from code 240, dark detail at most 0.3 stops,
  smoothing 0.8, near-white sources only). Inside the region the SDR codes are
  not kept; outside it every pixel is the master's. This port matches the
  12 Nov research build (LoRA `95d707eb…`). The LoRA published on 15 Nov
  (AI fill v4.3, `406b1dc7…`, RUDRA 1.2.4) runs with settings this port does
  not have yet (independent windows, calm 0.9), so the node is hidden for 4.0
  and its LoRA is never downloaded; 4.1 brings it in line with v4.3.
- **Zero setup for SDR → HDR.** `install.py` installs diffusers 0.35+ (an
  older one is upgraded; Wan VACE needs it) and fetches RUDRA ACES 2 into
  `models/radiance/RUDRA_ACES_2`, so the learned path works offline from the
  first queue. `RADIANCE_ALLOW_DOWNLOADS=0` still turns every download off.
- **EXR MultiPart writes RUDRA's mask channels:** optional `rudra_reconstructed`
  and `rudra_generated` masks go into the beauty part as `rudra.reconstructed`
  and `rudra.generated`, the names RUDRA's tools read.

- **FLUX 3 Image Klein** (Black Forest Labs, 15 October 2026), base and
  step-distilled. Needs a ComfyUI with FLUX 3 support (0.41.1, or a build from
  15 October 2026 on); an older one stops with an update message rather than
  loading the text encoder as the wrong one.
  - **Loader:** presets "Flux.3 Klein" and "Flux.3 Klein (Low VRAM)" (int8 /
    nvfp4 files only, CPU offload). Auto-Detect recognises the FLUX 3 DiT from
    its keys. Files: the FLUX 3 transformer (`diffusion_models`), Qwen3-VL-4B
    (`text_encoders`, loaded as CLIPType FLUX3) and the Flux.2 VAE. The
    weights are gated on Hugging Face and are not downloaded by the Loader.
    BFL's current file names (`flux3-image-klein-*` distilled,
    `flux3-image-klein-base-*` base) and its first ones (`flux3_image_klein_sd_*`
    distilled, `flux3_image_klein_*` base) are both recognised.
  - **Sampler:** base runs 50 steps at cfg 3.5, distilled 16 steps at cfg 1,
    euler / simple (the official templates and BFL's reference). Base and
    distilled are told apart from the weights (the distilled model's flow-map
    head), so this works without model_meta and with ComfyUI's own loaders.
  - **Resolution:** model type "Flux.3 Klein (128ch)" (16x, its own VRAM figures).
  - **Prompt:** up to 10 reference images for editing, encoded as ComfyUI's
    Reference Multi Latent does (resolution 1024: about 1 MP; 0: native size
    up to 16 MP); the output latent takes image_1's size. Cite them as
    `<ref_image_0>`, `<ref_image_1>`... A layout table from "FLUX 3 Image
    Layout Prompt" at the end of the prompt reaches the encoder unchanged.
  - FLUX 3 (the larger multimodal model) has no downloadable weights yet.
- The Flux.2 Loader presets and the Sampler's Flux.2 Klein file rule no longer
  match FLUX 3 Klein files (both read "klein" in a file name).
- **Prompt upsampler** for FLUX 3 Image Klein and Qwen-Image 2.1, optional and
  off by default. The Loader's new `upsampler` slot loads the family's
  upsampler (`qwen3.5_9b_flux3_prompt_upsampler_*` or
  `qwen3.5_9b_qwen_image_2.1_pe_*`) and sends it out of `upsampler_clip`.
  Connect it to the Prompt's `upsampler_clip` and turn on `upsample_prompt`:
  the presets pick the file only while the switch is on (None otherwise, so
  the 9B model is never loaded for nothing). It rewrites
  the built prompt with ComfyUI's Generate Text, the model authors' system
  prompt and the official templates' sampling (with reference images, the
  edit instructions, and it sees the images). `positive_text` shows the
  rewrite; `upsampler_seed` makes it repeatable. Needs a ComfyUI whose
  Generate Text takes a system prompt.
- **FLUX 3 layout boxes in the Viewer:** Tools > FLUX 3 Layout Boxes. Drag on
  the picture to draw boxes (kept in image coordinates, saved with the node),
  describe each, and Send to Prompt writes them to the Prompt's new `layout`
  input as the table ComfyUI's FLUX 3 Image Layout Prompt writes (bbox
  `[ymin, xmin, ymax, xmax]` on a 0–1000 grid). Cite them as `<obj_1>`... The
  Prompt checks the table and refuses it for any other family.
- **LTX guidance in the Sampler** (LTX 2.3 / 2.5 only): `ltx_guidance` adds
  Lightricks' guidance for the Dev model through ComfyUI's LTXV STG and
  modality nodes. Modality guidance keeps sound and picture coupled
  (lip-sync, sounds that follow the action); STG on block 28 steadies
  structure and motion but can harden skin. Recipes: Off, Modality,
  Modality + STG (early: STG stops halfway), Modality + STG (full), and
  Custom (`stg_scale`, `stg_end`, `modality_scale`, starting from the recipe
  it replaces). Each active guidance adds one model pass per step. The LTX
  2.5 LowRes preset uses Modality + STG (early) with `guidance_rescale_phi`
  0.45; the other LTX presets and Auto leave it Off. Not applied to
  `refiner_model`. Needs a ComfyUI with LTX 2.5 support. Export Preset now
  saves these settings, `audio_cfg` and `guidance_rescale_phi` too.
- **Guidance rescale per modality on LTX 2.3 / 2.5:** `guidance_rescale_phi`
  rescales video and audio against their own spread, as Lightricks' guider
  does. It used one spread for both, which the video decided. With
  `ltx_guidance` active it also applies at cfg 1.
- **Selectable HDR10 mastering display** for PQ H.265: Write's
  `hdr10_mastering_display` and Deliver's HDR10 Display (P3-D65 or Rec.2020,
  1000 or 4000 nits). An unknown value is refused with nothing written.
- **Write's `version` steps between runs** with the same control as a seed
  (fixed / increment / decrement / randomize), in the version box; fixed by
  default. Increment rewrites the output on every run, even when nothing
  upstream changed. Saved Writes are now restored by name, so the new control
  does not shift their settings.
- **Write's `audio_codec`** for a video's sound: Auto (PCM 24-bit in a MOV,
  AAC in an MP4), PCM 24-bit, PCM 32-bit float, FLAC 24-bit, AAC 256 kb/s or
  MP3 320 kb/s. ProRes and DNxHR masters used to get lossy AAC. The audio
  settings sit together at the bottom of the node under an "Audio" rule, and
  `audio_source` accepts a quoted path ("Copy as path") and a relative one
  (looked for in ComfyUI's input, then output folder); a path that is not a
  file is reported instead of silently ignored.
- **Write's `write_audio`** for sequences, which used to drop the sound without
  a word: the sound (the `audio` input or `audio_source`) is written as a file
  in `audio_codec` (.wav, .flac, .m4a or .mp3), as long as the frames. By
  default it sits beside them, named like them (`shot_v0001.wav` next to
  `shot_v0001_1001.exr`); `audio_path` takes a folder or a file path.
- **Sequences carry timecode** from `start_frame` and fps (frame 1001 at
  24 fps is 00:00:41:17): every EXR frame has a `timeCode` and
  `framesPerSecond` header, as Nuke and ARRI frames do, and the sequence's
  .wav is a Broadcast WAV starting at the first frame. Resolve read
  00:00:00:00 for both; it now lines them up by timecode (Auto Sync Audio).
- **Prompt tabs:** one Prompt node holds several prompts, each tab with its
  own text, action, negative and settings. Click to show a tab, drag to
  reorder it, double-click to rename it; right-click to duplicate or delete
  it, or "Run all tabs" (one run per tab that has a prompt). "next tab" moves
  on after each run, so a batch count of 3 runs three tabs.
- **Prompt `action`:** what happens over time (moves, dialogue, camera moves,
  sounds), read by video models right after `base_prompt` and skipped by
  image models, so one Prompt serves image and video workflows. It is dimmed
  and marked under an image model.
- **Prompt `text_to_video`** (on by default): off for image-to-video, where
  the image already shows the subject and the look, so a video model reads
  the action alone and the style menus are left out. A video model also runs
  on the action alone when `base_prompt` is empty.
- **Prompt text boxes** size to their text, with drag bars, and every Prompt
  input has a tooltip that says where its words go in the prompt.

### Removed

- SAM Loader, SAM Mask Generator, HDR Latent Encoder, HDR Turbo Encoder (see
  above).
- Six workflows that others already cover: Flux.3 Klein → HDR and Flux.3
  Klein · Reference Edit → HDR (T2I · Edit · I2I → HDR runs both), Flux.3
  Klein · Plate + Render Passes (Multipass Relight), Flux.3 Klein · Prompt to
  Deliverables (T2I, then HDR Delivery), SDR → HDR + AI Fill (SDR → HDR has
  the optional AI Fill) and the Starter (T2I is the starter, on FLUX.2 Klein
  4B). WAN 2.2 · HDR Shot Plates becomes Wan → HDR. 40 workflows ship: 15
  local, 25 API. A graph saved
  from one of them still opens; no node was removed.
- Read Mask and its mask editor (see above). 164 nodes are registered.

### Changed

- **Write's default folder is `~/radiance_output`**, expanded on each machine.
  It used to be the absolute home path of whoever added the node, saved into
  the workflow, so a shared workflow wrote to a folder named after the
  author. A leading `~` now works in any output path.
- **Path defaults are empty, with an example as a placeholder**: OCIO Context
  (empty loads the active config; it was `C:/ACES/config.ocio`), CDL Import,
  Audio Cut and Audio Transcribe.
- **RUDRA AI fill v4 re-render is hidden from the node menu** (ComfyUI dev mode
  shows it): it is a port of the 12 Nov research build, behind the published
  v4.3 (RUDRA 1.2.4). Saved graphs still open it. 120 nodes show in the menu.
- **Environment variables are documented** in docs/ENVIRONMENT.md.
- **One colour palette** across the Radiance page, Viewer, Gizmo editor,
  Project Manager and dialogs: neutral greys, one blue for state, and green,
  yellow and red only for status. Channel colours, scopes, false colour,
  zebra and clipping are unchanged. GPU and memory sizes read in binary GB (a
  24 GB card shows 24 GB).
- **Sampler: Auto matches ComfyUI's native templates** (#97, Albabit). With
  "simple", FLUX.2 and FLUX.2 Klein take the shift from the image's token
  count as Flux2Scheduler does; FLUX.1 Kontext Dev runs at guidance 2.5;
  HunyuanVideo 1.0 runs FluxGuidance 6 without a second CFG; a refiner keeps
  `flux_shift` and `sigmas_override`.
- **RUDRA's lock runs on ComfyUI's GPU** (the one chosen with
  `--cuda-device`), never on MPS, and finishes on the CPU when the GPU is out
  of memory.
- **DSINE's torch.hub code is pinned** to one commit of hugoycj/DSINE-hub.
- **Sampler hides settings that do nothing on the run:** `restart_count`
  without a connected `restart_schedule`, `noise_alpha_start` / `_end` with
  Gaussian noise and `noise_alpha_end` at start_step 0 (they followed
  `restart_count`), `temporal_overlap` while
  `temporal_window` is 0, `force_exact_steps` at denoise 1, and on LTX 2.3 /
  2.5 `temporal_window` / `temporal_overlap` (a packed audio + video latent
  is never windowed) and `noise_type` (only Gaussian noise covers the audio
  stream; it is set back to Gaussian). Custom still shows everything.
- **Sampler guidance settings together:** `guidance_rescale_phi`,
  `ltx_guidance` and its Custom settings sit under `audio_cfg`. The node now
  restores saved values by name, as ComfyUI's frontend allows a node to
  declare (frontend 1.49.6 or later, mid-August 2026); graphs saved before
  keep their values.
- **CFG++ (Perpendicular)** keeps only the part of (cond - uncond)
  orthogonal to the conditional prediction, per batch item (projected
  guidance). It used to be only a cosine cfg schedule per stage, which stays.
  It applies on the refiner's steps too. A cfg function another patch set
  (LTX-AV `audio_cfg`) is left in place.
- **Bit Depth Degrade `restore_from_quantized`** dequantises: eight 3x3
  smoothing passes, each clamped to the values the pixel could have come
  from. The other outputs and the metrics then measure the restored image.
- **Denoise `motion_compensation`** is hierarchical block matching (8x8
  blocks, ±4 at the coarsest level, about ±30 px per frame on large frames)
  with an edge-repeating warp, instead of the best of nine 1-pixel offsets
  with wrap-around.
- **Relabelled, by design:** ACES Compliance `peak_nits` and the Legacy
  output transform's `creative_white_scale` say exactly what they do. Sampler
  `conditioning_clip_target`, Color Space Info `scene_referred` and
  `peak_nits` were already labelled truthfully. KNOWN_ISSUES lists all seven
  as resolved.
- **`hdr/vae.py` split, first slice:** `TileEngine` moved to
  `hdr/vae_tiling.py` unchanged; `hdr/vae.py` re-exports it.
- **`.rhdr` sidecars** are written by one encoder, `core/rhdr.py`, shared by
  the Viewer (fp16, fp32, depth) and the HDR VAE export.

### Viewer

The viewer was reviewed end to end (controls, colour, performance) and these
are the results.

- **Viewer V5: the picture first, three tasks in plain words.** The header
  holds View, Compare and Check; the old Simple | Full switch and the Input
  menu are gone. A glass panel floats over the picture instead of shrinking
  it: Details (size, colour, brightness with a warning when parts are brighter
  than the screen shows, the node's input settings, notes and marks), Compare
  (B, Split, Difference, Flip, B only, A only) and Check (the QC checks and
  the picture's brightness in sentences, each with a Show button for its
  overlay: exposure map, clipping, out of gamut). The bottom bar has a
  filmstrip scrubber and a preview brightness slider, labelled "not saved" on
  the picture. View transforms have names (Film, Plain, TV…) in a Look menu.
  The Full layout is now **Pro tools**, restyled in the same near-black with
  one blue accent; Inter and JetBrains Mono are bundled (OFL).
- **Viewer `regions` input** (optional, last, a socket so saved widget values
  keep their places): wire the Analytic (RUDRA) node's `regions` output into
  it and Check offers **Rebuilt by AI**, the class picture over the frame
  (cyan reconstructed, magenta estimated, yellow generated) with each share.
- **One answer to "what am I looking at?"** The View select in the viewer
  bar is the one display control. With ACES 2.0 applied through OpenColorIO,
  the bar's LUT select and the Grade tab's Output Transform read "ACES
  Filmic" (the curve held in reserve while OCIO loads) and the status bar said
  "Scene Linear / ACES Filmic". The bar's LUT select is gone; View names what
  it resolves to ("Auto: ACES 2.0 SDR", "Custom: Reinhard Tonemap", "OCIO:
  <view>" for a loaded config); Output Transform reads "From View (...)"
  unless a custom curve is picked, and "From View" returns to the last view;
  the status bar shows the whole chain, input → display / view.
- **Nothing floats over the picture.** The viewer bar and the sequence dock
  sit in their own rows under the picture; floated over the canvas, they
  covered the lower half of the frame when zoomed or panned. A still shows
  the transport only (the Ref Wipe tools and V2 lane need a second frame),
  and the V2 hint shows while the Ref Wipe tool is picked. The green frame
  drawn at fixed insets, which looked like a safe-area guide but followed
  nothing, is gone, and the centre cross starts off.
- **The picture gets the room.** The left tool rail is off by default;
  Window > Tool Rail brings it back. Everything on it is elsewhere: the
  channels are a group on the viewer bar (RGB R G B A, lit as they change by
  key or click), Center Cross and Pixel Grid joined the View menu, and the
  rest were already in the View, Color and Tools menus. The right panel opens
  at 520 px (its narrowest) until it is resized. At the 1200 × 800 the
  viewer grows to, a 16:9 frame in the Color workspace went from 358 × 201
  to 643 × 362 pixels. The viewer bar's compare button reads "Show B", so it
  is not mistaken for the blue channel.
- **One compare switch, three workspaces.** The Advanced viewer bar has the
  Review bar's A | B | Wipe | Diff | Blink, one mode lit, where it had B, Wipe,
  Difference and Blink toggles; the header's Compare button, which cycled
  modes without saying which, is gone. The Compare workspace had no compare
  controls of its own and opened on Scopes, so it looked like Inspect; QC was
  one panel tab. Both are now part of Inspect (Inspector, Scopes, Analysis,
  QC), and a graph saved in either opens there.
- **Grade for a colorist.** The Grade tab opens on a live RGB parade and the
  colour wheels, then Exposure; the colour set-up is one line under the
  parade. Input space, Output Transform and the OCIO config moved to a
  Project colour sheet (Color > Project Colour…, or the button in the Grade
  tab; Esc or Done closes it), since they are set once per project, not per
  shot.
- **A neutral surround.** The viewer's greys have no colour cast, blue marks
  state only, and amber is the only warning colour: the peak badge is grey
  until part of the frame is above the display, then amber, never red.
- **A quieter header and status line.** The header keeps Export, Hide Panel
  and settings; the format, aspect, colour and engine badges are gone (the
  file line already says it), and HDR Heatmap is in the Color menu. The
  status line shows position, value, the colour chain, zoom and the peak; the
  bit-depth note shows only for a proxy, and the false-colour legend row only
  while False Color is on.
- **Viewer gain and gamma sit beside View**, marked viewer only: neither is in
  the render or any export.
- **The peak readout is measured against the display you chose.** On an SDR
  view it gives the share of the frame above SDR white; on an HDR view, the
  share above the display peak (1000 nits unless the view names one). Amber
  from 0.1%, and a click turns on False Color. The viewer exposure box reads
  EV (it was labelled f/).
- **Inspect opens on Scopes.** Waveform, parade, vectorscope and the last QC
  run sit in a 2 x 2 (the histogram is under Show), with a 10-bit | % | Nits
  switch above them (Nits only for a PQ or HLG view) and a probe row under
  them: scene linear, nits and stops from 18% grey, the 8-bit display value
  and the pixel. Run QC and Details are in the QC cell. Color keeps its stack.
- **Review: pick what B is.** Grab still keeps the frame as shown and
  compares against it; up to seven stills are kept for the session. The B
  label opens a menu with the compare_image input, the stills (with
  thumbnails), Grab still, Release B and Clear stills. Releasing B keeps the
  stills; File > Pin keeps its own slot.
- **Picking a view, or a custom curve, takes the display back from a loaded
  OCIO config.** The config's transform stayed on the renderer, so the
  picture kept the config's view while the View select named another.
- **Scopes** plot code values from every pixel, in float, with footroom and
  headroom: sRGB white reaches the 100% line (it stopped at 58% under nit
  labels), a single clipped pixel shows, and nits are offered only for a PQ or
  HLG display. The histogram bins code values with a real log mode, the
  sidebar vectorscope draws its targets, and the chromaticity scope plots
  linear light in a known gamut.
- **Readouts:** the probe and status bar decode sRGB-encoded floats (a 0.5
  pixel read EV +1.47 and 101.5 nits; it is +0.25 and 43.5), "Disp" reads the
  rendered value, colour-space labels follow the source (every source said
  ACEScg), File Info names the frame and its size, and EV Range is right on
  frames with pure black.
- **Picture:** Fit averages fine detail in linear light (1-px stripes showed
  1.3 stops dark), the built-in filmic view sits within 3 code values of ACES
  2.0 (it was 1.3 stops brighter), NaN and Inf show cyan and orange with a
  count, the gamut warning and luma use the source and display gamuts, and the
  Display P3 tag follows what the shader writes.
- **Grading:** colour wheels no longer pull the level down while dragging,
  ACEScct mode is the identity at neutral (exact AP1 matrices), Luma Mix keeps
  the luminance after the primaries, and the eyedropper neutralises the picked
  pixel exactly (it overcorrected, and picked the wrong pixel on HiDPI).
- **One CDL and one .cube exporter** that reproduce the screen; the three old
  copies disagreed with it and with each other.
- **Undo, reset, presets:** one undo step per drag covers the whole grade
  (sliders were never undoable and saturation 0 came back as 1), Reset and
  Reset All differ, each section has its own reset, double-click resets a
  slider, readouts are editable, the grade is saved with the workflow, and
  grade presets are in the Grade tab.
- **Curve editor:** the histogram is the float frame on the curve's own axis,
  Alt+drag only pans, curve texels are read at their centres, and negatives
  pass through.
- **Several viewers:** each has its own control panel (a second viewer took
  over the first one's), budgets for frame and GPU memory are shared, and a
  deleted viewer is freed (it kept its frame, up to about 230 MB at 4K).
- **Video files** step, scrub and play by frame at the file's own rate; the
  scrubber moved the counter but not the picture.
- **Sequences:** the frame window is sized by bytes (4K fetched about 13
  frames per step), float frames keep only their half floats, per-frame work
  moved off the main thread, scopes update from one place, and the right
  panel no longer rebuilds under a slider drag.
- **Compare** uses B's float frame through the same grade and view, placed
  1:1 or fitted, instead of the 8-bit preview stretched over A.
- **Errors are visible:** missing files after a restart, an unplayable video,
  a bad sidecar and a lost GPU context each show a message, and the picture
  comes back when the context is restored.
- **Server:** running one workflow no longer deletes another workflow's
  viewer frames, the purge runs after the new frames are written, and a run
  that may not fit on the temp disk warns.
- **Save PNG (Result)** leaves out the viewer f-stop, gamma and overlays.
- **Smaller:** V-Log decode slope 5.6, input auto-detect matches whole words,
  the BT.1886 view says it is for an external display, half-float frames
  filter linearly on WebGL2, the grain loop runs only when grain is animated,
  and the renderer initialises once.
- **Keys:** one keymap drives the keys, the help, the menus and every
  tooltip, so they agree. Keys match by physical key (macOS Option works),
  keep working with the scrubber, a slider or a dropdown focused, and no
  longer reach ComfyUI once the viewer has used them.
- **Reach:** a Masks tab (power window and HSL qualifier with a colour pick),
  scope scale, levels and per-scope view in the Scopes tab, and the OCIO
  config loader in the Grade tab. These were built only in a panel the viewer
  never showed. The menus list every action with its real key, and Ref Wipe
  shows its B frame (it had none).
- **Pointer input:** the wheel honours line and page modes, a trackpad pans
  with two fingers and pinch-zooms, a pen works like a mouse, touch pans and
  pinch-zooms, and drag pan keeps up on HiDPI screens. The f/ and gamma boxes
  stay inside their ranges.
- **Design:** one theme for colour and type, 12 px text at 4.5:1 contrast or
  better in the rail and panels, visible keyboard focus, labelled sliders,
  28 px controls, and a high-contrast setting that changes something. The
  rail scrolls, shows which tools are on, and has no dead items; Pixel Grid
  outlines pixels at 800% and up.
- **Header and status:** the gear opens a settings popover (it hid the
  panel), Hide Panel is its own button, the header shows the package version
  (it said v3.5), and the format chip, bit depth and clip name come from the
  frame. Both zoom readouts agree.
- **Effects** without a depth map say so and disable depth of field; Blades
  skips 1 and 2, which drew a round disc.

### Viewer (review, QC and channels)

- **Review marks.** Alt+drag strokes are stored per frame in image
  coordinates and saved with the node, so they follow zoom, pan and frames.
  D bookmarks a frame, comma and period step between bookmarks, T writes a
  note on the frame. Report (Simple bar, or File > Export Review Report)
  downloads Markdown and JSON.
- **QC run.** Measured checks over every frame (NaN/Inf, over and under
  range, alpha range, premultiplication, flicker), one frame at a time, with
  progress; it can be stopped, and a stopped or incomplete run never reads as
  a pass. The report carries the result.
- **3D Normal channel** from a new `normal` input on the Viewer, beside R, G,
  B, A and Depth; signed or encoded normals are detected once per sequence.
- **Compare:** B follows A by time when B is a video at another frame rate;
  Difference has a gain (x1 to x16) and a signed mode; onion skin shows the
  frames before and after; a hint marks Compare when a B is connected.
- **Scene-linear Difference.** Difference's Display / Scene switch subtracts
  the graded scene-linear values, before the view transform, so HDR plates
  compare on their real values instead of their tone-mapped ones. It needs B
  as a float frame (the compare input); with a pinned still or a preview it
  stays display-referred and the button says so. WebGL only.
- **QC tab.** QC is a tab of the Inspect workspace (Alt+7): run or stop
  the checks, each check with its measured value and the frames it flagged,
  and the flagged frames with what each failed; a frame number jumps there.
- **Deliver render queue.** Add to Queue keeps the current settings and grade
  as a job; Start Queue renders the jobs one after another through the same
  export, each with its status, and a failed job does not stop the rest. Stop
  finishes the job that is rendering and leaves the rest queued. Render Now
  renders the current settings at once, as before.
- **WebGPU** (opt-in) lists every gap where you will read it, and its 3D LUT
  upload is fixed. HDR peak readouts state their BT.2408 assumption.
- **A deleted viewer is freed.** A detached `<select>` kept the whole panel,
  and the viewer, alive once its Grade tab had been opened.

### Fixed

- **Read's file list showed images only.** An MP4, MOV or MXF in ComfyUI's
  input folder never appeared, and the upload button took PNG, JPG and WebP
  only, because the list was marked as an image upload. The list now holds
  every image and video in the input folder; **Upload image or video…** and
  dropping a file on the node take both. Stills get a preview on the node
  too (EXR, DPX, HDR and TIFF tone-mapped for the preview only).
- **QC failed every HDR master.** Values above 1.0 were reported as clipped
  and out of gamut, so an ACEScg or PQ master always got "QC FAILED". QC has a
  `signal` input (Auto, Display 0-1, Scene-linear / HDR): scene-linear reports
  the peak in stops above 18% grey and warns on negative values. The QC
  analysis now runs in the test suite; it was replaced by mocks before.
- **MOV and MP4 had no start timecode.** They now carry the first frame's
  timecode (frame 1001 at 24 fps = 00:00:41:17), as the EXR frames do.
- **Read → Write wrote clips at 24 fps without sound.** Read now outputs the
  clip's rate and audio; the shipped clip workflows pass both to Write.
- **Deliver's AMF** put input and colour-space-conversion transforms in the
  output-transform slot and always named a Rec.709 input. It is now built
  with `io/aces_amf.py`, valid against the ACES AMF v2.0 schema, with the
  grade as an applied CDL look.
- **Prompt "Run all tabs" while another run is being queued** waits for it.
  The frontend queued the tab's run behind the other one and built it later,
  from the tab shown by then, so one tab ran twice and the others not at all.
- **Write: a sequence's audio file that fails** now says the frames were
  written (and where), and the receipt records the error, rather than reading
  as a failed write.
- **Prompt: a wired base_prompt or action that arrives empty (None)** gives
  the "prompt is empty" message instead of an AttributeError.
- **Viewer (issue #74).**
  - Turning B off drops the frame B pinned for itself when nothing else was
    connected. That hidden pin stayed, was shown only in Review, and switched
    every Ref Wipe block off. A pin you set yourself stays, is now shown in
    every workspace (Release B on the viewer bar, File > Release Pinned B),
    and entering a Ref Wipe block while it holds says why the block is off.
  - A Ref Wipe block slipped past the frame window (about +11 or more) now
    fetches and holds its B frames; it showed nothing.
  - Inside a block, a new B (a slip) brings the wipe back after compare was
    turned off, and a compare mode picked inside the block is kept on leaving
    it while a B remains.
  - Menus (File, Edit, View…), the settings popover and the export menu close
    on a click on the ComfyUI canvas, and clicking a menu's own button closes
    it instead of opening a second one.
  - A button clicked with the mouse no longer keeps the focus ring, so a
    shortcut leaves only the active button lit (Tab still shows the ring).
  - The Ref Wipe block label is readable (10 px, was 7 px), and 876 lines of
    unreachable HUD code are gone.

- **Concurrent exports no longer overwrite each other.** Two writes with
  overwrite off (two viewers delivering, or a script and a node) could both
  pick `Shot_v0001`, both report success, and the second replaced the first.
  A name or sequence stem is now claimed while its write runs, and two
  deliveries of one shot at once get v0002 and v0003. Separate ComfyUI
  processes sharing a folder still only see each other's finished files.
- **A queued delivery can no longer export newer frames.** A job queued in
  Deliver kept its settings and grade but looked up the Viewer's frames when
  it ran, so re-running the workflow in between delivered the new plate under
  the old job's name, range and grade. Each job now names the frame set it was
  queued for, and the server refuses it (HTTP 409, nothing written) if the
  Viewer holds other frames by then.
- **The prompt upsampler works from a wheel install.** Its four system prompts
  were not in the package data, so a built wheel or sdist failed on first use.
  The release check now fails on any tracked package file that no wheel ships.
- **Gizmos keep every output of a node** that returns `ui` and `result` (the
  Prompt, the Viewer) or a V3 `NodeOutput`; slot 0 used to receive the whole
  dictionary and slot 1 nothing. Graph expansion, execution blockers and async
  nodes stop with a message inside a Gizmo.
- **Write accepts a list of IMAGE batches** and joins them along the frame
  axis; mismatched sizes are refused by name.
- **Atomic saves on Windows:** concurrent saves of one file failed with "Access
  is denied". Replacements of one file are serialised, and the two transient
  Windows errors are retried briefly.
- The Nuke listener closes a refused connection gracefully, so the protocol 2
  upgrade message is no longer lost to a connection reset (update
  `start_nuke_server.py` inside Nuke).

- **SDR reference conditioning** crashed with every real VAE (it expected a
  dict from `vae.encode`). It takes a tensor or a dict, encodes RGB only, and
  warns when a video VAE drops reference frames.
- **Delivery** reports status "partial" with a warning when its 2x AI upscale
  fell back to bicubic.
- **Flux.2** is detected as `flux2` when `model_meta` is not connected
  (longest config pattern first).
- **Project Manager** saves graphs the library can reopen and parse; shot and
  version names split on any non-alphanumeric boundary.
- **Asset upload** keeps an existing file (the new one becomes `name_1.ext`)
  and removes its partial file when aborted.
- **`/radiance/media/*`** answers the same for a missing file and one outside
  the allowed roots, so it no longer reveals which files exist.
- **Shot status** cannot be written outside the workflow library.
- **Video encodes** go to a hidden sibling file that replaces the output only
  on success, so a failed, timed-out or cancelled encode leaves any previous
  master intact; masters keep normal file permissions and overwrite off never
  clobbers.
- **A video written from a stream of unknown length** kept only as many
  frames as its audio was long; the audio is now padded instead.
- **fp16 `.rhdr` writes** clamp finite overflow to ±65504 everywhere (the VAE
  export and the depth sidecar wrote inf for large finite values) while a true
  Inf or NaN stays one, so the viewer can flag it; the VAE export's path guard
  works again.
- **MoGe-2** is checked against its pinned SHA-256 after download, and each
  **Marigold** file against the Hub's hash at the pinned commit; a mismatch
  deletes the file. A Marigold download whose check could not run (rate
  limit, network) is checked again on the next run instead of being used.
- **Reading:**
  - Image sequences report the frame rate their EXR, DPX or Cineon header
    declares (24 only as a stated fallback; DPX's float rates snap, so 23.976
    is 24000/1001); every sequence said 24.
  - Video reads work with only ffmpeg installed (imageio-ffmpeg ships no
    ffprobe): the stream is probed from ffmpeg's banner.
  - `raw` on a video skips the colour-tag decode and any OCIO override, as it
    does for images.
  - Formats only OpenImageIO reads (Cineon, RLA, IFF, ARRIRAW and others) go
    to OpenImageIO instead of failing in Pillow, with an install hint when it
    is missing; `.pic` (Radiance RGBE) is read as float HDR.
- **RGBA:** Tier 2 upscale, SeedVR2 and an external `UPSCALE_MODEL` carry alpha
  (resized to the output; the model sees RGB), Face Restore keeps the input
  alpha (it wrote the face's red into alpha), Focus Peaking keeps alpha, and
  Split View, Contact Sheet, Flipbook GIF and Preview Server accept RGBA and
  show RGB (they raised, or the GIF's colours were scrambled). Video Assembler
  joins RGB and RGBA frames (TEN-007).
- **AI Upscale** honours `RADIANCE_UPSCALE_OFFLINE` and says why a model was
  not downloaded.
- **DCC Bridge:** export from an image sequence works (it always failed on an
  unknown colour space name); at most 16 connections are served at once (8 per
  address), a request line must arrive within 30 s, and the server stops
  when ComfyUI exits.
- **Audio Transcribe:** chunks of a split segment each get their own start
  and end; they all started at the segment start.
- **Startup** ends on a warning naming any missing required dependency, and
  a failure inside the dependency check no longer stops Radiance loading.
- **OCIO:** a broken `$OCIO` falls back the same way everywhere (the ACES
  Config Manager's Detect included), a config set after the first use reaches
  the writer, an edited config file is read again, and the OCIO manager
  accepts an `ocio://` URI (used when the package folder is read-only).

### Known limits

- Sequential offload still switches ComfyUI to LOW_VRAM for the rest of the
  session (P2-4); nothing Radiance can hook is scoped to one prompt.
- The multipass model weights (Depth Anything V2, DSINE) download from
  `main` without a pinned hash; they are consent-gated and log the digest.
  DSINE's torch.hub code is pinned.
- The package is about 72 MB; 58 MB of it is the workflow library, mostly
  the example images inside five video workflow cards.
- GPU timings and DCC round trips need hardware and were not run for this
  beta. The Nuke 17 and Resolve checks added in this release (missing paths,
  frame counts) are tested against stand-ins, not the real applications.
- WebGPU is still missing masks, qualifiers, OCIO, the heatmap and more (see
  KNOWN_ISSUES.md); WebGL is the default and the tested path.

## [3.5.4] - 2026-10-02

Registry release. 3.5.0, 3.5.2 and 3.5.3 were published but held as
"flagged" by the Comfy Registry security scan, so the registry kept serving
2.3.3. No node behaviour changes; this release removes what the scan flagged.

### Changed

- **Environment variables:** `OPENCV_IO_ENABLE_OPENEXR` and
  `KMP_DUPLICATE_LIB_OK` are set in one place only,
  `configure_runtime_environment()` in `config/env.py`, at package init. The
  duplicate writes in `__init__.py`, the Viewer and `image/upscale.py` are
  gone. `KMP_DUPLICATE_LIB_OK` is a default, so a value you export wins.
- **ACES config download** no longer rewrites `$OCIO` for the whole ComfyUI
  session. The node returns the config path; wire it into OCIO Context, or
  export `OCIO` before launch to make it the default.
- **Resolve import:** `PYTHONHOME` is passed only to the Resolve worker
  process on Windows, not set inside it.
- **Nuke bridge hint:** the "Nuke not reachable" message now suggests
  `import runpy; runpy.run_path('<path>/start_nuke_server.py')` instead of
  `exec(open(...).read())`.
- **DSINE manual download** link points at the Hugging Face checkpoint
  (`baegwangbin/DSINE`) the auto-downloader already uses, not Google Drive.
- Three inline `__import__()` calls replaced with normal imports.

## [3.5.3] - 2026-10-02

Maintenance release: the P0 correctness fixes from the 29 September 2026
audit (FIX-001 to FIX-018). Every fix has a regression test in
`tests/test_p0_*.py`; 51 of those tests fail on 3.5.2.

### Upgrade notes

- OpenColorIO 2.5 or newer is required (`opencolorio>=2.5.0`). The ACES 2.0
  Output Transform runs the Academy reference from OCIO's built-in
  `studio-config-v4.0.0_aces-v2.0_ocio-v2.5`.
- ACES 2.0 Tonescale: new nodes default to the ACES 2.0 reference tone
  scale (`grey_target` 0). Saved workflows keep their stored 0.10, which is
  now labelled a creative curve in `curve_info`; set it to 0 for the
  reference.
- EXR Multi-Part is strict by default: an incomplete file stops the node.
  Turn `strict` off to get the per-part fallback, listed in the new
  `manifest` output.
- CDL Import raises on a missing or unreadable file instead of returning an
  identity grade.

### Fixed

- **ACES 2.0** (FIX-001, 002, 003): the Tonescale node defaulted to grey at
  10% of peak (100 nits on a 1000-nit master); it now runs the ACES 2.0
  tone scale, matching OCIO to 1e-3 nits. The Output Transform runs the OCIO
  reference (`engine` Auto / OCIO reference / Radiance approximation; the
  approximation is labelled). "S-2126 Compliance" is now "ACES 2.0 Output
  Check", a per-frame comparison with the reference (node ID unchanged).
- **White Balance** (FIX-004, 005): accepts its `ocio_context` input; the
  Bradford adaptation runs in XYZ from Rec.709 RGB; 6500 K is D65 (daylight
  locus), so the default is neutral; alpha passes through.
- **ASC CDL** (FIX-006): one writer for CDL Export, the delivery sidecar and
  the AMF, producing standard `.cdl` / `.cc` / `.ccc` documents in
  `urn:ASC:CDL:v1.01`, read back by OpenColorIO in the tests. The Viewer
  grade maps to SOP correctly (power = 1/gamma, offset x gain, exposure in
  slope); the Viewer's CDL import is the inverse of its export.
- **Policy Guard and QC** (FIX-007): NaN/Inf frames, malformed or
  unloadable policies and invalid tensors fail instead of passing; strict
  QC (`fail_on_errors`) also stops on invalid input and analysis errors.
- **Alpha** (FIX-008): more than 20 colour, exposure and normalisation nodes leave
  alpha untouched; several of them used to raise on RGBA.
- **Batches** (FIX-009): HDR Shadow / Highlight Recovery, HDR 360 Generate
  and the legacy ACES 2.0 Output Transform process every frame.
- **Inputs** (FIX-010): Float32 Convert's normalise no longer divides the
  upstream tensor in place.
- **Upscale** (FIX-011, 012, 013): the 8x confidence map matches the image;
  Upscale Video's 8x mode no longer raises, its temporal windows blend the
  same source frame, and flow compensation (default on) no longer raises on
  multi-window clips; the Tiler and the pre-denoise no longer clip HDR.
- **Bit Depth Convert** (FIX-014): 16-bit Float with dithering stays float
  instead of becoming an 8-bit quantise.
- **EXR delivery** (FIX-015, 016): multi-part writes report what is on
  disk; EXR Multi-Part and Write EXR Passes return a `manifest`; Write lists
  exactly the files it produced and the backend that wrote each one.
- **DPX** (FIX-017): pass-through is tagged "User defined" instead of
  linear; linear DPX refuses to clip values above 1.0.
- **Viewer to delivery** (FIX-018): the export knows what the Viewer's
  pixels are. A display-encoded source is linearised before grading, as the
  Viewer does, so an sRGB IMAGE delivered as sRGB is no longer encoded
  twice and linear EXRs carry the source's colour space.

## [3.5.2] - 2026-09-28

3.5.1 did not reach the Comfy Registry: its tag pointed at a commit that
still carried version 3.5.0. 3.5.2 is the first Registry release with the
3.5.1 changes below, plus these.

### Added

- Qwen-Image Edit 2511: Loader preset with the official template files, and
  Sampler Pro defaults for it.
- Prompt reference images for Qwen-Image 2.1, Qwen-Image Edit (3 at most) and
  Flux.2 Dev / Klein editing, through the native encoders, with a `vae` input
  and a `latent` output sized on image_1.

### Fixed

- Qwen-Image latents are sampled in 5D as the native KSampler does, and a
  single-frame 5D latent is tiled again in tile_mode, takes a 4D
  noise_override, and decodes as independent images rather than a clip.
- Qwen-Image Edit reference images reach the encoder as RGB; an alpha channel
  broke Qwen2.5-VL's normalisation. The negative reuses the positive's
  reference latents instead of VAE-encoding every image again.
- Reference images on a plain Qwen-Image checkpoint log a warning. The Prompt's
  `vae` input follows `model_meta`, so saved workflows keep its slot.
- Sampler Pro names the Prompt's empty latent output instead of calling it an
  IMAGE, and warns on seed 0 with Qwen-Image 2.1 (default seed is now 1).
- Bypassed nodes are followed to the input ComfyUI actually forwards when the
  Prompt and Sampler read the Loader's model_meta.

## [3.5.1] - 2026-09-28

### Fixed

- Viewer shortcuts now require current hover, selection or fullscreen, including
  undo and transport controls. Leaving an unselected Viewer releases the keys.
- Viewer video playback keeps audio, and connected VIDEO inputs carry an audio
  preview synchronized with forward sequence playback. Reverse playback is silent.
- Workflow switches restore Viewer media references. Imported videos are stored
  in ComfyUI's input folder; executed frame previews still depend on temp files.
- Native video rendering follows decoded frames and avoids queued bitmap copies.
  The export menu now directs video/sequence exports to Write nodes.
- Nuke's terminal listener avoids GUI-only functions and runs node edits
  synchronously on its main thread. Signed EXR handoff verified in Nuke 17.1v2.
  The wheel now includes the standalone listener, with a CI inclusion check.
- Temporal windowing now rejects full-clip ControlNet outputs before invoking
  the model with mismatched frame ranges. Unwindowed ControlNet is unchanged.
- Resolve's Windows import worker selects its own Python installation before
  loading the scripting DLL, fixing the reproduced native crash. Live Studio
  acceptance imported a still and a 121-frame EXR sequence successfully.
- Temporal planning keeps full-sized final windows and the requested overlap.
  Complementary fades now handle three-window joins without changing total
  weight. Windowed-video visual acceptance remains open (see KNOWN_ISSUES).
- DCC Bridge briefly drains oversized requests after shutting down sending,
  avoiding Windows connection resets that could discard the error reply.
  Drain time is bounded at 0.25 seconds.

- Sampler Pro Auto/Custom preserve `flux_shift=1` (no extra shift). Model
  schedules already include their native shift; automatically adding the
  architecture default again distorted the schedule. Explicit extra shifts
  remain supported. The UI also stops auto-writing the native model shift;
  Wan presets now select 1. Existing saved explicit values are preserved.

- Denoise detail recovery adds back the high-frequency removed residual
  instead of blending the entire original image over the denoised result.
  Default 0 is unchanged; 1 now retains low-frequency denoising.
- Linear Matting uses trimap_dilation to define an unknown band, keeping known
  foreground/background interiors fixed while refining edges. Radius 0
  preserves the mask; incompatible mask batches produce a clear error.
- Cinema D60 uses a P3 matrix at ACES white instead of reusing the D65 matrix.
  The choice now changes the colour conversion as labelled.
- Guided denoising uses sigmaSpace for Gaussian-weighted local statistics
  instead of ignoring the setting. Image-edge windows are normalized, and
  negative/HDR values remain unclipped.
- Run Resolve's native scripting API in an isolated worker. A native DLL
  crash or stalled connection now reports an import failure instead of
  terminating or indefinitely blocking ComfyUI; exported media remains intact.
- Dynamic sampler guidance includes ramp-end boundaries, reaching the intended
  middle and late guidance/CFG targets instead of holding halfway values.
  Partial sampling ranges retain their requested limits.
- False Colour measures linear luminance using an explicit input-encoding
  setting (linear Rec.709, sRGB or Rec.709). Zebra stripes obey strength,
  RGBA inputs preserve alpha and strength 0 preserves all source pixels.
- Standard inpaint stitching uses feather_radius in the composite, matching
  its returned blend mask. Set the radius to 0 for the former hard-mask blend.
- Frame Stamp composites its text overlay onto float pixels without converting
  the plate to 8-bit. Source alpha and untouched HDR/negative pixels survive.
- T2V and I2V include every offered gamut, transfer function and peak-brightness
  setting in positive prompt conditioning, including P3-DCI and 100-nit SDR.
  Negative prompts remain unchanged. These controls do not master output pixels.
- Synthesis chroma preservation now controls neutral versus proportional RGB
  highlight brightening at equal luminance. Its default 0.8 now visibly affects
  coloured highlights; use 1.0 for the previous proportional lift.
- WebGL built-in views convert tagged ACES and wide-gamut linear sources to
  Rec.709 display primaries while preserving linear export values.
- Clip Detector uses the selected Any / All / Luma statistic for soft masks.
- Exposure Blend processes every frame, supports singleton brackets, uses
  original bracket reliability for Exposure Weighted (including the middle
  bracket), and handles all-black images without a reduction error.
- HDR Monitor honours gamma_correct_sdr for Exposure + Gamma.

- Prevent Floyd–Steinberg dithering from modifying its input image; preserve
  scan-line arithmetic across NumPy versions.
- Preserve video colour tags through FFmpeg filtering, write CDL sidecars as
  UTF-8, and make console diagnostics safe on Windows legacy encodings.
- Select the best feasible multipass lighting fit for singular decompositions.
- Include the Viewer’s bundled OpenColorIO runtime and licence notices in wheels.
- Repair test imports, log capture, installed-model isolation, Windows memory
  measurements and Chromium renderer settings. Release branches now run CI;
  full-dependency coverage and syntax checks gate the release.

### Features and changes

### Upgrade note

1. **The latent-space RUDRA decoders are gone.** `◎ Radiance HDR VAE Decode`
    no longer has `rudra_decoder`, `decoder_size` or `model_meta`; it decodes
    through the model's VAE in every mode, and the decode mode formerly named
    "Direct HDR / RUDRA" is now "Direct HDR" (the old value is migrated on
    load). `SDR → HDR Universal` loses its `vae`, `rudra_size` and
    `model_meta` inputs and its "Legacy RUDRA" backend; `SDR → HDR Recover`
    loses `vae`, `rudra_size` and `model_meta` and gains the pixel controls.
    `NDI Sender` loses `turbo_mode`, `latent_in`, `vae` and `model_meta`. A
    saved graph still loads (the frontend drops the missing widgets and the
    nodes accept the stale keyword arguments), but check widget values on those
    three nodes once, since ComfyUI stores them by position. The per-model
    `rudra_turbo_decoder_*` / `rudra_full_decoder_*` files in `models/radiance`
    are no longer read and can be deleted. `fast_vae.py`, `model/vae.py`, the
    latent training scripts and the `rudra` dataset tools moved to
    `_to_delete/legacy-latent-rudra-20260923/`.
2. **Learned SDR → HDR is one pixel model.** `SDR → HDR Universal` and
    `Recover` run RUDRA's pixel-space network (`sdr2hdr_shadow_v1.safetensors`,
    downloaded on first use) on any image or frame batch, with the temporal
    residual model preferred on ordered video when its checkpoint exists.

### Fixed

- **Send to Nuke, Send to DaVinci Resolve and the bridge, checked end to end (3.5.0).**
  - *Push to Nuke never worked out of the box.* The Nuke listener refuses
    unsigned commands, and the key came only from `RADIANCE_DCC_AUTH_TOKEN`.

### Added

- **Every node and every input is documented.** All 149 menu nodes have a
  description and all 1,259 inputs a tooltip.

### Changed

- **README is for users; the development record moved** to
  `docs/DEVELOPMENT.md`.

### Removed

- **Release clean-up: files nothing loaded, called or documented.**
  `core/param_memory.py` and other stale files were removed.

## [3.4.x unreleased work, folded into 3.5.0]

### Upgrade note

Four changes alter what an unchanged graph produces. Read these before updating
 a project in flight.
