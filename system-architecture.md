# AI Avatar V2 System Architecture

This document maps all Python source files in this repository, excluding virtualenv and third-party site-packages (`lib/`, `bin/`, `include/`, `share/`, `lib64/`).

## Scope and Inventory

- Total Python files documented: 23
- File set includes runtime code, utilities, scripts, placeholders, and test harnesses.

## Logical Subsystems

- **Runtime Orchestration**
  - `main.py`
  - `constants.py`
- **Perception (Audio/Video + Camera Intent)**
  - `perception/audio_capture.py`
  - `perception/camera_capture.py`
  - `perception/visual_state.py`
  - `perception/obsbot_intent.py`
  - `perception/obsbot_control.py`
- **Inference / Model Runners**
  - `models/model_manager.py`
  - `models/gemma_runner.py`
  - `models/qwen_runner.py`
- **Speech Output**
  - `tts/piper_tts.py`
  - `tts/playback.py`
- **Application State + Web UI**
  - `app/session_state.py`
  - `app/memory_engine.py`
  - `app/web_server.py`
  - `scripts/serve_static.py`
- **Interpreter Formatting**
  - `interpreter/formatter.py`
- **Tests / Prototypes**
  - `test.py`
  - `test_audio.py`
  - `test_image.py`
  - `test_live_audio.py`
- **Placeholders / Currently Unused**
  - `app/server.py`
  - `controller/controller.py`

## Python File Map (All Files)

| File | Purpose | Key Classes / Functions | Internal Imports | Likely Callers |
|---|---|---|---|---|
| `app/memory_engine.py` | Episodic memory data model and scoring/reinforcement manager. | Classes: `MemoryArtifact`, `MemoryManager` | `constants` | `app/session_state.py` |
| `app/server.py` | Empty placeholder module. | None | None | None currently |
| `app/session_state.py` | Shared mutable session state for runtime and web layer. | Class: `SessionState` | `app.memory_engine` | `main.py`, `app/web_server.py` |
| `app/web_server.py` | Embedded HTTP server for static UI, JSON state API, SSE events, and last TTS WAV serving. | `finalize_turn_for_ui`, `_json_state`, `make_handler`, `start_web_server_thread` | `app.session_state`, `constants`, `perception.camera_capture` | `main.py` |
| `constants.py` | Central config/constants for models, paths, timing, audio/video, memory, and prompts. | None (constants only) | None | `main.py`, `app/memory_engine.py`, `app/web_server.py`, `interpreter/formatter.py`, `models/gemma_runner.py`, `perception/audio_capture.py`, `perception/camera_capture.py`, `perception/obsbot_control.py`, `perception/obsbot_intent.py`, `perception/visual_state.py`, `tts/piper_tts.py` |
| `controller/controller.py` | Empty placeholder module. | None | None | None currently |
| `interpreter/formatter.py` | Splits model output into interpreter/response sections and TTS-safe chunks. | `split_interpreter_and_response`, `split_response_into_chunks` | `constants` | `main.py` |
| `main.py` | Main orchestration loop: capture, infer, parse, memory update, TTS, and UI updates. | `_audio_sink_local`, `_cooldown_after_browser_tts_if_needed`, `clean_for_speech`, `wav_amplitude_stats`, `log_memory_snapshot`, `print_vram`, `visual_state_changed`, `split_interpreter_visual_response`, `_signals_name_correction`, `_combined_text_signals_identity`, `_is_valid_person_name`, `_extract_stated_name`, `merge_identity_memory`, `update_session_context_from_turn` | `app.session_state`, `app.web_server`, `constants`, `interpreter.formatter`, `models.gemma_runner`, `models.model_manager`, `perception.audio_capture`, `perception.camera_capture`, `perception.obsbot_control`, `perception.obsbot_intent`, `perception.visual_state`, `tts.piper_tts` | Entry point (invoked directly) |
| `models/gemma_runner.py` | Gemma multimodal runner and prompt/result shaping (ASR + image/text joint calls). | `clean_for_speech`, `cleanup_cuda`, `format_identity_for_prompt`, `_is_valid_person_name`, `format_speaker_name_line`, `extract_text`, `_transcript_signals_reading_request`, `run_audio_transcription`, `run_audio_image_joint`, `run_image_with_transcript` | `constants`, `models.model_manager` | `main.py`, `perception/visual_state.py` |
| `models/model_manager.py` | GPU role selection and index constants (`GPU_5070`, `GPU_3090`). | None (module-level GPU selection) | None | `main.py`, `models/gemma_runner.py`, `models/qwen_runner.py`, `test.py`, `test_audio.py`, `test_image.py`, `test_live_audio.py` |
| `models/qwen_runner.py` | Alternate Qwen multimodal runner and helper speech chunking path. | `cleanup_cuda`, `run_audio_transcription`, `run_image_with_transcript`, `speak_text_chunk` | `models.model_manager` | No active in-repo importers (manual/experimental use) |
| `perception/audio_capture.py` | Microphone recording until silence and ALSA device resolution helpers. | `alsa_card_index_from_device`, `_alsa_plughw_for_same_usb_device_as_v4l`, `resolve_arecord_device`, `record_wav_until_silence` | `constants` | `main.py`, `tts/piper_tts.py` |
| `perception/camera_capture.py` | Camera loop, frame buffering, capture accessors, and preview retrieval. | `start_camera_loop`, `wait_for_first_frame`, `capture_frame`, `capture_frame_blocking`, `get_latest_preview_jpeg`, `get_recent_frames` | `constants` | `main.py`, `perception/visual_state.py`, `app/web_server.py` |
| `perception/obsbot_control.py` | Executes detected OBSBOT intents through external CLI adapter. | `intent_cli_token`, `run_obsbot_camera_intent`, `settle_after_intent` | `constants`, `perception.obsbot_intent` | `main.py` |
| `perception/obsbot_intent.py` | Maps ASR transcript text to camera intent enum actions. | Class: `ObsbotCameraIntent`; `detect_obsbot_intent` | `constants` | `main.py`, `perception/obsbot_control.py` |
| `perception/visual_state.py` | Background visual perception loop and state buffering/refresh logic. | `start_visual_perception` | `constants`, `models.gemma_runner`, `perception.camera_capture` | `main.py` |
| `scripts/serve_static.py` | Standalone static file server for the UI (without full runtime integration). | Class: `StaticHandler`; `main` | None | Invoked directly for static serving |
| `test.py` | Transformer/Qwen text-oriented smoke test script. | None (script body) | `models.model_manager` | Invoked directly |
| `test_audio.py` | Audio-in/out model smoke test script. | None (script body) | `models.model_manager` | Invoked directly |
| `test_image.py` | Image+prompt model smoke test script. | None (script body) | `models.model_manager` | Invoked directly |
| `test_live_audio.py` | Live mic capture + model + output audio test script. | None (script body) | `models.model_manager` | Invoked directly |
| `tts/piper_tts.py` | Piper TTS synthesis/playback pipeline with mic mute/unmute controls and WAV handling. | Class: `_CaptureMuteToken`; `_pulse_source_spec`, `_pactl_set_source_mute`, `_pactl_get_source_volume_text`, `_pactl_set_source_volume_percent`, `_first_percent_in_pactl_volume_dump`, `_alsa_mute_card`, `_amixer_set_control_mute_switch`, `_amixer_list_simple_control_names`, `_amixer_get_mono_percent`, `_amixer_set_percent`, `_control_name_sounds_like_capture`, `_apply_capture_mutes`, `_release_capture_mutes`, `_mute_effective`, `_write_wav_int16`, `speak_text` | `constants`, `perception.audio_capture` | `main.py` |
| `tts/playback.py` | Minimal WAV playback helper via `soundfile` and `sounddevice`. | `play_wav` | None | No active in-repo importers (utility module) |

## Dependency Graph (Internal Python Imports)

```mermaid
graph TD
  main["main.py"]
  constants["constants.py"]

  app_mem["app/memory_engine.py"]
  app_server["app/server.py (empty)"]
  app_state["app/session_state.py"]
  app_web["app/web_server.py"]

  ctrl["controller/controller.py (empty)"]
  fmt["interpreter/formatter.py"]

  gemma["models/gemma_runner.py"]
  manager["models/model_manager.py"]
  qwen["models/qwen_runner.py"]

  audio["perception/audio_capture.py"]
  camera["perception/camera_capture.py"]
  obsctrl["perception/obsbot_control.py"]
  obsintent["perception/obsbot_intent.py"]
  vis["perception/visual_state.py"]

  staticsrv["scripts/serve_static.py"]
  test0["test.py"]
  test1["test_audio.py"]
  test2["test_image.py"]
  test3["test_live_audio.py"]
  piper["tts/piper_tts.py"]
  playback["tts/playback.py"]

  main --> app_state
  main --> app_web
  main --> constants
  main --> fmt
  main --> gemma
  main --> manager
  main --> audio
  main --> camera
  main --> obsctrl
  main --> obsintent
  main --> vis
  main --> piper

  app_mem --> constants
  app_state --> app_mem
  app_web --> app_state
  app_web --> constants
  app_web --> camera

  fmt --> constants

  gemma --> constants
  gemma --> manager
  qwen --> manager

  audio --> constants
  camera --> constants
  obsctrl --> constants
  obsctrl --> obsintent
  obsintent --> constants
  vis --> constants
  vis --> gemma
  vis --> camera

  piper --> constants
  piper --> audio

  test0 --> manager
  test1 --> manager
  test2 --> manager
  test3 --> manager
```

## Runtime Sequence Diagram (Typical Interactive Turn)

```mermaid
sequenceDiagram
  autonumber
  participant User as User
  participant Main as main.py
  participant Cam as perception/camera_capture.py
  participant Vis as perception/visual_state.py
  participant Aud as perception/audio_capture.py
  participant Gem as models/gemma_runner.py
  participant Intent as perception/obsbot_intent.py
  participant Ctrl as perception/obsbot_control.py
  participant Fmt as interpreter/formatter.py
  participant State as app/session_state.py
  participant Mem as app/memory_engine.py
  participant Web as app/web_server.py
  participant TTS as tts/piper_tts.py

  Note over Main,Web: Startup phase
  Main->>Cam: start_camera_loop()
  Main->>Vis: start_visual_perception(state)
  Main->>Web: start_web_server_thread(state)

  loop Conversation turn
    User->>Main: Speak / prompt input
    Main->>Aud: record_wav_until_silence(...)
    Aud-->>Main: input WAV and capture info

    Main->>Gem: run_audio_transcription(wav)
    Gem-->>Main: transcript text

    Main->>Intent: detect_obsbot_intent(transcript)
    Intent-->>Main: ObsbotCameraIntent
    alt intent detected
      Main->>Ctrl: run_obsbot_camera_intent(intent)
      Ctrl-->>Main: intent execution status
      Main->>Ctrl: settle_after_intent(...)
    end

    Main->>Cam: capture_frame() / get_recent_frames()
    Cam-->>Main: current frame(s)

    Main->>Gem: run_audio_image_joint(transcript, frame/visual context)
    Gem-->>Main: model response text

    Main->>Fmt: split_interpreter_and_response(...)
    Fmt-->>Main: interpreter + response
    Main->>Fmt: split_response_into_chunks(...)
    Fmt-->>Main: TTS chunks

    Main->>State: update state fields
    State->>Mem: store/reinforce memory artifacts
    Mem-->>State: updated memory

    Main->>Web: finalize_turn_for_ui(state, ...)
    Web-->>Main: SSE/state refresh completed

    Main->>TTS: speak_text(response chunks)
    TTS->>Aud: resolve_arecord_device()/ALSA mapping
    TTS-->>Main: playback complete + WAV output path
  end
```

## How to Keep This Updated

- Re-run the Python inventory whenever files are added/removed: list all `*.py` excluding virtualenv/site-packages.
- Regenerate internal import edges from AST (`import` / `from ... import ...`) and update the dependency graph.
- For each new/changed file, update four fields: purpose, key classes/functions, internal imports, likely callers.
- Validate that placeholder/empty modules are still empty or document new behavior if they were implemented.
- Update the runtime sequence when the turn loop changes (capture flow, model calls, memory updates, TTS/web ordering).
