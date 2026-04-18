# PTZ Target Search and Framing

This feature adds active camera search for commands like:

- `look at the whiteboard`
- `find the keyboard`
- `look at me`

## Behavior

1. Parse command intent from ASR transcript.
2. A semantic intent router classifies turns into `camera_direct_move`, `camera_search_target`, or `conversation`, with confidence.
3. Direct motion commands are command-first and deterministic (no LLM generation for that turn):
   - look up/down/left/right, zoom in/out, stop, recenter-home.
4. Route precedence is:
   - `camera_direct` -> `camera_search` -> `conversation`
5. Confidence policy:
   - high confidence -> execute
   - medium confidence -> ask concise clarification
   - low confidence -> conversation fallback
6. No-speech transcripts never trigger camera movement commands.
7. If the target is not in the current shot, run active PTZ search.
8. Before any search (`look at me` or object search), normalize first: stop auto AI mode, run `recenter-home`, zoom out, then move to a known home pose.
9. `look at me` uses deterministic find-me waypoints:
   - yaw in 30-degree increments through forward first (`0, +30, -30, +60, -60, ...`)
   - pitch tiers in order (`0, -20, +40, -40`)
   - direction alternates on each tier
10. At each waypoint, run open-vocabulary visual detection (Gemma vision prompt).
11. If a plausible person appears, run a bounded local refinement probe nearby for early lock.
12. Rank plausible candidates and frame best match; duplicate detections of the same semantic target are collapsed before ambiguity checks.
13. Framing uses iterative center-lock (detect-adjust-detect) so the selected object/person is driven toward frame center rather than a single nudge.
14. If no target is found before timeout, return a friendly failure with retry suggestion.

For `look at me`:

- Prefer identity matches using `identity_memory.name`.
- If identity confidence is low but a likely person is visible, frame fallback candidate and ask for confirmation.
- Search remains bounded by timeout and movement safety limits.

## Safety and Control

Configured in `constants.py` (override via environment variables):

- `AVATAR_PTZ_SEARCH_ENABLED`
- `AVATAR_PTZ_SEARCH_MIN_CONFIDENCE`
- `AVATAR_PTZ_SEARCH_AMBIGUITY_MARGIN`
- `AVATAR_PTZ_SEARCH_MAX_DURATION_S`
- `AVATAR_PTZ_SEARCH_SWEEP_SIDE_STEPS`
- `AVATAR_PTZ_SEARCH_YAW_STRIDE_STEPS`
- `AVATAR_PTZ_SEARCH_TILT_LEVELS`
- `AVATAR_PTZ_SEARCH_TILT_STRIDE_STEPS`
- `AVATAR_PTZ_SEARCH_SWEEP_PATTERN` (`interleaved` or `row-major`)
- `AVATAR_PTZ_SEARCH_ENABLE_HOME_NORMALIZE`
- `AVATAR_PTZ_SEARCH_HOME_YAW_STEPS`
- `AVATAR_PTZ_SEARCH_HOME_TILT_STEPS`
- `AVATAR_PTZ_SEARCH_HOME_ZOOM_OUT_STEPS`
- `AVATAR_PTZ_SEARCH_USE_ABSOLUTE_RECENTER`
- `AVATAR_PTZ_SEARCH_YAW_STEP_DEG`
- `AVATAR_PTZ_SEARCH_MAX_ABS_YAW_DEG`
- `AVATAR_PTZ_SEARCH_PITCH_TIERS_DEG`
- `AVATAR_PTZ_SEARCH_ALTERNATE_SWEEP_DIRECTION`
- `AVATAR_PTZ_SEARCH_MAX_REPOSITION_STEPS`
- `AVATAR_PTZ_SEARCH_STEP_SETTLE_S`
- `AVATAR_PTZ_SEARCH_MIN_TARGET_AREA`
- `AVATAR_PTZ_SEARCH_MAX_TARGET_AREA`
- `AVATAR_PTZ_SEARCH_MAX_ZOOM_STEPS`
- `AVATAR_PTZ_SEARCH_PERSON_ID_CONFIDENCE`
- `AVATAR_PTZ_SEARCH_PERSON_FALLBACK_CONFIDENCE`
- `AVATAR_INTENT_USE_MODEL_ASSIST`
- `AVATAR_INTENT_HIGH_CONFIDENCE`
- `AVATAR_INTENT_MEDIUM_CONFIDENCE`
- `AVATAR_INTENT_ACTION_COOLDOWN_S`
- `AVATAR_INTENT_REPEAT_WINDOW_S`
- `AVATAR_INTENT_CONFIRM_TIMEOUT_S`

### Fast-search defaults

Current defaults are tuned for faster person acquisition:

- `AVATAR_PTZ_SEARCH_SWEEP_SIDE_STEPS=2`
- `AVATAR_PTZ_SEARCH_ENABLE_HOME_NORMALIZE=1`
- `AVATAR_PTZ_SEARCH_USE_ABSOLUTE_RECENTER=1`
- `AVATAR_PTZ_SEARCH_HOME_ZOOM_OUT_STEPS=1`
- `AVATAR_PTZ_SEARCH_YAW_STEP_DEG=30`
- `AVATAR_PTZ_SEARCH_MAX_ABS_YAW_DEG=180`
- `AVATAR_PTZ_SEARCH_PITCH_TIERS_DEG=0,20,-40,40`
- `AVATAR_PTZ_SEARCH_ALTERNATE_SWEEP_DIRECTION=1`
- `AVATAR_PTZ_SEARCH_MAX_DURATION_S=35`

This find-me policy checks forward early, alternates sweep direction per tier, and searches likely user heights first.

### Tuning examples

Fast:

```bash
export AVATAR_PTZ_SEARCH_ENABLE_HOME_NORMALIZE=1
export AVATAR_PTZ_SEARCH_USE_ABSOLUTE_RECENTER=1
export AVATAR_PTZ_SEARCH_HOME_YAW_STEPS=0
export AVATAR_PTZ_SEARCH_HOME_TILT_STEPS=0
export AVATAR_PTZ_SEARCH_HOME_ZOOM_OUT_STEPS=1
export AVATAR_PTZ_SEARCH_YAW_STEP_DEG=30
export AVATAR_PTZ_SEARCH_MAX_ABS_YAW_DEG=180
export AVATAR_PTZ_SEARCH_PITCH_TIERS_DEG=0,20,-40,40
export AVATAR_PTZ_SEARCH_ALTERNATE_SWEEP_DIRECTION=1
export AVATAR_PTZ_SEARCH_MAX_DURATION_S=35
```

Narrow office:

```bash
export AVATAR_PTZ_SEARCH_ENABLE_HOME_NORMALIZE=1
export AVATAR_PTZ_SEARCH_USE_ABSOLUTE_RECENTER=1
export AVATAR_PTZ_SEARCH_YAW_STEP_DEG=30
export AVATAR_PTZ_SEARCH_MAX_ABS_YAW_DEG=60
export AVATAR_PTZ_SEARCH_PITCH_TIERS_DEG=0,20,-20
export AVATAR_PTZ_SEARCH_ALTERNATE_SWEEP_DIRECTION=1
export AVATAR_PTZ_SEARCH_MAX_DURATION_S=20
```

## OBSBOT control token

The search engine invokes `recenter-home` before person sweeps when absolute recenter is enabled. Ensure your configured `AVATAR_OBSBOT_CONTROL_CLI` supports this token.

## Architecture

- Intent parsing:
  - `perception/target_search_intent.py`
- Search planning + PTZ motion + candidate ranking/framing:
  - `perception/target_search_engine.py`
- Multi-turn disambiguation and confirmation state:
  - `perception/target_search_service.py`
- Runtime integration:
  - `main.py` (before legacy single-shot OBSBOT intent mapping)
- Open-vocabulary candidate extraction:
  - `models/gemma_runner.py` (`run_open_vocab_target_detection`)

## Example multi-turn disambiguation

User: `look at the whiteboard`  
System: `I found multiple whiteboard targets: 1) left wall ... 2) back wall ... Which one should I focus on?`  
User: `the second one`  
System: frames the second candidate and confirms.
