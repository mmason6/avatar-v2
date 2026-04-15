Here is your updated markdown, clean and ready to copy.

# AI Avatar V2 Experimentation Plan

## GPU Selection (Simple and Consistent)
We use a simple approach to ensure the correct GPU is always used, regardless of CUDA device ordering. We do not assume that cuda:0 or cuda:1 maps to a specific GPU. Instead, we detect GPUs by name once and then use simple numeric references everywhere.

### Model Manager
The file models/model_manager.py contains the GPU mapping:

import torch
name0 = torch.cuda.get_device_name(0)
name1 = torch.cuda.get_device_name(1)
GPU_5070 = 0 if "5070" in name0 else 1
GPU_3090 = 0 if "3090" in name0 else 1

This guarantees that GPU_5070 always refers to the 5070 Ti and GPU_3090 always refers to the 3090, even if CUDA changes the order of devices.

### How to Use It
In any Python file:

from models.model_manager import GPU_5070, GPU_3090
import torch

Select the device:

device = torch.device(f"cuda:{GPU_5070}")

Move the model:

model = model.to(device)

Move the inputs:

inputs = {k: v.to(device) for k, v in inputs.items()}

### Standard Pattern
Every file follows the same pattern: import GPU_5070 or GPU_3090, create a torch device using that value, and move the model and data to that device.

### Summary
We map GPU names to indices once and then use those indices everywhere. This keeps the code simple, consistent, and reliable.

## 1. Purpose

This document defines the working plan for AI Avatar V2.

The objective is not to design a perfect system upfront, but to create a controlled experimentation framework that enables rapid iteration, structured testing, and clean fallback paths within known hardware constraints.

Version 2 shifts from a model-centric loop to a system-centric architecture, where perception, control, reasoning, and response are explicitly separated.

Strategy:

1. build a stable experimental foundation
2. keep the controller in charge
3. treat models as interchangeable components
4. enforce video-first perception
5. iterate quickly within hardware limits

## 2. Core Principle

The model is not the system.
The system controls the model.

## 3. Primary Goals

### Behavioural Goals

- Natural conversational engagement
- Continuous vision awareness
- Video as primary signal
- Audio as secondary signal
- Intentional responses

### Technical Goals

- Local execution
- Modular design
- Torch-based experimentation
- Model interchangeability

## 4. Interpreter Pane (Conduit Layer)

The system includes a visible interpreter pane on the right hand side of the interface.

This is a core architectural component, not a debugging feature.

Its purpose is to show a structured, human readable summary of what the agent believes is happening before and during action.

This is not private chain of thought. It is a controlled interpretation layer that enables verification of understanding prior to execution.

The interpreter pane acts as the conduit between human intent and machine execution.

It enables a passive feedback loop equivalent to human workflows where a person confirms understanding before acting.

The interpreter pane may include:

Current perception  
What the system currently sees and hears in plain language

Inferred user state  
A concise view of urgency, sentiment, patience, engagement, or behavioural cues

Task interpretation  
What the system believes the user is asking for

Planned action  
Whether the system will respond directly, inspect further, route to a tool, or pause

Tool payload preview  
A cleaned and structured version of what will be sent to a specialist model or tool

Confidence  
A simple confidence indicator for the interpretation

This layer exists to:

- increase trust
- enable validation before execution
- expose routing decisions
- allow debugging of perception versus reasoning errors
- create alignment between human intent and system action

Architecturally:

Avatar = human-facing interaction  
Interpreter Pane = conduit layer  
Tools / Models = execution layer

## 5. Hardware Boundary

- Threadripper 24-core
- 192GB RAM
- NVMe storage
- RTX 3090
- RTX 5070 Ti

Display is routed through the 3090 to preserve VRAM on the 5070 Ti.

## 6. Model Strategy

Primary: Qwen2.5 Omni 3B (local multimodal coordinator)
Fallback: Gemma 4 E4B (lightweight coordinator)

Specialist models run separately, primarily on the 3090.

The coordinator model is responsible for perception, interpretation, and routing, not deep domain computation.

## 7. Perception Philosophy

Vision first  
Audio second  

The system prioritises visual understanding as the primary signal, with audio providing context, intent, and behavioural cues.

## 8. Runtime Flow

Camera + Mic → Perception → Interpreter → Controller → Model → Tools (optional) → Output → Avatar

The interpreter sits between perception and action, ensuring alignment before execution.

## 9. Project Structure

ai_avatar_v2/
  app/
  models/
  perception/
  controller/
  interpreter/
  avatar/
  audio/
  static/
  scripts/
  config/

## 10. Experimental Phases

1. Core framework
2. Perception loop (video and audio input)
3. Model integration (multimodal understanding)
4. Interpreter layer (visible understanding)
5. Controller logic (routing and decisions)
6. Audio output (native and chunked)
7. Tool integration (3090 specialist models)
8. Stability and latency testing

## 11. Performance Constraints

- Downscale video before model ingestion
- Limit FPS for perception loop
- Use rolling buffers for frames
- Avoid batching unnecessary inputs into model
- Chunk long audio outputs to avoid VRAM spikes
- Offload completed audio tensors to CPU immediately

## 12. Execution Philosophy

The system is not designed for immediate response at all times.

It must support:

- immediate interaction when needed
- delayed execution when appropriate
- background task processing
- return and refinement loops

Human interaction becomes:

intent → validation → execution → review

System interaction becomes:

interpretation → action → return → refinement

## 13. Success Criteria

- Stable multimodal interaction
- Accurate interpretation before action
- Vision-led responses
- Transparent routing behaviour
- Controlled tool usage
- Hardware-safe execution

## 14. Next Steps

- Finalise project structure
- Build perception pipeline
- Integrate Qwen Omni 3B cleanly
- Implement interpreter pane output
- Connect controller routing
- Introduce chunked audio output
- Begin tool integration on 3090

## Final Statement

This system is not an assistant.

It is a conduit between human intent and machine execution.

It is designed to enable trust, visibility, and controlled delegation.

It extends human thinking by externalising recall, exposing interpretation, and enabling structured execution over time.