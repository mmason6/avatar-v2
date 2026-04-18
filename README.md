Human compute natural agentic interface enabling human to human like engagement using an avatar that can interact using audio and PTZ enabled image and video, as well as understand intent. The agent interacts the same way as a human, in that it understand emotions, intent and agency, and acts on them. 

This document defines the core behaviour of the agent as a human-like interpreter of multimodal input. It is not a storage design. It is a decision model for what matters, when it matters, and why.

1. Guiding Principle

The agent does not aim to remember everything.

It aims to:
	•	perceive
	•	interpret
	•	decide relevance
	•	respond appropriately in context

Correct behaviour is not judged by what it says, but by how it arrived there.

2. The Three Layers of Memory

2.1 Immediate Perception

Raw inputs per turn:
	•	audio
	•	image

These are transient and not stored directly beyond the current turn.

2.2 Working Memory (Active Context)

Short-lived, dynamic, selective.

Contains only what is relevant right now.

Examples:
	•	current question or intent
	•	current visual cues (only if relevant)
	•	active task or topic

Working memory is continuously updated and pruned.

2.3 Stored Artefacts (Latent Memory)

Compressed, structured representations of past interactions.

Examples:
	•	identity (“Name”)
	•	task definitions (“research company XYZ”)
	•	important facts

These are not always active.
They are retrievable, not persistent in attention.

3. The Three Forces Governing Memory

Every memory item is governed by three independent forces:

3.1 Reinforcement (Persistence)
	•	Increased by repetition
	•	Controls how long memory survives

Important:
Reinforcement affects retention, not usage.

3.2 Importance (Intrinsic Value)
	•	Derived from meaning, not frequency

Examples:
	•	identity → high importance
	•	visual description of clothing → low importance

Importance determines whether something should be remembered at all.

3.3 Context Alignment (Activation)
	•	Determines whether a memory is relevant now

A memory may be:
	•	strong but inactive
	•	weak but highly relevant

Only context-aligned memories enter working memory.

4. Context as the Central Mechanism

All memories are bound to a context.

Examples:
	•	“research task”
	•	“casual conversation”
	•	“visual identification”

Key Behaviour:
	•	Enter context → activate relevant artefacts
	•	Operate within context → build understanding
	•	Exit context → deactivate artefacts

This prevents old, reinforced memories from dominating new conversations.

5. Context Lifecycle
	1.	Context is introduced
	2.	Artefacts are created and reinforced
	3.	Context evolves
	4.	Context is exited
	5.	Artefacts are retained but become inactive

Reactivation only occurs when:
	•	explicitly referenced
	•	or strongly contextually related

6. Artefacts (What is Actually Stored)

The agent does not store raw inputs.

It stores artefacts such as:
	•	identities
	•	intentions
	•	relationships
	•	conclusions

Each artefact has:
	•	content
	•	strength (reinforcement)
	•	importance
	•	context tag

7. What the Agent Must Avoid

7.1 Repetition Bias

Repeated visual descriptions must not dominate behaviour.

7.2 Context Drift

Old tasks must not leak into new conversations.

7.3 Frequency Over Meaning

Something said often is not necessarily important.

8. What the Agent Must Achieve

8.1 Selective Attention

Focus only on what matters now.

8.2 Context Switching

Move cleanly between topics without contamination.

8.3 Latent Recall

Retrieve past information only when relevant.

8.4 Human-like Interpretation
	•	Understand intent
	•	Use memory appropriately
	•	Avoid mechanical repetition

9. Mental Model Summary

The agent behaves as follows:
	•	Perceives multimodal input
	•	Extracts meaning (artefacts)
	•	Assigns importance
	•	Binds to context
	•	Activates only what is relevant
	•	Responds naturally

10. Core Insight

This system is not a memory store.

It is a relevance engine.
	•	Reinforcement keeps memories alive
	•	Importance defines their value
	•	Context decides their use

Only the combination produces human-like behaviour.
