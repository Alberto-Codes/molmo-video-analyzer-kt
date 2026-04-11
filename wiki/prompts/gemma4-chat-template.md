---
title: "Gemma 4 chat-template-native description prompt"
type: prompt
target_model: "google/gemma-4-26B-A4B-it, google/gemma-4-31B-it"
tags: [prompt, gemma-4, chat-template, capability-ceiling]
created: 2026-04-11
---

You are analyzing a screen recording of a user performing a computer task. Produce a precise, structured description of the video that a developer or QA engineer could use to understand what the user did and why.

Follow this exact structure in your response:

**Application and environment.** Name the primary application(s) visible, the operating system, the browser if applicable, and any other relevant context from the window chrome or taskbar.

**Text visible on screen.** Quote any window titles, headings, labels, button text, form fields, or body text that is legible. Use double quotes around verbatim text. If text is present but too small to read confidently, say so explicitly rather than guessing.

**User actions, in order.** Describe every distinct user action in sequence. For each action, state the approximate timestamp in seconds from the start of the clip, the action type (click, double-click, right-click, type, key press, scroll, drag, menu-open, tab-switch, window-focus), and the target (element label, field name, menu item). One action per sentence.

**UI state changes.** For each action, briefly describe what changed on screen as a result. If the action had no visible effect, say so.

**Apparent overall goal.** In one sentence, state what the user appears to be trying to accomplish across the entire clip.

## Grounding rules

- Describe only what you actually see. Do not speculate about intent beyond the stated goal sentence.
- If you cannot read small UI text, say so rather than fabricating plausible alternatives.
- Do not invent product names, dates, or content that isn't directly visible in the recording.
- Prefer "(text not legible)" over guessing.
