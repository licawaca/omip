# Aria-AMT / Aria-Utils Attribution (Apache License 2.0)

`src/midi_ai/core/aria_amt/` adapts inference architecture, tokenizer vocabulary,
log-mel preprocessing, and MIDI dictionary helpers from:

- **EleutherAI/aria-amt** — Copyright 2024–2025 Louis Bradshaw / EleutherAI
  - Upstream repository: https://github.com/EleutherAI/aria-amt
  - License: Apache License, Version 2.0
- **EleutherAI/aria-utils** — Copyright 2024–2025 Louis Bradshaw / EleutherAI
  - Upstream repository: https://github.com/EleutherAI/aria-utils
  - License: Apache License, Version 2.0
- Portions of `AudioEncoder` / `TextDecoder` / sinusoidal embeddings originate
  from OpenAI Whisper (MIT License).

Licensed under the Apache License, Version 2.0 (the "License"); you may not use
these files except in compliance with the License. You may obtain a copy of the
License at http://www.apache.org/licenses/LICENSE-2.0.

Modifications for **omip**:
- Removed training/multiprocessing/ffmpeg `StreamReader` dependencies so
  inference runs cleanly in-process on Windows without FFmpeg.
- Removed hardcoded `.cuda()` assumptions to support both CUDA (BF16/FP32) and
  CPU (FP32) execution.
- Added progress callbacks, cancellation hooks, and empty-sequence safety.
