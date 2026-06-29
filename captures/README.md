# Captures

Binary dual-stream captures (see `src/capture.rs` for the record format):
per record `tag:u8 (1=mic,2=ref)  t_us:u64-LE  n:u16-LE  n×i16-LE`.

- `runaway-01.bin` — first session, mic→ASR was still ON, so the injected TTS
  phrases fed the agent and it replied → a runaway self-conversation. Contains
  the agent's spoken replies (reference) AND the mic echo of everything,
  including emergent/garbled echo text. The hard test case for the suppressor.

Future captures should run with `--asr-forward false` (gate mic→ASR off via the
HTTP control) so recording doesn't feed the LLM.
