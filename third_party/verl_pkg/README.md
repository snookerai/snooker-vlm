# Vendored verl (0.8.0.dev, XPoints fork)

This is the exact `verl` source used by every SFT and RL run in the paper. All three archived run snapshots (CoT RL, motion/count RL, eight-slot CoT SFT) carry a byte-identical copy. The source is Apache-2.0; see `LICENSE` and `Notice.txt`.

It differs from a plain upstream checkout in ways that affect results:

- `verl/workers/engine/fsdp/transformer_impl.py` replaces `torch.nn.Conv3d` and the Qwen3.5/3.8 vision patch embedding with the unfold+linear implementation, before it builds the model. On torch 2.9.x it also applies the cuDNN Conv3d workaround. The originals imported this code from `xpoints.patch` / `point_cycle.patch`. **The only edit made here** points those three imports at `snooker_vlm.patch`, whose files are byte-identical copies.
- `verl/experimental/agent_loop/agent_loop.py` reads optional `XPOINTS_BANNED_WORDS` / `XPOINTS_LOGIT_BIAS` sampling controls. No paper run set them.

Install it editable and without dependencies; versions are pinned by `env/pro6000/requirements.lock.txt`:

```bash
pip install --no-deps -e third_party/verl_pkg
```
