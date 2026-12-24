# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""C2O drift guard (MTP:2 -> MTP-off bit-identity for greedy decode).

MTP:2 verifies K drafts + a bonus in ONE q=(K+1) target forward; MTP-off
runs q=1 forwards. The different GEMM batch shapes change bf16 reduction
order, so where the q=(K+1) top-2 logit gap is an exact (or bf16-level)
tie, the argmax can differ from the q=1 argmax -> token drift (measured
13/16 T-gate rows vs the MTP-off golden ref; calibration: 1.6-3.8% of
verification positions are exact ties, the [0.0005, 0.125) gap band is
empty).

The guard: after the normal rejection-sampling pass, find near-tie rows
(top-2 gap < eps, default 0.05) that affect the emitted output and
re-resolve them with a single-row (q=1) re-forward of the target model
- the exact MTP-off numerics - patching the emitted token where the q=1
argmax differs. At C1 (no co-batched requests) this makes the MTP:2
trajectory bit-identical to MTP-off (T-gate 16/16 vs the golden ref).
Cost: one topk + one any() per step (fast path) + one M=1 model forward
on ~5% of C1 steps. Prefill is untouched (no speculation).
HARD SCOPE: the guard only acts on single-request steps (num_reqs == 1)
and skips sentinel (warmup/profile) batches. At C>1 it is a no-op
(status quo; the multi-request recompute shape is unvalidated and full
MTP-off identity is unachievable there anyway — co-batch trajectory
dependence); C32 production runs guard-off with the frozen regime ref.

Env:
  C2O_DRIFT_GUARD=1        enable (default off)
  C2O_DRIFT_GUARD_EPS=0.05 near-tie threshold (logit units)
  C2O_DRIFT_GUARD_DEBUG=1  per-step decision logging to stderr
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import set_forward_context


class DriftGuard:
    def __init__(self, runner):
        self.runner = runner
        self.eps = float(os.environ.get("C2O_DRIFT_GUARD_EPS", "0.05"))
        self.debug = os.environ.get("C2O_DRIFT_GUARD_DEBUG") == "1"
        self._mamba_cache: list[tuple[int, torch.Tensor, int]] | None = None
        self._steps = 0
        self._recompute_steps = 0
        self._recomputes = 0

    def _log(self, msg: str) -> None:
        if self.debug:
            print(f"[drift-guard] {msg}", file=sys.stderr, flush=True)

    # ------------------------------------------------------------------
    # Mamba (GDN/PLE) state caches: [(group_id, state tensor, block size)]
    # ------------------------------------------------------------------
    def _mamba_groups(self):
        if self._mamba_cache is None:
            from vllm.v1.worker.mamba_utils import get_mamba_groups

            r = self.runner
            out = []
            ctx = r.vllm_config.compilation_config.static_forward_context
            spec_to_gids = get_mamba_groups(r.kv_cache_config)
            for spec, gids in spec_to_gids.items():
                for gid in gids:
                    group = r.kv_cache_config.kv_cache_groups[gid]
                    state = None
                    for name in group.layer_names:
                        layer = ctx.get(name)
                        if layer is not None and getattr(layer, "kv_cache", None):
                            state = layer.kv_cache[0]
                            break
                    if state is None:
                        raise RuntimeError(
                            f"drift-guard: no mamba state tensor for group {gid}"
                        )
                    out.append((gid, state, int(spec.block_size)))
            self._mamba_cache = out
            self._log(
                "mamba groups: %d (blocks=%s, state shape=%s)"
                % (
                    len(out),
                    [b for _, _, b in out][:3],
                    tuple(out[0][1].shape) if out else None,
                )
            )
        return self._mamba_cache

    # ------------------------------------------------------------------
    # Lightweight one-row-per-request InputBatch shim
    # ------------------------------------------------------------------
    def _make_shim(self, req_rows, input_batch, mini_ids, mini_pos, idx_map):
        dev = self.runner.device
        M = len(req_rows)

        class Shim:
            pass

        shim = Shim()
        shim.num_reqs = M
        shim.num_tokens = M
        shim.num_reqs_after_padding = M
        shim.num_tokens_after_padding = M
        shim.idx_mapping = idx_map
        shim.idx_mapping_np = idx_map.detach().cpu().numpy()
        shim.input_ids = mini_ids
        shim.positions = mini_pos
        qsl = torch.arange(M + 1, dtype=torch.int32, device=dev)
        shim.query_start_loc = qsl
        shim.query_start_loc_np = qsl.detach().cpu().numpy()
        seq = (mini_pos + 1).to(torch.int32)
        shim.seq_lens = seq
        shim.seq_lens_cpu_upper_bound = seq.detach().cpu().numpy()
        shim.max_query_len = 1
        shim.is_prefilling_np = np.zeros(M, dtype=bool)
        shim.prefill_runs_as_decode_np = None
        shim.num_scheduled_tokens = np.ones(M, dtype=np.int32)
        shim.num_draft_tokens_per_req = np.zeros(M, dtype=np.int32)
        shim.dcp_local_seq_lens = None
        shim.prompt_lens = np.zeros(M, dtype=np.int32)
        shim.cu_num_logits = qsl
        shim.cu_num_logits_np = qsl.detach().cpu().numpy()
        shim.expanded_idx_mapping = idx_map
        shim.expanded_local_pos = torch.arange(M, dtype=torch.int32, device=dev)
        shim.is_padding = torch.zeros(M, dtype=torch.bool, device=dev)
        shim.num_logits = M
        shim.num_computed_tokens_np = seq.detach().cpu().numpy()
        shim.req_ids = [input_batch.req_ids[rr[0]] for rr in req_rows]
        return shim

    # ------------------------------------------------------------------
    # The q=1 re-forward of a set of rows (one per request)
    # ------------------------------------------------------------------
    def _recompute_rows(
        self,
        req_rows: list[tuple[int, int, int]],  # (batch req idx, row idx, step-row offset)
        input_batch,
    ) -> dict[tuple[int, int], int]:
        r = self.runner
        dev = r.device
        M = len(req_rows)
        self._recomputes += len(req_rows)

        rows = torch.tensor([rr[1] for rr in req_rows], dtype=torch.int64, device=dev)
        idx_map = torch.tensor(
            [input_batch.idx_mapping_np[rr[0]] for rr in req_rows],
            dtype=torch.int64,
            device=dev,
        )
        mini_ids = input_batch.input_ids[rows]
        mini_pos = input_batch.positions[rows]

        # num_accepted shift: the recompute row at step-offset o must read
        # the state after o step-rows (committed boundary + o). The plain
        # decode classification (num_draft_tokens_per_req=0 in the shim)
        # keeps the spec-path offset machinery active.
        ms = r.model_state
        saved_na = ms.num_accepted_tokens_gpu[idx_map].clone()
        offsets = torch.tensor(
            [rr[2] for rr in req_rows], dtype=saved_na.dtype, device=dev
        )
        ms.num_accepted_tokens_gpu[idx_map] = saved_na + offsets

        shim = self._make_shim(req_rows, input_batch, mini_ids, mini_pos, idx_map)
        block_tables, slot_mappings = r.prepare_attn(shim)

        # Save the mamba state window blocks BEFORE the forward (the
        # recompute updates them in place; restoring keeps the q=K
        # forward's windows intact for the normal commit path).
        # State block for a row at position P = block containing context
        # end (P-1): (P - 1) // mamba_block_size.
        mambas = self._mamba_groups()
        mamba_saves: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        if mambas:
            pos_cpu = mini_pos.detach().cpu()
            ar = torch.arange(M, device=dev)
            for gid, state, mbs in mambas:
                mbt = block_tables[gid]  # [M, width]
                blk = (pos_cpu - 1) // mbs
                blk = torch.clamp(blk, 0, mbt.shape[1] - 1).to(dev)
                rows_bt = mbt[ar, blk].reshape(-1).to(torch.int64)
                mamba_saves.append(
                    (state, state.index_select(0, rows_bt).clone(), rows_bt)
                )

        attn_metadata = r.model_state.prepare_attn(
            shim,
            CUDAGraphMode.NONE,
            block_tables,
            slot_mappings,
            r.attn_groups,
            r.kv_cache_config,
        )
        model_inputs = {
            "input_ids": mini_ids,
            "positions": mini_pos,
            "inputs_embeds": None,
            "intermediate_tensors": None,
        }
        model_inputs.update(r.model_state.prepare_inputs(shim, r.req_states))

        with set_forward_context(
            attn_metadata,
            r.vllm_config,
            num_tokens=M,
            cudagraph_runtime_mode=CUDAGraphMode.NONE,
        ):
            hidden = r.model(**model_inputs)
            if isinstance(hidden, tuple):
                hidden = hidden[0]
            logits1 = r.model_state.compute_sample_logits(hidden)

        # Restore mamba state windows + num_accepted.
        for state, backup, rows_bt in mamba_saves:
            state.index_copy_(0, rows_bt, backup)
        ms.num_accepted_tokens_gpu[idx_map] = saved_na

        return {
            (rr[0], rr[1]): int(torch.argmax(lr).item())
            for (rr, lr) in zip(req_rows, logits1)
        }

    # ------------------------------------------------------------------
    # Entry point: called from model_runner.sample() on the spec branch.
    # ------------------------------------------------------------------
    def fix(self, sampler_output, logits: torch.Tensor, input_batch):
        r = self.runner
        K = r.num_speculative_steps
        self._steps += 1
        if K <= 0 or input_batch.num_draft_tokens == 0:
            return sampler_output
        # Scope gates (before the topk; zero cost when they fire).
        # (a) Warmup/profile batches use sentinel request ids
        # (_dummy_req_*, _warmup_*, _context_warmup_*); their scratch
        # state and unvalidated multi-request shapes must never hit the
        # re-forward.
        rids = getattr(input_batch, "req_ids", None)
        if rids is not None and rids and str(rids[0]).startswith(
            ("_dummy_req_", "_warmup_", "_context_warmup_")
        ):
            return sampler_output
        # (b) C1-only: the q=1 re-forward is validated for a single
        # request (the bit-identity-to-MTP-off property). Multi-request
        # steps keep the current behavior (no guard) — C32 production
        # runs guard-off with the frozen regime ref.
        if input_batch.num_reqs != 1:
            return sampler_output

        # Fast path: one topk + one any-sync (~20-50 us).
        top2 = torch.topk(logits, 2, dim=-1)
        gap = top2.values[:, 0] - top2.values[:, 1]
        if not bool((gap < self.eps).any()):
            return sampler_output

        # Rare path: pull details to host and walk the affected requests.
        # Wrapped: the guard degrades to status-quo output on any
        # internal error - it must never kill the engine.
        self._recompute_steps += 1
        try:
            return self._fix_rare(gap, top2, sampler_output, input_batch)
        except Exception as exc:  # noqa: BLE001 - log + degrade
            import traceback

            print(
                f"[drift-guard] step {self._steps}: RECOMPUTE FAILED "
                f"({exc!r}); returning unguarded output",
                file=sys.stderr, flush=True
            )
            traceback.print_exc(file=sys.stderr)
            return sampler_output

    def _fix_rare(self, gap, top2, sampler_output, input_batch):
        r = self.runner
        K = r.num_speculative_steps
        gap_cpu = gap.cpu()
        idx_cpu = top2.indices.cpu()
        ids_cpu = input_batch.input_ids[: input_batch.num_tokens].cpu()
        cu_np = input_batch.cu_num_logits_np
        num_reqs = input_batch.num_reqs
        temp = r.sampler.sampling_states.temperature.gpu
        sampled = sampler_output.sampled_token_ids
        num_sampled = sampler_output.num_sampled
        num_rejected = sampler_output.num_rejected

        patched = 0
        for rr in range(num_reqs):
            req_state = input_batch.idx_mapping_np[rr]
            if int(temp[req_state].item()) != 0:
                continue
            s = int(cu_np[rr])
            n_rows = int(cu_np[rr + 1]) - s
            if n_rows != K + 1:
                continue  # not a full decode spec step (e.g. prefill tail)
            for i in range(n_rows):
                row = s + i
                if float(gap_cpu[row]) >= self.eps:
                    if i < K:
                        am = int(idx_cpu[row, 0])
                        d = int(ids_cpu[row + 1])
                        if am != d:
                            break  # rejected (exact, non-tie): chain ends
                    continue
                # Near-tie at this row: re-resolve at q=1.
                t_star = self._recompute_rows([(rr, row, i)], input_batch)[(rr, row)]
                if i < K:
                    d = int(ids_cpu[row + 1])
                    if t_star == d:
                        self._log(
                            f"step {self._steps}: req {rr} row {i} tie "
                            f"(gap={float(gap_cpu[row]):.5f}) CONFIRMED draft {d}"
                        )
                        continue  # acceptance stands; keep walking
                    # Reject this draft; t_star becomes the bonus.
                    ns = num_sampled[rr]
                    old_bonus = int(sampled[rr, ns - 1].item())
                    sampled[rr, i] = t_star
                    num_sampled[rr] = i + 1
                    num_rejected[rr] = (K + 1) - (i + 1)
                    self._log(
                        f"step {self._steps}: req {rr} row {i} tie "
                        f"(gap={float(gap_cpu[row]):.5f}) REJECTED draft {d}, "
                        f"emit {t_star} (qK bonus was {old_bonus})"
                    )
                    patched += 1
                    break
                else:
                    ns = num_sampled[rr]
                    old_bonus = int(sampled[rr, ns - 1].item())
                    if t_star != old_bonus:
                        sampled[rr, ns - 1] = t_star
                        self._log(
                            f"step {self._steps}: req {rr} bonus tie "
                            f"(gap={float(gap_cpu[row]):.5f}) "
                            f"{old_bonus} -> {t_star}"
                        )
                        patched += 1
                    else:
                        self._log(
                            f"step {self._steps}: req {rr} bonus tie "
                            f"(gap={float(gap_cpu[row]):.5f}) bonus {old_bonus} holds"
                        )
                    break
        if patched:
            self._log(
                f"step {self._steps}: PATCHED {patched} | "
                f"totals: steps={self._steps} tie_steps={self._recompute_steps} "
                f"recomputes={self._recomputes}"
            )
        return sampler_output
