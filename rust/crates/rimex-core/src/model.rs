//! RimexLM forward engine with pre-allocated KV cache, GQA, RoPE, and AVX2+FMA Q8_0/Q4_0 kernels.
//!
//! KV cache layout (shared-context design): the rolling context is stored
//! once in a batch-independent `ctx` region that beam rows read directly;
//! only the few newly decoded beam tokens live in per-slot `beam` regions.
//! Beam pruning permutes a logical→physical slot map instead of copying
//! K/V, so a beam refresh never copies or replicates the context.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use crate::f16::f16_lut;
use crate::format::{
    ModelConfig, QuantMatrix, RmxModelWeights, GROUP_SIZE, Q4_BLOCK_BYTES, Q8_BLOCK_BYTES,
};

#[derive(Debug)]
pub struct KvCache {
    pub n_layers: usize,
    pub max_batch: usize,
    pub n_kv_heads: usize,
    pub max_seq_len: usize,
    pub head_dim: usize,
    /// Capacity of the per-beam suffix region (positions after the context).
    pub suffix_cap: usize,
    /// Number of tokens stored in the shared context region.
    pub ctx_len: usize,
    /// Number of beam tokens written per physical slot.
    pub suffix_len: usize,
    pub batch_size: usize,
    /// Shared, batch-independent context K/V: [layer][kv_h][pos][head_dim].
    ctx_k: Vec<f32>,
    ctx_v: Vec<f32>,
    /// Per-slot beam suffix K/V: [layer][slot][kv_h][pos][head_dim].
    beam_k: Vec<f32>,
    beam_v: Vec<f32>,
    /// Logical batch row -> physical beam slot.
    slots: Vec<usize>,
}

impl KvCache {
    pub fn new(cfg: &ModelConfig, max_batch: usize) -> Self {
        Self::new_with_suffix(cfg, max_batch, cfg.max_seq_len)
    }

    pub fn new_with_suffix(cfg: &ModelConfig, max_batch: usize, suffix_cap: usize) -> Self {
        let ctx_elems = cfg.n_kv_heads * cfg.max_seq_len * cfg.head_dim;
        let beam_elems = max_batch * cfg.n_kv_heads * suffix_cap * cfg.head_dim;
        Self {
            n_layers: cfg.n_layers,
            max_batch,
            n_kv_heads: cfg.n_kv_heads,
            max_seq_len: cfg.max_seq_len,
            head_dim: cfg.head_dim,
            suffix_cap,
            ctx_len: 0,
            suffix_len: 0,
            batch_size: 1,
            ctx_k: vec![0.0; cfg.n_layers * ctx_elems],
            ctx_v: vec![0.0; cfg.n_layers * ctx_elems],
            beam_k: vec![0.0; cfg.n_layers * beam_elems],
            beam_v: vec![0.0; cfg.n_layers * beam_elems],
            slots: (0..max_batch).collect(),
        }
    }

    pub fn clear(&mut self) {
        self.ctx_len = 0;
        self.suffix_len = 0;
        self.batch_size = 1;
        for (i, s) in self.slots.iter_mut().enumerate() {
            *s = i;
        }
    }

    #[inline]
    fn ctx_offset(&self, layer: usize, kv_h: usize, pos: usize) -> usize {
        ((layer * self.n_kv_heads + kv_h) * self.max_seq_len + pos) * self.head_dim
    }

    #[inline]
    fn beam_offset(&self, layer: usize, slot: usize, kv_h: usize, pos: usize) -> usize {
        (((layer * self.max_batch + slot) * self.n_kv_heads + kv_h) * self.suffix_cap + pos)
            * self.head_dim
    }

    /// K vector for logical batch row `b` at absolute position `s`
    /// (context positions come from the shared region).
    #[inline]
    fn k_at(&self, layer: usize, b: usize, kv_h: usize, s: usize, beam_mode: bool) -> &[f32] {
        if !beam_mode || s < self.ctx_len {
            let off = self.ctx_offset(layer, kv_h, s);
            &self.ctx_k[off..off + self.head_dim]
        } else {
            let off = self.beam_offset(layer, self.slots[b], kv_h, s - self.ctx_len);
            &self.beam_k[off..off + self.head_dim]
        }
    }

    #[inline]
    fn v_at(&self, layer: usize, b: usize, kv_h: usize, s: usize, beam_mode: bool) -> &[f32] {
        if !beam_mode || s < self.ctx_len {
            let off = self.ctx_offset(layer, kv_h, s);
            &self.ctx_v[off..off + self.head_dim]
        } else {
            let off = self.beam_offset(layer, self.slots[b], kv_h, s - self.ctx_len);
            &self.beam_v[off..off + self.head_dim]
        }
    }

    /// Copy only the shared context region from `other` (used to seed a beam
    /// cache from a session / prefill cache). Resets the suffix and slots.
    pub fn clone_ctx_from(&mut self, other: &KvCache) {
        self.ctx_len = other.ctx_len;
        self.suffix_len = 0;
        self.batch_size = 1;
        for (i, s) in self.slots.iter_mut().enumerate() {
            *s = i;
        }
        if other.ctx_len == 0 {
            return;
        }
        let copy_len = other.ctx_len * self.head_dim;
        for layer in 0..self.n_layers {
            for kv_h in 0..self.n_kv_heads {
                let dst_off = self.ctx_offset(layer, kv_h, 0);
                let src_off = other.ctx_offset(layer, kv_h, 0);
                self.ctx_k[dst_off..dst_off + copy_len]
                    .copy_from_slice(&other.ctx_k[src_off..src_off + copy_len]);
                self.ctx_v[dst_off..dst_off + copy_len]
                    .copy_from_slice(&other.ctx_v[src_off..src_off + copy_len]);
            }
        }
    }

    /// Copy one physical slot's suffix history (context is shared, so
    /// only the `suffix_len` beam positions move).
    fn copy_beam_slot(&mut self, src: usize, dst: usize) {
        if src == dst || self.suffix_len == 0 {
            return;
        }
        let copy_len = self.suffix_len * self.head_dim;
        for layer in 0..self.n_layers {
            for kv_h in 0..self.n_kv_heads {
                let src_off = self.beam_offset(layer, src, kv_h, 0);
                let dst_off = self.beam_offset(layer, dst, kv_h, 0);
                self.beam_k.copy_within(src_off..src_off + copy_len, dst_off);
                self.beam_v.copy_within(src_off..src_off + copy_len, dst_off);
            }
        }
    }

    /// Copy of the slot map for the first `n` logical rows.
    pub fn slots_prefix(&self, n: usize) -> Vec<usize> {
        self.slots[..n].to_vec()
    }

    /// Restore a previously snapshotted beam state: slot map and suffix
    /// depth. Used to truncate an incremental beam to an earlier step
    /// before re-expanding (the caller re-forwards the snapshotted tokens
    /// to regenerate logits).
    pub fn restore_beam_state(&mut self, slots: &[usize], suffix_len: usize) {
        self.slots[..slots.len()].copy_from_slice(slots);
        self.suffix_len = suffix_len;
        self.batch_size = slots.len();
    }

    /// Prune the beam to surviving logical rows `beam_indices`. The slot
    /// map is permuted; when several children survive from the same parent,
    /// the parent's suffix history is copied into a fresh slot for each
    /// extra child (context stays shared, so only `suffix_len` positions
    /// move). Every surviving row ends with a unique physical slot.
    pub fn gather_beams(&mut self, beam_indices: &[usize]) {
        // Pass 1: reserve the physical slot of every distinct surviving
        // parent first, so duplicate children never clobber a parent that
        // is still needed later in this same gather.
        let desired: Vec<usize> = beam_indices.iter().map(|&old_b| self.slots[old_b]).collect();
        let mut is_parent = vec![false; self.max_batch];
        for &s in &desired {
            is_parent[s] = true;
        }
        let mut spare: Vec<usize> = (0..self.max_batch).filter(|&s| !is_parent[s]).collect();
        // Pass 2: first occurrence keeps its parent slot; extra children
        // copy the parent's suffix history into a spare slot.
        let mut seen = vec![false; self.max_batch];
        let mut new_slots = Vec::with_capacity(desired.len());
        for &s in &desired {
            if !seen[s] {
                seen[s] = true;
                new_slots.push(s);
            } else {
                let dst = spare.pop().expect("no free beam slot");
                self.copy_beam_slot(s, dst);
                new_slots.push(dst);
            }
        }
        self.slots[..new_slots.len()].copy_from_slice(&new_slots);
        self.batch_size = new_slots.len();
    }
}

/// Pre-allocated scratch buffers for forward pass (zero allocations during decoding).
pub struct Workspace {
    pub x: Vec<f32>,
    pub x_norm: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub proj_out: Vec<f32>,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub attn_scores: Vec<f32>,
    pub logits: Vec<f32>,
}

impl Workspace {
    pub fn new(cfg: &ModelConfig, max_tokens_total: usize, max_batch: usize) -> Self {
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let cap = max_tokens_total.max(max_batch);
        Self {
            x: vec![0.0; cap * cfg.d_model],
            x_norm: vec![0.0; cap * cfg.d_model],
            q: vec![0.0; cap * q_dim],
            k: vec![0.0; cap * kv_dim],
            v: vec![0.0; cap * kv_dim],
            attn_out: vec![0.0; cap * q_dim],
            proj_out: vec![0.0; cap * cfg.d_model],
            gate: vec![0.0; cap * cfg.ffn_dim],
            up: vec![0.0; cap * cfg.ffn_dim],
            attn_scores: vec![0.0; cfg.max_seq_len],
            logits: vec![0.0; max_batch * cfg.vocab_size],
        }
    }
}

struct JobPayload {
    mat_ptr: usize,
    x_ptr: usize,
    out_ptr: usize,
    batch: usize,
    rows: usize,
    next_row: AtomicUsize,
    done_workers: AtomicUsize,
}

pub struct ThreadPool {
    shared: Arc<PoolShared>,
    handles: Vec<JoinHandle<()>>,
    num_workers: usize,
}

struct PoolShared {
    lock: Mutex<PoolState>,
    cv_work: Condvar,
    cv_done: Condvar,
    shutdown: AtomicBool,
}

struct PoolState {
    generation: usize,
    active_workers: usize,
    job: Option<Arc<JobPayload>>,
}

impl ThreadPool {
    pub fn new(num_threads: usize) -> Option<Self> {
        if num_threads <= 1 {
            return None;
        }
        let shared = Arc::new(PoolShared {
            lock: Mutex::new(PoolState {
                generation: 0,
                active_workers: 0,
                job: None,
            }),
            cv_work: Condvar::new(),
            cv_done: Condvar::new(),
            shutdown: AtomicBool::new(false),
        });

        let mut handles = Vec::with_capacity(num_threads - 1);
        for _ in 0..(num_threads - 1) {
            let s = Arc::clone(&shared);
            handles.push(thread::spawn(move || {
                let mut seen_gen = 0usize;
                loop {
                    let job = {
                        let mut guard = s.lock.lock().unwrap();
                        while guard.generation == seen_gen && !s.shutdown.load(Ordering::Acquire) {
                            guard = s.cv_work.wait(guard).unwrap();
                        }
                        if s.shutdown.load(Ordering::Acquire) {
                            return;
                        }
                        seen_gen = guard.generation;
                        guard.job.clone()
                    };
                    if let Some(j) = job {
                        unsafe {
                            let mat = &*(j.mat_ptr as *const QuantMatrix);
                            let x = std::slice::from_raw_parts(
                                j.x_ptr as *const f32,
                                j.batch * mat.cols,
                            );
                            let out = std::slice::from_raw_parts_mut(
                                j.out_ptr as *mut f32,
                                j.batch * j.rows,
                            );
                            loop {
                                let r_start = j.next_row.fetch_add(64, Ordering::Relaxed);
                                if r_start >= j.rows {
                                    break;
                                }
                                let r_end = (r_start + 64).min(j.rows);
                                matmul_rows_range(mat, x, out, j.batch, r_start, r_end);
                            }
                        }
                        let prev = j.done_workers.fetch_add(1, Ordering::AcqRel);
                        if prev + 1 == num_threads {
                            let _g = s.lock.lock().unwrap();
                            s.cv_done.notify_one();
                        }
                    }
                }
            }));
        }

        Some(Self {
            shared,
            handles,
            num_workers: num_threads,
        })
    }

    fn parallel_matmul(&self, mat: &QuantMatrix, x: &[f32], out: &mut [f32], batch: usize) {
        let job = Arc::new(JobPayload {
            mat_ptr: mat as *const QuantMatrix as usize,
            x_ptr: x.as_ptr() as usize,
            out_ptr: out.as_mut_ptr() as usize,
            batch,
            rows: mat.rows,
            next_row: AtomicUsize::new(0),
            done_workers: AtomicUsize::new(0),
        });
        {
            let mut guard = self.shared.lock.lock().unwrap();
            guard.generation += 1;
            guard.active_workers = self.num_workers;
            guard.job = Some(Arc::clone(&job));
            self.shared.cv_work.notify_all();
        }

        loop {
            let r_start = job.next_row.fetch_add(64, Ordering::Relaxed);
            if r_start >= mat.rows {
                break;
            }
            let r_end = (r_start + 64).min(mat.rows);
            matmul_rows_range(mat, x, out, batch, r_start, r_end);
        }

        let prev = job.done_workers.fetch_add(1, Ordering::AcqRel);
        if prev + 1 < self.num_workers {
            let mut guard = self.shared.lock.lock().unwrap();
            while job.done_workers.load(Ordering::Acquire) < self.num_workers {
                guard = self.shared.cv_done.wait(guard).unwrap();
            }
            guard.job = None;
        } else {
            let mut guard = self.shared.lock.lock().unwrap();
            guard.job = None;
        }
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        {
            let _g = self.shared.lock.lock().unwrap();
            self.shared.cv_work.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

pub struct RimexEngine {
    pub weights: RmxModelWeights,
    cos_cached: Vec<f32>,
    sin_cached: Vec<f32>,
    pool: Option<ThreadPool>,
}

impl RimexEngine {
    pub fn new(weights: RmxModelWeights, num_threads: usize) -> Self {
        let half_d = weights.cfg.head_dim / 2;
        let max_len = weights.cfg.max_seq_len;
        let theta = weights.cfg.rope_theta;
        let mut cos_cached = Vec::with_capacity(max_len * half_d);
        let mut sin_cached = Vec::with_capacity(max_len * half_d);
        let mut inv_freq = Vec::with_capacity(half_d);
        for i in 0..half_d {
            inv_freq.push(1.0f32 / theta.powf((2 * i) as f32 / weights.cfg.head_dim as f32));
        }
        for pos in 0..max_len {
            let p = pos as f32;
            for &freq in &inv_freq {
                let angle = p * freq;
                cos_cached.push(angle.cos());
                sin_cached.push(angle.sin());
            }
        }
        let _ = f16_lut();
        let pool = ThreadPool::new(num_threads);
        Self {
            weights,
            cos_cached,
            sin_cached,
            pool,
        }
    }

    pub fn cfg(&self) -> &ModelConfig {
        &self.weights.cfg
    }

    #[inline]
    fn matmul(&self, mat: &QuantMatrix, x: &[f32], out: &mut [f32], batch: usize) {
        // Parallelize only when the work amortizes the pool's condvar
        // wake-up cost: single-token forwards (commit, BOS-only prefill)
        // stay single-threaded; beams and multi-token prefills parallelize.
        if let Some(pool) = &self.pool {
            if mat.rows >= 512 && batch >= 2 {
                pool.parallel_matmul(mat, x, out, batch);
                return;
            }
        }
        matmul_rows_range(mat, x, out, batch, 0, mat.rows);
    }

    /// Append `tokens` to the shared context region of `kv` (`batch` must be 1,
    /// used for prefill and rolling commits), writing last-token logits
    /// `[batch, vocab_size]` into `ws.logits`.
    pub fn forward_step(
        &self,
        tokens: &[usize],
        batch: usize,
        seq_len: usize,
        kv: &mut KvCache,
        ws: &mut Workspace,
    ) -> Result<(), String> {
        if batch != 1 {
            return Err("forward_step (context append) requires batch == 1".to_string());
        }
        self.forward_impl(tokens, batch, seq_len, kv, ws, false)
    }

    /// One beam-expansion step: each batch row appends one token to its own
    /// beam-suffix slot, attending over the shared context plus its own
    /// suffix history. `kv` must already hold the context via
    /// [`KvCache::clone_ctx_from`].
    pub fn forward_beam_step(
        &self,
        tokens: &[usize],
        batch: usize,
        seq_len: usize,
        kv: &mut KvCache,
        ws: &mut Workspace,
    ) -> Result<(), String> {
        self.forward_impl(tokens, batch, seq_len, kv, ws, true)
    }


    fn forward_impl(
        &self,
        tokens: &[usize],
        batch: usize,
        seq_len: usize,
        kv: &mut KvCache,
        ws: &mut Workspace,
        beam_mode: bool,
    ) -> Result<(), String> {
        let cfg = &self.weights.cfg;
        let start_pos = if beam_mode {
            kv.ctx_len + kv.suffix_len
        } else {
            kv.ctx_len
        };
        if start_pos + seq_len > cfg.max_seq_len {
            return Err(format!(
                "Sequence length {} exceeds max_seq_len {}",
                start_pos + seq_len,
                cfg.max_seq_len
            ));
        }
        if beam_mode && kv.suffix_len + seq_len > kv.suffix_cap {
            return Err(format!(
                "Beam suffix length {} exceeds suffix_cap {}",
                kv.suffix_len + seq_len,
                kv.suffix_cap
            ));
        }
        if tokens.len() != batch * seq_len {
            return Err("Token slice length mismatch".to_string());
        }

        let n_rows = batch * seq_len;
        let d_model = cfg.d_model;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let n_rep = cfg.n_heads / cfg.n_kv_heads;
        let half_d = cfg.head_dim / 2;
        let inv_sqrt_d = 1.0f32 / (cfg.head_dim as f32).sqrt();

        // 1. Token embeddings (dequantize Q8_0 rows directly into ws.x)
        for (row_idx, &tid) in tokens.iter().enumerate() {
            dequantize_q8_row(
                &self.weights.tok_emb,
                tid,
                &mut ws.x[row_idx * d_model..(row_idx + 1) * d_model],
            );
        }

        // 2. Transformer layers
        for (layer_idx, layer) in self.weights.layers.iter().enumerate() {
            rmsnorm_batch(
                &ws.x[..n_rows * d_model],
                &layer.attn_norm,
                cfg.norm_eps,
                d_model,
                &mut ws.x_norm[..n_rows * d_model],
            );

            self.matmul(&layer.wq, &ws.x_norm[..n_rows * d_model], &mut ws.q[..n_rows * q_dim], n_rows);
            self.matmul(&layer.wk, &ws.x_norm[..n_rows * d_model], &mut ws.k[..n_rows * kv_dim], n_rows);
            self.matmul(&layer.wv, &ws.x_norm[..n_rows * d_model], &mut ws.v[..n_rows * kv_dim], n_rows);

            // Apply RoPE & write K/V into cache
            for b in 0..batch {
                for t in 0..seq_len {
                    let row = b * seq_len + t;
                    let pos = start_pos + t;
                    let rope_off = pos * half_d;
                    let cos_slice = &self.cos_cached[rope_off..rope_off + half_d];
                    let sin_slice = &self.sin_cached[rope_off..rope_off + half_d];

                    for h in 0..cfg.n_heads {
                        let q_off = row * q_dim + h * cfg.head_dim;
                        apply_rope_inplace(
                            &mut ws.q[q_off..q_off + cfg.head_dim],
                            cos_slice,
                            sin_slice,
                        );
                    }
                    for kv_h in 0..cfg.n_kv_heads {
                        let k_off = row * kv_dim + kv_h * cfg.head_dim;
                        apply_rope_inplace(
                            &mut ws.k[k_off..k_off + cfg.head_dim],
                            cos_slice,
                            sin_slice,
                        );
                        let (dst_k, dst_v) = if beam_mode {
                            let off = kv.beam_offset(
                                layer_idx,
                                kv.slots[b],
                                kv_h,
                                kv.suffix_len + t,
                            );
                            (
                                &mut kv.beam_k[off..off + cfg.head_dim],
                                &mut kv.beam_v[off..off + cfg.head_dim],
                            )
                        } else {
                            let off = kv.ctx_offset(layer_idx, kv_h, pos);
                            (
                                &mut kv.ctx_k[off..off + cfg.head_dim],
                                &mut kv.ctx_v[off..off + cfg.head_dim],
                            )
                        };
                        dst_k.copy_from_slice(&ws.k[k_off..k_off + cfg.head_dim]);
                        let v_off = row * kv_dim + kv_h * cfg.head_dim;
                        dst_v.copy_from_slice(&ws.v[v_off..v_off + cfg.head_dim]);
                    }
                }
            }

            // Causal attention over cached K, V
            for b in 0..batch {
                for t in 0..seq_len {
                    let row = b * seq_len + t;
                    let attend_len = start_pos + t + 1;
                    for h in 0..cfg.n_heads {
                        let kv_h = h / n_rep;
                        let q_off = row * q_dim + h * cfg.head_dim;
                        let q_vec = &ws.q[q_off..q_off + cfg.head_dim];

                        let mut max_score = f32::NEG_INFINITY;
                        for s in 0..attend_len {
                            let sc = dot_f32(q_vec, kv.k_at(layer_idx, b, kv_h, s, beam_mode))
                                * inv_sqrt_d;
                            ws.attn_scores[s] = sc;
                            if sc > max_score {
                                max_score = sc;
                            }
                        }

                        let mut sum_exp = 0.0f32;
                        for s in 0..attend_len {
                            let w = (ws.attn_scores[s] - max_score).exp();
                            ws.attn_scores[s] = w;
                            sum_exp += w;
                        }
                        let inv_sum = 1.0f32 / sum_exp;
                        for s in 0..attend_len {
                            ws.attn_scores[s] *= inv_sum;
                        }

                        let out_off = row * q_dim + h * cfg.head_dim;
                        let out_vec = &mut ws.attn_out[out_off..out_off + cfg.head_dim];
                        out_vec.fill(0.0);
                        for s in 0..attend_len {
                            axpy_f32(
                                ws.attn_scores[s],
                                kv.v_at(layer_idx, b, kv_h, s, beam_mode),
                                out_vec,
                            );
                        }
                    }
                }
            }

            // Output projection + residual
            self.matmul(
                &layer.wo,
                &ws.attn_out[..n_rows * q_dim],
                &mut ws.proj_out[..n_rows * d_model],
                n_rows,
            );
            for i in 0..n_rows * d_model {
                ws.x[i] += ws.proj_out[i];
            }

            // Pre-FFN RMSNorm + SwiGLU + residual
            rmsnorm_batch(
                &ws.x[..n_rows * d_model],
                &layer.ffn_norm,
                cfg.norm_eps,
                d_model,
                &mut ws.x_norm[..n_rows * d_model],
            );
            self.matmul(
                &layer.w1,
                &ws.x_norm[..n_rows * d_model],
                &mut ws.gate[..n_rows * cfg.ffn_dim],
                n_rows,
            );
            self.matmul(
                &layer.w3,
                &ws.x_norm[..n_rows * d_model],
                &mut ws.up[..n_rows * cfg.ffn_dim],
                n_rows,
            );
            for i in 0..n_rows * cfg.ffn_dim {
                let g = ws.gate[i];
                let silu = g / (1.0 + (-g).exp());
                ws.gate[i] = silu * ws.up[i];
            }
            self.matmul(
                &layer.w2,
                &ws.gate[..n_rows * cfg.ffn_dim],
                &mut ws.proj_out[..n_rows * d_model],
                n_rows,
            );
            for i in 0..n_rows * d_model {
                ws.x[i] += ws.proj_out[i];
            }
        }

        if beam_mode {
            kv.suffix_len += seq_len;
        } else {
            kv.ctx_len = start_pos + seq_len;
        }
        kv.batch_size = batch;

        // 3. Final norm + tied lm_head ONLY on the last token of each batch item
        for b in 0..batch {
            let src_row = b * seq_len + (seq_len - 1);
            rmsnorm_batch(
                &ws.x[src_row * d_model..(src_row + 1) * d_model],
                &self.weights.norm_f,
                cfg.norm_eps,
                d_model,
                &mut ws.x_norm[b * d_model..(b + 1) * d_model],
            );
        }
        self.matmul(
            &self.weights.tok_emb,
            &ws.x_norm[..batch * d_model],
            &mut ws.logits[..batch * cfg.vocab_size],
            batch,
        );
        Ok(())
    }
}

#[inline]
fn dequantize_q8_row(mat: &QuantMatrix, row: usize, out: &mut [f32]) {
    let lut = f16_lut();
    let row_bytes = mat.row_bytes();
    let base = row * row_bytes;
    let n_blocks = mat.blocks_per_row();
    for g in 0..n_blocks {
        let blk = &mat.data[base + g * Q8_BLOCK_BYTES..base + (g + 1) * Q8_BLOCK_BYTES];
        let scale = lut[u16::from_le_bytes([blk[0], blk[1]]) as usize];
        let dst = &mut out[g * GROUP_SIZE..(g + 1) * GROUP_SIZE];
        for i in 0..GROUP_SIZE {
            dst[i] = (blk[2 + i] as i8) as f32 * scale;
        }
    }
}

#[inline]
fn rmsnorm_batch(x: &[f32], weight: &[f32], eps: f32, dim: usize, out: &mut [f32]) {
    let n_rows = x.len() / dim;
    for r in 0..n_rows {
        let src = &x[r * dim..(r + 1) * dim];
        let dst = &mut out[r * dim..(r + 1) * dim];
        let mut ss = 0.0f32;
        for &v in src {
            ss += v * v;
        }
        let inv_rms = 1.0f32 / ((ss / dim as f32) + eps).sqrt();
        for i in 0..dim {
            dst[i] = src[i] * inv_rms * weight[i];
        }
    }
}

#[inline]
fn apply_rope_inplace(vec: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = cos.len();
    for i in 0..half {
        let x1 = vec[i];
        let x2 = vec[i + half];
        let c = cos[i];
        let s = sin[i];
        vec[i] = x1 * c - x2 * s;
        vec[i + half] = x2 * c + x1 * s;
    }
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { dot_f32_avx2(a, b) };
        }
    }
    let mut sum = 0.0f32;
    for i in 0..a.len() {
        sum += a[i] * b[i];
    }
    sum
}

#[inline]
fn axpy_f32(alpha: f32, x: &[f32], y: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { axpy_f32_avx2(alpha, x, y) };
            return;
        }
    }
    for i in 0..x.len() {
        y[i] += alpha * x[i];
    }
}

/// Computes `out[b * mat.rows + r]` for `r in r_start..r_end` and `b in 0..batch`.
#[inline]
fn matmul_rows_range(
    mat: &QuantMatrix,
    x: &[f32],
    out: &mut [f32],
    batch: usize,
    r_start: usize,
    r_end: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                if mat.is_q4 {
                    matmul_q4_avx2(mat, x, out, batch, r_start, r_end);
                } else {
                    matmul_q8_avx2(mat, x, out, batch, r_start, r_end);
                }
            }
            return;
        }
    }
    matmul_scalar(mat, x, out, batch, r_start, r_end);
}

fn matmul_scalar(
    mat: &QuantMatrix,
    x: &[f32],
    out: &mut [f32],
    batch: usize,
    r_start: usize,
    r_end: usize,
) {
    let lut = f16_lut();
    let n_blocks = mat.blocks_per_row();
    let cols = mat.cols;
    let rows = mat.rows;
    let block_bytes = if mat.is_q4 { Q4_BLOCK_BYTES } else { Q8_BLOCK_BYTES };
    let row_bytes = n_blocks * block_bytes;

    for r in r_start..r_end {
        let r_off = r * row_bytes;
        for b in 0..batch {
            let x_row = &x[b * cols..(b + 1) * cols];
            let mut sum = 0.0f32;
            for g in 0..n_blocks {
                let blk = &mat.data[r_off + g * block_bytes..r_off + (g + 1) * block_bytes];
                let scale = lut[u16::from_le_bytes([blk[0], blk[1]]) as usize];
                let xg = &x_row[g * GROUP_SIZE..(g + 1) * GROUP_SIZE];
                let mut bsum = 0.0f32;
                if mat.is_q4 {
                    for i in 0..16 {
                        let byte = blk[2 + i];
                        let q0 = ((byte & 0x0F) as i8 - 8) as f32;
                        let q1 = (((byte >> 4) & 0x0F) as i8 - 8) as f32;
                        bsum += q0 * xg[2 * i] + q1 * xg[2 * i + 1];
                    }
                } else {
                    for i in 0..GROUP_SIZE {
                        bsum += (blk[2 + i] as i8) as f32 * xg[i];
                    }
                }
                sum += bsum * scale;
            }
            out[b * rows + r] = sum;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum_m256(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    let res = _mm_add_ss(sums, shuf2);
    _mm_cvtss_f32(res)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let len = a.len();
    let mut i = 0usize;
    let mut acc = _mm256_setzero_ps();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    while i + 8 <= len {
        let va = _mm256_loadu_ps(ap.add(i));
        let vb = _mm256_loadu_ps(bp.add(i));
        acc = _mm256_fmadd_ps(va, vb, acc);
        i += 8;
    }
    let mut sum = hsum_m256(acc);
    while i < len {
        sum += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_avx2(alpha: f32, x: &[f32], y: &mut [f32]) {
    use std::arch::x86_64::*;
    let len = x.len();
    let mut i = 0usize;
    let va = _mm256_set1_ps(alpha);
    let xp = x.as_ptr();
    let yp = y.as_mut_ptr();
    while i + 8 <= len {
        let vx = _mm256_loadu_ps(xp.add(i));
        let vy = _mm256_loadu_ps(yp.add(i));
        _mm256_storeu_ps(yp.add(i), _mm256_fmadd_ps(va, vx, vy));
        i += 8;
    }
    while i < len {
        *yp.add(i) += alpha * *xp.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matmul_q8_avx2(
    mat: &QuantMatrix,
    x: &[f32],
    out: &mut [f32],
    batch: usize,
    r_start: usize,
    r_end: usize,
) {
    use std::arch::x86_64::*;
    let lut = f16_lut();
    let n_blocks = mat.blocks_per_row();
    let cols = mat.cols;
    let rows = mat.rows;
    let row_bytes = n_blocks * Q8_BLOCK_BYTES;
    let data_ptr = mat.data.as_ptr();
    let x_ptr = x.as_ptr();
    let out_ptr = out.as_mut_ptr();

    for r in r_start..r_end {
        let r_ptr = data_ptr.add(r * row_bytes);
        let mut b_base = 0usize;
        while b_base < batch {
            let b_cnt = (batch - b_base).min(8);
            let mut acc = [_mm256_setzero_ps(); 8];

            for g in 0..n_blocks {
                let blk_ptr = r_ptr.add(g * Q8_BLOCK_BYTES);
                let s_bits = u16::from_le_bytes([*blk_ptr, *blk_ptr.add(1)]);
                let scale_v = _mm256_set1_ps(lut[s_bits as usize]);
                let qs_ptr = blk_ptr.add(2);

                let q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(qs_ptr as *const __m128i)));
                let q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(qs_ptr.add(8) as *const __m128i)));
                let q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(qs_ptr.add(16) as *const __m128i)));
                let q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(qs_ptr.add(24) as *const __m128i)));

                let w0 = _mm256_mul_ps(q0, scale_v);
                let w1 = _mm256_mul_ps(q1, scale_v);
                let w2 = _mm256_mul_ps(q2, scale_v);
                let w3 = _mm256_mul_ps(q3, scale_v);

                let col_off = g * GROUP_SIZE;
                for bi in 0..b_cnt {
                    let xp = x_ptr.add((b_base + bi) * cols + col_off);
                    let x0 = _mm256_loadu_ps(xp);
                    let x1 = _mm256_loadu_ps(xp.add(8));
                    let x2 = _mm256_loadu_ps(xp.add(16));
                    let x3 = _mm256_loadu_ps(xp.add(24));
                    let mut a = acc[bi];
                    a = _mm256_fmadd_ps(w0, x0, a);
                    a = _mm256_fmadd_ps(w1, x1, a);
                    a = _mm256_fmadd_ps(w2, x2, a);
                    a = _mm256_fmadd_ps(w3, x3, a);
                    acc[bi] = a;
                }
            }

            for bi in 0..b_cnt {
                *out_ptr.add((b_base + bi) * rows + r) = hsum_m256(acc[bi]);
            }
            b_base += b_cnt;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matmul_q4_avx2(
    mat: &QuantMatrix,
    x: &[f32],
    out: &mut [f32],
    batch: usize,
    r_start: usize,
    r_end: usize,
) {
    use std::arch::x86_64::*;
    let lut = f16_lut();
    let n_blocks = mat.blocks_per_row();
    let cols = mat.cols;
    let rows = mat.rows;
    let row_bytes = n_blocks * Q4_BLOCK_BYTES;
    let data_ptr = mat.data.as_ptr();
    let x_ptr = x.as_ptr();
    let out_ptr = out.as_mut_ptr();

    let mask_0f = _mm_set1_epi8(0x0F);
    let bias_8 = _mm_set1_epi8(8);

    for r in r_start..r_end {
        let r_ptr = data_ptr.add(r * row_bytes);
        let mut b_base = 0usize;
        while b_base < batch {
            let b_cnt = (batch - b_base).min(8);
            let mut acc = [_mm256_setzero_ps(); 8];

            for g in 0..n_blocks {
                let blk_ptr = r_ptr.add(g * Q4_BLOCK_BYTES);
                let s_bits = u16::from_le_bytes([*blk_ptr, *blk_ptr.add(1)]);
                let scale_v = _mm256_set1_ps(lut[s_bits as usize]);
                let raw16 = _mm_loadu_si128(blk_ptr.add(2) as *const __m128i);

                let lo = _mm_sub_epi8(_mm_and_si128(raw16, mask_0f), bias_8);
                let hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw16, 4), mask_0f), bias_8);

                let first16 = _mm_unpacklo_epi8(lo, hi);
                let second16 = _mm_unpackhi_epi8(lo, hi);

                let q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(first16));
                let q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(first16, 8)));
                let q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(second16));
                let q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(second16, 8)));

                let w0 = _mm256_mul_ps(q0, scale_v);
                let w1 = _mm256_mul_ps(q1, scale_v);
                let w2 = _mm256_mul_ps(q2, scale_v);
                let w3 = _mm256_mul_ps(q3, scale_v);

                let col_off = g * GROUP_SIZE;
                for bi in 0..b_cnt {
                    let xp = x_ptr.add((b_base + bi) * cols + col_off);
                    let x0 = _mm256_loadu_ps(xp);
                    let x1 = _mm256_loadu_ps(xp.add(8));
                    let x2 = _mm256_loadu_ps(xp.add(16));
                    let x3 = _mm256_loadu_ps(xp.add(24));
                    let mut a = acc[bi];
                    a = _mm256_fmadd_ps(w0, x0, a);
                    a = _mm256_fmadd_ps(w1, x1, a);
                    a = _mm256_fmadd_ps(w2, x2, a);
                    a = _mm256_fmadd_ps(w3, x3, a);
                    acc[bi] = a;
                }
            }

            for bi in 0..b_cnt {
                *out_ptr.add((b_base + bi) * rows + r) = hsum_m256(acc[bi]);
            }
            b_base += b_cnt;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{RmxModelWeights, QUANT_Q4_0_EMB_Q8, QUANT_Q8_0};
    use std::path::Path;

    #[test]
    fn test_matmul_avx2_vs_scalar_q8_and_q4() {
        for &is_q4 in &[false, true] {
            let rows = 64usize;
            let cols = 128usize;
            let n_blocks = cols / GROUP_SIZE;
            let blk_bytes = if is_q4 { Q4_BLOCK_BYTES } else { Q8_BLOCK_BYTES };
            let mut data = vec![0u8; rows * n_blocks * blk_bytes];
            for r in 0..rows {
                for g in 0..n_blocks {
                    let off = (r * n_blocks + g) * blk_bytes;
                    // scale = 0.0625 -> f16 0x2C00
                    data[off] = 0x00;
                    data[off + 1] = 0x2C;
                    for j in 2..blk_bytes {
                        data[off + j] = ((r * 31 + g * 17 + j * 13) % 251) as u8;
                    }
                }
            }
            let mat = QuantMatrix {
                rows,
                cols,
                is_q4,
                data,
            };
            let batch = 5usize;
            let mut x = vec![0.0f32; batch * cols];
            for i in 0..x.len() {
                x[i] = ((i as f32 * 0.13).sin()) * 1.5;
            }
            let mut out_scalar = vec![0.0f32; batch * rows];
            let mut out_fast = vec![0.0f32; batch * rows];
            matmul_scalar(&mat, &x, &mut out_scalar, batch, 0, rows);
            matmul_rows_range(&mat, &x, &mut out_fast, batch, 0, rows);

            let max_diff = out_scalar
                .iter()
                .zip(out_fast.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "is_q4={is_q4}: max_diff={max_diff} exceeds 1e-4"
            );
        }
    }

    #[test]
    fn test_kv_cache_equivalence_on_8m_q8() {
        let model_path = Path::new("../../../exports/rimex_8m_q8.rmx");
        assert!(model_path.exists(), "missing {model_path:?}");
        let weights = RmxModelWeights::load_file(model_path).unwrap();
        assert!(weights.cfg.quant_type == QUANT_Q8_0 || weights.cfg.quant_type == QUANT_Q4_0_EMB_Q8);
        let engine = RimexEngine::new(weights, 2);
        let cfg = engine.cfg();
        let tokens = [1usize, 12, 45, 108, 250, 77];

        // Full sequence pass
        let mut kv_full = KvCache::new(cfg, 1);
        let mut ws_full = Workspace::new(cfg, cfg.max_seq_len, 1);
        engine
            .forward_step(&tokens, 1, tokens.len(), &mut kv_full, &mut ws_full)
            .unwrap();
        let full_logits = ws_full.logits[..cfg.vocab_size].to_vec();

        // Step-by-step pass with KV cache
        let mut kv_step = KvCache::new(cfg, 1);
        let mut ws_step = Workspace::new(cfg, cfg.max_seq_len, 1);
        for &tok in &tokens {
            engine
                .forward_step(&[tok], 1, 1, &mut kv_step, &mut ws_step)
                .unwrap();
        }
        let step_logits = &ws_step.logits[..cfg.vocab_size];

        let max_diff = full_logits
            .iter()
            .zip(step_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "KV-cache step-by-step vs full-sequence max_diff={max_diff} >= 1e-4"
        );
    }
}
