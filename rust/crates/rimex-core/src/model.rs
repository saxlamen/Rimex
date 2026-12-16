//! RimexLM forward engine with pre-allocated KV cache, GQA, RoPE, and AVX2+FMA Q8_0/Q4_0 kernels.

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
    pub seq_len: usize,
    pub batch_size: usize,
    k: Vec<f32>,
    v: Vec<f32>,
    gather_tmp: Vec<f32>,
}

impl KvCache {
    pub fn new(cfg: &ModelConfig, max_batch: usize) -> Self {
        let layer_elems = max_batch * cfg.n_kv_heads * cfg.max_seq_len * cfg.head_dim;
        let total = cfg.n_layers * layer_elems;
        Self {
            n_layers: cfg.n_layers,
            max_batch,
            n_kv_heads: cfg.n_kv_heads,
            max_seq_len: cfg.max_seq_len,
            head_dim: cfg.head_dim,
            seq_len: 0,
            batch_size: 1,
            k: vec![0.0; total],
            v: vec![0.0; total],
            gather_tmp: vec![0.0; layer_elems],
        }
    }

    pub fn clear(&mut self) {
        self.seq_len = 0;
        self.batch_size = 1;
    }

    #[inline]
    fn slot_offset(&self, layer: usize, b: usize, kv_h: usize, pos: usize) -> usize {
        (((layer * self.max_batch + b) * self.n_kv_heads + kv_h) * self.max_seq_len + pos)
            * self.head_dim
    }

    /// Replicate beam 0's KV state across `0..new_batch` (used after context prefill).
    pub fn replicate_beam0(&mut self, new_batch: usize) {
        assert!(new_batch <= self.max_batch);
        if new_batch <= 1 || self.seq_len == 0 {
            self.batch_size = new_batch;
            return;
        }
        let copy_len = self.seq_len * self.head_dim;
        for layer in 0..self.n_layers {
            for kv_h in 0..self.n_kv_heads {
                let src_off = self.slot_offset(layer, 0, kv_h, 0);
                for b in 1..new_batch {
                    let dst_off = self.slot_offset(layer, b, kv_h, 0);
                    self.k.copy_within(src_off..src_off + copy_len, dst_off);
                    self.v.copy_within(src_off..src_off + copy_len, dst_off);
                }
            }
        }
        self.batch_size = new_batch;
    }

    /// Gather surviving beam indices `[0..new_batch]` in-place without heap allocation.
    pub fn gather_beams(&mut self, beam_indices: &[usize]) {
        let new_batch = beam_indices.len();
        assert!(new_batch <= self.max_batch);
        if self.seq_len == 0 {
            self.batch_size = new_batch;
            return;
        }
        let copy_len = self.seq_len * self.head_dim;
        let head_stride = self.max_seq_len * self.head_dim;
        let batch_stride = self.n_kv_heads * head_stride;

        for layer in 0..self.n_layers {
            let layer_base = layer * self.max_batch * batch_stride;
            // Gather K
            for (dst_b, &src_b) in beam_indices.iter().enumerate() {
                for kv_h in 0..self.n_kv_heads {
                    let src_off = layer_base + src_b * batch_stride + kv_h * head_stride;
                    let tmp_off = dst_b * batch_stride + kv_h * head_stride;
                    self.gather_tmp[tmp_off..tmp_off + copy_len]
                        .copy_from_slice(&self.k[src_off..src_off + copy_len]);
                }
            }
            for b in 0..new_batch {
                for kv_h in 0..self.n_kv_heads {
                    let dst_off = layer_base + b * batch_stride + kv_h * head_stride;
                    let tmp_off = b * batch_stride + kv_h * head_stride;
                    self.k[dst_off..dst_off + copy_len]
                        .copy_from_slice(&self.gather_tmp[tmp_off..tmp_off + copy_len]);
                }
            }

            // Gather V
            for (dst_b, &src_b) in beam_indices.iter().enumerate() {
                for kv_h in 0..self.n_kv_heads {
                    let src_off = layer_base + src_b * batch_stride + kv_h * head_stride;
                    let tmp_off = dst_b * batch_stride + kv_h * head_stride;
                    self.gather_tmp[tmp_off..tmp_off + copy_len]
                        .copy_from_slice(&self.v[src_off..src_off + copy_len]);
                }
            }
            for b in 0..new_batch {
                for kv_h in 0..self.n_kv_heads {
                    let dst_off = layer_base + b * batch_stride + kv_h * head_stride;
                    let tmp_off = b * batch_stride + kv_h * head_stride;
                    self.v[dst_off..dst_off + copy_len]
                        .copy_from_slice(&self.gather_tmp[tmp_off..tmp_off + copy_len]);
                }
            }
        }
        self.batch_size = new_batch;
    }

    pub fn clone_from_other(&mut self, other: &KvCache) {
        self.seq_len = other.seq_len;
        self.batch_size = other.batch_size;
        if other.seq_len == 0 {
            return;
        }
        let copy_len = other.seq_len * self.head_dim;
        for layer in 0..self.n_layers {
            for b in 0..other.batch_size {
                for kv_h in 0..self.n_kv_heads {
                    let dst_off = self.slot_offset(layer, b, kv_h, 0);
                    let src_off = other.slot_offset(layer, b, kv_h, 0);
                    self.k[dst_off..dst_off + copy_len]
                        .copy_from_slice(&other.k[src_off..src_off + copy_len]);
                    self.v[dst_off..dst_off + copy_len]
                        .copy_from_slice(&other.v[src_off..src_off + copy_len]);
                }
            }
        }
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
        if let Some(pool) = &self.pool {
            if mat.rows >= 512 {
                pool.parallel_matmul(mat, x, out, batch);
                return;
            }
        }
        matmul_rows_range(mat, x, out, batch, 0, mat.rows);
    }

    /// Forward pass for a single batch of tokens (used for prefill with `batch=1, seq_len=T`
    /// OR beam step with `batch=B, seq_len=1`), updating `kv` in-place and writing last-token
    /// logits `[batch, vocab_size]` into `ws.logits`.
    pub fn forward_step(
        &self,
        tokens: &[usize],
        batch: usize,
        seq_len: usize,
        kv: &mut KvCache,
        ws: &mut Workspace,
    ) -> Result<(), String> {
        let cfg = &self.weights.cfg;
        let start_pos = kv.seq_len;
        if start_pos + seq_len > cfg.max_seq_len {
            return Err(format!(
                "Sequence length {} exceeds max_seq_len {}",
                start_pos + seq_len,
                cfg.max_seq_len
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
                        let cache_off = kv.slot_offset(layer_idx, b, kv_h, pos);
                        kv.k[cache_off..cache_off + cfg.head_dim]
                            .copy_from_slice(&ws.k[k_off..k_off + cfg.head_dim]);
                        let v_off = row * kv_dim + kv_h * cfg.head_dim;
                        kv.v[cache_off..cache_off + cfg.head_dim]
                            .copy_from_slice(&ws.v[v_off..v_off + cfg.head_dim]);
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
                            let c_off = kv.slot_offset(layer_idx, b, kv_h, s);
                            let sc = dot_f32(q_vec, &kv.k[c_off..c_off + cfg.head_dim]) * inv_sqrt_d;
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
                            let c_off = kv.slot_offset(layer_idx, b, kv_h, s);
                            axpy_f32(
                                ws.attn_scores[s],
                                &kv.v[c_off..c_off + cfg.head_dim],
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

        kv.seq_len = start_pos + seq_len;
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
