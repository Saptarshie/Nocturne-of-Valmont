//! Native Rust FLAN-T5 ONNX impulse classifier (drop-in replacement for subconscious.py).
//! No dialogue or character names enter this module.

use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::TensorRef;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use tokenizers::Tokenizer;

pub const MAX_BATCH: usize = 16;

const LABELS: &[(&str, &str)] = &[
    ("wait", "pause"),
    ("hide", "cover"),
    ("look", "glare"),
    ("move", "counter_offer"),
    ("leave", "flee"),
];

pub fn asset_mime(key: &str) -> Option<&'static str> {
    match key {
        "worker.mjs"
        | "ort.wasm.min.mjs"
        | "ort-wasm-simd-threaded.mjs"
        | "tokenizers.min.mjs" => Some("text/javascript"),
        "ort-wasm-simd-threaded.wasm" => Some("application/wasm"),
        "encoder_model_quantized.onnx" | "decoder_model_quantized.onnx" => {
            Some("application/octet-stream")
        }
        "tokenizer.json" | "tokenizer_config.json" => Some("application/json"),
        _ => None,
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImpulseFrame {
    pub event: String,
    pub private: bool,
    pub trust: i64,
    pub affection: i64,
    pub fear: i64,
    pub anger: i64,
    pub courage: i64,
    pub pride: i64,
}

impl ImpulseFrame {
    pub fn is_valid(&self) -> bool {
        (self.event == "GUARD_ENTERED" || self.event == "THIRD_PARTY_NEAR")
            && self.private
            && (-100..=100).contains(&self.trust)
            && (0..=100).contains(&self.affection)
            && (0..=100).contains(&self.fear)
            && (0..=100).contains(&self.anger)
            && (0..=100).contains(&self.courage)
            && (0..=100).contains(&self.pride)
    }

    pub fn prompt(&self) -> String {
        let actor = if self.event == "GUARD_ENTERED" {
            "a guard"
        } else {
            "another guest"
        };
        let mood = if self.fear >= 14 {
            "anxious"
        } else if self.anger >= 10 {
            "offended"
        } else if self.pride >= 60 {
            "proud"
        } else {
            "calm"
        };
        let friend = if self.trust + self.affection > 60 {
            "a dear friend"
        } else {
            "an acquaintance"
        };
        format!(
            "I am {mood}. While I share a secret with {friend}, {actor} approaches. \
             To protect our privacy, what should I do? Pick one word: wait, hide, look, move, leave."
        )
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ImpulseOutput {
    pub state: &'static str,
    pub impulse: String,
    pub scores: HashMap<String, f64>,
}

struct LoadedModel {
    tokenizer: Tokenizer,
    choices: Vec<(usize, String)>,
    encoder: Session,
    decoder: Session,
}

struct InnerState {
    model: Option<LoadedModel>,
    unavailable: bool,
    cache: HashMap<String, ImpulseOutput>,
}

pub struct LocalImpulse {
    fast_dir: PathBuf,
    inner: Mutex<InnerState>,
}

impl LocalImpulse {
    pub fn new(fast_dir: PathBuf) -> Self {
        Self {
            fast_dir,
            inner: Mutex::new(InnerState {
                model: None,
                unavailable: false,
                cache: HashMap::new(),
            }),
        }
    }

    pub fn fast_dir(&self) -> &Path {
        &self.fast_dir
    }

    fn load_model(fast_dir: &Path) -> Result<LoadedModel, String> {
        let enc_path = fast_dir.join("encoder_model_quantized.onnx");
        let dec_path = fast_dir.join("decoder_model_quantized.onnx");
        let tok_path = fast_dir.join("tokenizer.json");
        for p in [&enc_path, &dec_path, &tok_path] {
            if !p.is_file() {
                return Err(format!("missing model file: {}", p.display()));
            }
        }
        let tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| format!("tokenizer load failed: {e}"))?;

        let mut choices = Vec::with_capacity(LABELS.len());
        for (word, label) in LABELS {
            let enc = tokenizer
                .encode(*word, false)
                .map_err(|e| format!("encode label failed: {e}"))?;
            let id = *enc
                .get_ids()
                .first()
                .ok_or_else(|| format!("empty token id for {word}"))?;
            choices.push((id as usize, (*label).to_string()));
        }

        let env = ort::init()
            .with_name("nocturne_of_valmont")
            .build()
            .map_err(|e| format!("ort env init failed: {e}"))?;

        let encoder = Session::builder(&env)
            .map_err(|e| e.to_string())?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| e.to_string())?
            .with_intra_threads(2)
            .map_err(|e| e.to_string())?
            .with_inter_threads(1)
            .map_err(|e| e.to_string())?
            .commit_from_file(&enc_path)
            .map_err(|e| format!("encoder load failed: {e}"))?;

        let decoder = Session::builder(&env)
            .map_err(|e| e.to_string())?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| e.to_string())?
            .with_intra_threads(2)
            .map_err(|e| e.to_string())?
            .with_inter_threads(1)
            .map_err(|e| e.to_string())?
            .commit_from_file(&dec_path)
            .map_err(|e| format!("decoder load failed: {e}"))?;

        Ok(LoadedModel {
            tokenizer,
            choices,
            encoder,
            decoder,
        })
    }

    fn infer_prompts(
        loaded: &mut LoadedModel,
        prompts: &[String],
    ) -> Result<HashMap<String, ImpulseOutput>, String> {
        let mut encoded: Vec<Vec<u32>> = Vec::with_capacity(prompts.len());
        let mut max_len = 0usize;
        for p in prompts {
            let enc = loaded
                .tokenizer
                .encode(p.as_str(), true)
                .map_err(|e| format!("encode prompt failed: {e}"))?;
            let ids = enc.get_ids().to_vec();
            if ids.len() > max_len {
                max_len = ids.len();
            }
            encoded.push(ids);
        }
        let batch_size = encoded.len();
        if batch_size == 0 || max_len == 0 {
            return Err("empty batch".into());
        }

        let mut input_ids = vec![0i64; batch_size * max_len];
        let mut attention_mask = vec![0i64; batch_size * max_len];
        for (row, seq) in encoded.iter().enumerate() {
            let base = row * max_len;
            for (col, &tok_id) in seq.iter().enumerate() {
                input_ids[base + col] = tok_id as i64;
                attention_mask[base + col] = 1;
            }
        }

        let enc_ids_tensor =
            TensorRef::from_array_view(([batch_size, max_len], input_ids.as_slice()))
                .map_err(|e| e.to_string())?;
        let enc_mask_tensor =
            TensorRef::from_array_view(([batch_size, max_len], attention_mask.as_slice()))
                .map_err(|e| e.to_string())?;

        let enc_outputs = loaded
            .encoder
            .run(ort::inputs![
                "input_ids" => enc_ids_tensor,
                "attention_mask" => enc_mask_tensor
            ])
            .map_err(|e| format!("encoder run failed: {e}"))?;

        let (hidden_shape, hidden_data) = enc_outputs["last_hidden_state"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("extract last_hidden_state failed: {e}"))?;
        let hidden_dims: Vec<usize> = hidden_shape.iter().map(|&d| d as usize).collect();
        let hidden_vec = hidden_data.to_vec();
        drop(enc_outputs);

        let dec_input_ids = vec![0i64; batch_size];
        let dec_ids_tensor =
            TensorRef::from_array_view(([batch_size, 1usize], dec_input_ids.as_slice()))
                .map_err(|e| e.to_string())?;
        let dec_mask_tensor =
            TensorRef::from_array_view(([batch_size, max_len], attention_mask.as_slice()))
                .map_err(|e| e.to_string())?;
        let dec_hidden_tensor =
            TensorRef::from_array_view((hidden_dims.as_slice(), hidden_vec.as_slice()))
                .map_err(|e| e.to_string())?;

        let dec_outputs = loaded
            .decoder
            .run(ort::inputs![
                "input_ids" => dec_ids_tensor,
                "encoder_attention_mask" => dec_mask_tensor,
                "encoder_hidden_states" => dec_hidden_tensor
            ])
            .map_err(|e| format!("decoder run failed: {e}"))?;

        let (logits_shape, logits_data) = dec_outputs["logits"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("extract logits failed: {e}"))?;
        if logits_shape.len() != 3 {
            return Err(format!("unexpected logits rank: {}", logits_shape.len()));
        }
        let seq_len = logits_shape[1] as usize;
        let vocab_size = logits_shape[2] as usize;

        let mut results = HashMap::with_capacity(batch_size);
        for (row, p_str) in prompts.iter().enumerate() {
            let offset = row * seq_len * vocab_size; // step 0 logits
            let mut best_label = String::new();
            let mut best_val = f32::NEG_INFINITY;
            let mut scores = HashMap::with_capacity(loaded.choices.len());
            for (tok_id, label) in &loaded.choices {
                let val = logits_data
                    .get(offset + *tok_id)
                    .copied()
                    .unwrap_or(f32::NEG_INFINITY);
                if val > best_val {
                    best_val = val;
                    best_label = label.clone();
                }
                let rounded = ((val as f64) * 100_000.0).round() / 100_000.0;
                scores.insert(label.clone(), rounded);
            }
            results.insert(
                p_str.clone(),
                ImpulseOutput {
                    state: "ready",
                    impulse: best_label,
                    scores,
                },
            );
        }
        Ok(results)
    }

    pub fn classify_batch(&self, frames: &[ImpulseFrame]) -> Vec<Value> {
        let prompts: Vec<String> = frames.iter().map(|f| f.prompt()).collect();
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(_) => return vec![json!({ "state": "unavailable" }); frames.len()],
        };
        if guard.unavailable {
            return vec![json!({ "state": "unavailable" }); frames.len()];
        }

        let mut missing: Vec<String> = Vec::new();
        for p in &prompts {
            if !guard.cache.contains_key(p) && !missing.contains(p) {
                missing.push(p.clone());
            }
        }

        if !missing.is_empty() {
            if guard.model.is_none() {
                match Self::load_model(&self.fast_dir) {
                    Ok(m) => guard.model = Some(m),
                    Err(e) => {
                        eprintln!("[Valmont T5] unavailable: {e}");
                        guard.unavailable = true;
                        return vec![json!({ "state": "unavailable" }); frames.len()];
                    }
                }
            }
            let computed = if let Some(ref mut m) = guard.model {
                Self::infer_prompts(m, &missing)
            } else {
                Err("model missing".into())
            };
            match computed {
                Ok(map) => {
                    guard.cache.extend(map);
                }
                Err(e) => {
                    eprintln!("[Valmont T5] inference error: {e}");
                    guard.unavailable = true;
                    return vec![json!({ "state": "unavailable" }); frames.len()];
                }
            }
        }

        prompts
            .iter()
            .map(|p| match guard.cache.get(p) {
                Some(out) => serde_json::to_value(out).unwrap_or_else(|_| json!({ "state": "unavailable" })),
                None => json!({ "state": "unavailable" }),
            })
            .collect()
    }

    pub fn classify(&self, frame: &ImpulseFrame) -> Value {
        self.classify_batch(std::slice::from_ref(frame))
            .into_iter()
            .next()
            .unwrap_or_else(|| json!({ "state": "unavailable" }))
    }
}
