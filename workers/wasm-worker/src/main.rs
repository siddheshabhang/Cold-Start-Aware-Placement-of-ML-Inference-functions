// ============================================================================
//  wasm-worker / src/main.rs
//  MobileNetV2 ONNX inference worker compiled to wasm32-wasip1.
//
//  Modes:
//    1. One-shot (default): reads one JSON object from stdin, runs inference,
//       prints one JSON object to stdout, exits.
//    2. Persistent warm server (`--serve`): loads ONNX model ONCE, prints
//       `{"status":"ready","load_ms":...}`, then loops reading newline-delimited
//       JSON (NDJSON) requests from stdin and writing NDJSON responses to stdout
//       until stdin EOF (scale-to-zero).
//
//  Wire Protocol:
//    INPUT  : {"pixels": "<base64-encoded 602112 bytes RGB float32>"}
//             OR {"mock": true}
//    OUTPUT : {"class_id": 600, "label": "knee pad",
//              "confidence": 3.476, "inference_ms": 142.1}
// ============================================================================

use std::io::{self, BufRead, BufReader, Read, Write};
use std::time::Instant;

use base64::{engine::general_purpose::STANDARD as B64, Engine};
use ndarray::{s, Array4};
use serde::{Deserialize, Serialize};
use tract_onnx::prelude::*;

include!(concat!(env!("OUT_DIR"), "/imagenet_labels.rs"));

type RunnableModel = SimplePlan<TypedFact, Box<dyn TypedOp>, Graph<TypedFact, Box<dyn TypedOp>>>;

#[derive(Deserialize)]
struct InferRequest {
    #[serde(default)]
    pixels: Option<String>,
    #[serde(default)]
    mock: bool,
}

#[derive(Serialize)]
struct InferResponse {
    class_id:     usize,
    label:        String,
    confidence:   f32,
    inference_ms: f64,
}

#[derive(Serialize)]
struct ReadyBanner {
    status:  &'static str,
    load_ms: f64,
}

#[derive(Serialize)]
struct ErrorResponse {
    error: String,
}

fn build_tensor(req: &InferRequest) -> Result<Tensor, String> {
    if req.mock {
        let arr = Array4::<f32>::from_elem((1, 3, 224, 224), 0.5_f32);
        return Ok(arr.into());
    }
    let b64 = req
        .pixels
        .as_deref()
        .ok_or_else(|| "'pixels' field required when mock=false".to_string())?;
    let raw_bytes = B64
        .decode(b64)
        .map_err(|e| format!("base64 decode failed: {}", e))?;
    if raw_bytes.len() != 602_112 {
        return Err(format!(
            "expected 602112 bytes for 1x3x224x224 f32 tensor, got {}",
            raw_bytes.len()
        ));
    }
    let floats: Vec<f32> = raw_bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let arr = Array4::from_shape_vec((1, 3, 224, 224), floats)
        .map_err(|e| format!("tensor shape error: {}", e))?;
    Ok(arr.into())
}

fn infer_once(model: &RunnableModel, req: &InferRequest) -> Result<InferResponse, String> {
    let tensor = build_tensor(req)?;

    let t0 = Instant::now();
    let outputs = model
        .run(tvec![tensor.into()])
        .map_err(|e| format!("inference failed: {}", e))?;
    let inference_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let output = outputs[0]
        .to_array_view::<f32>()
        .map_err(|e| format!("output decode failed: {}", e))?;
    let scores = output.slice(s![0, ..]);

    let (class_id, &confidence) = scores
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .ok_or_else(|| "empty output scores".to_string())?;

    Ok(InferResponse {
        class_id,
        label: IMAGENET_LABELS[class_id].to_string(),
        confidence,
        inference_ms,
    })
}

fn main() -> TractResult<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let serve_mode = args.iter().any(|a| a == "--serve");
    let positional_model = args.iter().find(|a| !a.starts_with("--")).cloned();

    let model_path = std::env::var("WASM_MODEL_PATH")
        .ok()
        .or(positional_model)
        .unwrap_or_else(|| "/models/mobilenetv2-int8.onnx".to_string());

    let t_load = Instant::now();
    let model = tract_onnx::onnx()
        .model_for_path(&model_path)?
        .with_input_fact(
            0,
            InferenceFact::dt_shape(f32::datum_type(), tvec![1, 3, 224, 224]),
        )?
        .into_optimized()?
        .into_runnable()?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let mut stdout = io::stdout().lock();

    if serve_mode {
        // Signal readiness to the gateway control plane.
        let banner = serde_json::to_string(&ReadyBanner {
            status: "ready",
            load_ms,
        })
        .unwrap();
        writeln!(stdout, "{}", banner).unwrap();
        stdout.flush().unwrap();

        let stdin = io::stdin();
        let mut reader = BufReader::new(stdin.lock());
        let mut line = String::new();

        loop {
            line.clear();
            let n = reader.read_line(&mut line).expect("stdin read_line failed");
            if n == 0 {
                // EOF — gateway closed stdin for scale-to-zero.
                break;
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let out_json = match serde_json::from_str::<InferRequest>(trimmed) {
                Ok(req) => match infer_once(&model, &req) {
                    Ok(resp) => serde_json::to_string(&resp).unwrap(),
                    Err(err) => serde_json::to_string(&ErrorResponse { error: err }).unwrap(),
                },
                Err(err) => serde_json::to_string(&ErrorResponse {
                    error: format!("invalid JSON: {}", err),
                })
                .unwrap(),
            };
            writeln!(stdout, "{}", out_json).unwrap();
            stdout.flush().unwrap();
        }
    } else {
        // Legacy one-shot mode (backward compatible with validate_parity.py).
        let mut raw = String::new();
        io::stdin().read_to_string(&mut raw).expect("stdin read failed");
        let req: InferRequest =
            serde_json::from_str(raw.trim()).expect("invalid JSON on stdin");
        let resp = infer_once(&model, &req).expect("inference failed");
        let out = serde_json::to_string(&resp).unwrap();
        writeln!(stdout, "{}", out).unwrap();
        stdout.flush().unwrap();
    }

    Ok(())
}
