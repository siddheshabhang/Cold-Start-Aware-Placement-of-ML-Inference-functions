// ============================================================================
//  wasinn-worker / src/main.rs
//  MobileNetV2 ONNX inference guest using WASI-NN (wasi-nn 0.6, GraphEncoding::Onnx).
//  Delegates tensor execution from inside the WASM sandbox to a native host
//  backend (e.g. ONNX Runtime / Tract / OpenVINO via Wasmtime WASI-NN).
// ============================================================================

use std::fs;
use std::io::{self, BufRead, BufReader, Write};
use std::time::Instant;

use base64::{engine::general_purpose::STANDARD as B64, Engine};
use serde::{Deserialize, Serialize};
use wasi_nn::{ExecutionTarget, GraphBuilder, GraphEncoding, TensorType};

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
    confidence:   f32,
    inference_ms: f64,
}

#[derive(Serialize)]
struct ReadyBanner {
    status:  &'static str,
    load_ms: f64,
}

fn decode_tensor_bytes(req: &InferRequest) -> Result<Vec<u8>, String> {
    if req.mock {
        let floats = vec![0.5_f32; 3 * 224 * 224];
        let mut bytes = Vec::with_capacity(floats.len() * 4);
        for f in floats {
            bytes.extend_from_slice(&f.to_le_bytes());
        }
        return Ok(bytes);
    }
    let b64 = req
        .pixels
        .as_deref()
        .ok_or_else(|| "'pixels' field required when mock=false".to_string())?;
    let raw = B64
        .decode(b64)
        .map_err(|e| format!("base64 decode failed: {}", e))?;
    if raw.len() != 602_112 {
        return Err(format!("expected 602112 bytes, got {}", raw.len()));
    }
    Ok(raw)
}

fn main() {
    let serve_mode = std::env::args().any(|a| a == "--serve");

    let t_load = Instant::now();
    let model_bytes = fs::read("/models/mobilenetv2-int8.onnx")
        .expect("failed to read /models/mobilenetv2-int8.onnx");
    let graph = GraphBuilder::new(GraphEncoding::Onnx, ExecutionTarget::CPU)
        .build_from_bytes(&[&model_bytes])
        .expect("wasi-nn GraphBuilder failed");
    let mut ctx = graph
        .init_execution_context()
        .expect("wasi-nn init_execution_context failed");
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();

    if serve_mode {
        let banner = ReadyBanner {
            status: "ready",
            load_ms,
        };
        writeln!(out, "{}", serde_json::to_string(&banner).unwrap()).unwrap();
        out.flush().unwrap();
    }

    let reader = BufReader::new(stdin.lock());
    let mut out_buf = vec![0.0_f32; 1000];

    for line in reader.lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: InferRequest = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(e) => {
                writeln!(out, "{{\"error\":{:?}}}", e.to_string()).unwrap();
                out.flush().unwrap();
                continue;
            }
        };
        let tensor_bytes = match decode_tensor_bytes(&req) {
            Ok(b) => b,
            Err(e) => {
                writeln!(out, "{{\"error\":{:?}}}", e).unwrap();
                out.flush().unwrap();
                continue;
            }
        };

        let t0 = Instant::now();
        ctx.set_input(0, TensorType::F32, &[1, 3, 224, 224], &tensor_bytes)
            .expect("wasi-nn set_input failed");
        ctx.compute().expect("wasi-nn compute failed");
        let out_bytes = unsafe {
            std::slice::from_raw_parts_mut(
                out_buf.as_mut_ptr() as *mut u8,
                out_buf.len() * std::mem::size_of::<f32>(),
            )
        };
        ctx.get_output(0, out_bytes)
            .expect("wasi-nn get_output failed");
        let inference_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let (best_idx, &best_val) = out_buf
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap();

        let resp = InferResponse {
            class_id: best_idx,
            confidence: best_val,
            inference_ms,
        };
        writeln!(out, "{}", serde_json::to_string(&resp).unwrap()).unwrap();
        out.flush().unwrap();

        if !serve_mode {
            break;
        }
    }
}
