//! Numerical checks at the exact tensor shapes used by DINOv3.

use meganeura::Graph;
use meganeura::train::{Mode, SessionConfig};

#[test]
fn full_attention_matches_cpu_at_dinov3_shape() {
    let sequence = 201usize;
    let heads = 6usize;
    let head_dim = 64usize;
    let hidden = heads * head_dim;

    let mut graph = Graph::new();
    let q_node = graph.input("q", &[sequence, hidden]);
    let k_node = graph.input("k", &[sequence, hidden]);
    let v_node = graph.input("v", &[sequence, hidden]);
    let output = graph.full_attention(
        q_node,
        k_node,
        v_node,
        heads as u32,
        heads as u32,
        head_dim as u32,
    );
    graph.set_outputs(vec![output]);

    let q: Vec<f32> = (0..sequence * hidden)
        .map(|i| (i as f32 * 0.013).sin() * 0.2)
        .collect();
    let k: Vec<f32> = (0..sequence * hidden)
        .map(|i| (i as f32 * 0.017 + 0.3).cos() * 0.2)
        .collect();
    let v: Vec<f32> = (0..sequence * hidden)
        .map(|i| (i as f32 * 0.019 - 0.2).sin() * 0.2)
        .collect();

    let mut expected = vec![0.0f32; sequence * hidden];
    let scale = 1.0 / (head_dim as f32).sqrt();
    for query in 0..sequence {
        for head in 0..heads {
            let offset = head * head_dim;
            let mut scores = vec![0.0f32; sequence];
            for key in 0..sequence {
                scores[key] = (0..head_dim)
                    .map(|dimension| {
                        q[query * hidden + offset + dimension]
                            * k[key * hidden + offset + dimension]
                    })
                    .sum::<f32>()
                    * scale;
            }
            let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let denominator: f32 = scores.iter().map(|score| (*score - maximum).exp()).sum();
            for dimension in 0..head_dim {
                expected[query * hidden + offset + dimension] = scores
                    .iter()
                    .enumerate()
                    .map(|(key, score)| {
                        (*score - maximum).exp() * v[key * hidden + offset + dimension]
                    })
                    .sum::<f32>()
                    / denominator;
            }
        }
    }

    let gpu = dinovision::init_context(None).expect("GPU context");
    let (mut session, _) = meganeura::train::build(
        &graph,
        SessionConfig {
            mode: Mode::Inference,
            gpu: Some(gpu),
            ..Default::default()
        },
    );
    session.set_input("q", &q);
    session.set_input("k", &k);
    session.set_input("v", &v);
    session.step();
    session.wait();
    let actual = session.read_output(expected.len());
    let maximum_error = actual
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        maximum_error < 2e-4,
        "full attention differs by {maximum_error} at DINOv3 shape"
    );
}

#[test]
fn trailing_layer_scale_matches_cpu_at_dinov3_shape() {
    let tokens = 201usize;
    let hidden = 384usize;
    let mut graph = Graph::new();
    let input = graph.input("input", &[tokens, hidden]);
    let gain = graph.input("gain", &[hidden]);
    let transposed = graph.transpose(input);
    let flat = graph.reshape(transposed, &[hidden * tokens]);
    let scaled = graph.mul_per_channel(flat, gain, hidden as u32, tokens as u32);
    let scaled = graph.reshape(scaled, &[hidden, tokens]);
    let output = graph.transpose(scaled);
    graph.set_outputs(vec![output]);

    let values: Vec<f32> = (0..tokens * hidden)
        .map(|index| (index as f32 * 0.017).sin())
        .collect();
    let gains: Vec<f32> = (0..hidden)
        .map(|index| 0.1 + index as f32 / hidden as f32)
        .collect();
    let expected: Vec<f32> = values
        .iter()
        .enumerate()
        .map(|(index, value)| value * gains[index % hidden])
        .collect();

    let gpu = dinovision::init_context(None).expect("GPU context");
    let (mut session, _) = meganeura::train::build(
        &graph,
        SessionConfig {
            mode: Mode::Inference,
            gpu: Some(gpu),
            ..Default::default()
        },
    );
    session.set_input("input", &values);
    session.set_input("gain", &gains);
    session.step();
    session.wait();
    let actual = session.read_output(expected.len());
    let maximum_error = actual
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        maximum_error < 1e-5,
        "trailing LayerScale differs by {maximum_error}"
    );
}
