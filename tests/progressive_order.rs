//! Integration tests: progressive evaluation order (predict → metric.update → learn).
//!
//! These tests verify the core contract of progressive evaluation: the model
//! is evaluated on its prediction *before* learning from each sample, ensuring
//! an honest measure of generalization on streaming data.

use rill_ml::evaluate::{
    BinaryClassificationSample, RegressionSample, evaluate_binary_classification,
    evaluate_regression, evaluate_regression_with_steps,
};
use rill_ml::metrics::{Accuracy, Mae, Mse};
use rill_ml::models::{BaselineConfig, MeanRegressor};
use rill_ml::{Metric, OnlineRegressor};

#[test]
fn progressive_regression_predicts_before_learning() {
    let mut model = MeanRegressor::new(BaselineConfig::default()).unwrap();
    let mut mae = Mae::default();
    let samples = vec![
        RegressionSample {
            features: vec![],
            target: 10.0,
        },
        RegressionSample {
            features: vec![],
            target: 20.0,
        },
        RegressionSample {
            features: vec![],
            target: 30.0,
        },
    ];

    let (final_mae, steps) = evaluate_regression_with_steps(&mut model, &mut mae, samples).unwrap();

    // Step 0: predict 0.0 (initial), truth 10.0 → err 10
    // Step 1: predict 10.0 (mean of [10]), truth 20.0 → err 10
    // Step 2: predict 15.0 (mean of [10,20]), truth 30.0 → err 15
    // MAE = (10+10+15)/3 = 35/3
    assert!((final_mae.unwrap() - 35.0 / 3.0).abs() < 1e-9);
    assert_eq!(steps.len(), 3);

    let errors: Vec<f64> = steps.iter().map(|s| s.metric_value.unwrap()).collect();
    assert!((errors[0] - 10.0).abs() < 1e-9);
    assert!((errors[1] - 10.0).abs() < 1e-9);
    assert!((errors[2] - 35.0 / 3.0).abs() < 1e-9);
}

#[test]
fn progressive_regression_with_mse() {
    let mut model = MeanRegressor::new(BaselineConfig::default()).unwrap();
    let mut mse = Mse::default();
    let samples = vec![
        RegressionSample {
            features: vec![],
            target: 2.0,
        },
        RegressionSample {
            features: vec![],
            target: 4.0,
        },
    ];

    let final_mse = evaluate_regression(&mut model, &mut mse, samples).unwrap();
    // Step 0: predict 0.0, truth 2.0 → err^2 = 4
    // Step 1: predict 2.0 (mean of [2]), truth 4.0 → err^2 = 4
    // MSE = (4+4)/2 = 4
    assert!((final_mse.unwrap() - 4.0).abs() < 1e-9);
}

#[test]
fn progressive_classification_tracks_accuracy() {
    use rill_ml::models::{LogisticRegression, LogisticRegressionConfig};
    use rill_ml::optim::{Optimizer, SgdConfig};
    let d = 1;
    let mut sgd = SgdConfig::default();
    sgd.learning_rate = 0.5;
    let mut config = LogisticRegressionConfig::default();
    config.optimizer = Optimizer::sgd(d, sgd).unwrap();
    let mut model = LogisticRegression::new(d, config).unwrap();

    let mut accuracy = Accuracy::default();
    let samples: Vec<BinaryClassificationSample> = (0..200)
        .map(|i| BinaryClassificationSample {
            features: vec![if i % 2 == 0 { 1.0 } else { -1.0 }],
            target: i % 2 == 0,
        })
        .collect();

    let final_acc = evaluate_binary_classification(&mut model, &mut accuracy, samples).unwrap();
    assert!(
        final_acc.unwrap() > 0.8,
        "accuracy should be high after learning, got {:?}",
        final_acc
    );
}

#[test]
fn progressive_steps_record_index_sequence() {
    let mut model = MeanRegressor::new(BaselineConfig::default()).unwrap();
    let mut mae = Mae::default();
    let samples: Vec<RegressionSample> = (0..10)
        .map(|i| RegressionSample {
            features: vec![],
            target: i as f64,
        })
        .collect();

    let (_, steps) = evaluate_regression_with_steps(&mut model, &mut mae, samples).unwrap();

    for (i, step) in steps.iter().enumerate() {
        assert_eq!(step.index, i);
    }
}

#[test]
fn progressive_empty_stream_returns_none() {
    let mut model = MeanRegressor::new(BaselineConfig::default()).unwrap();
    let mut mae = Mae::default();
    let samples: Vec<RegressionSample> = vec![];
    let result = evaluate_regression(&mut model, &mut mae, samples).unwrap();
    assert!(result.is_none());
}

#[derive(Clone, Copy, Default)]
struct AllocationCounter {
    enabled: bool,
    bytes: usize,
}

thread_local! {
    static ALLOCATION_COUNTER: std::cell::Cell<AllocationCounter> =
        const { std::cell::Cell::new(AllocationCounter { enabled: false, bytes: 0 }) };
}

struct CountingAllocator;

fn record_allocation(size: usize) {
    let _ = ALLOCATION_COUNTER.try_with(|counter| {
        let mut state = counter.get();
        if state.enabled {
            state.bytes = state.bytes.saturating_add(size);
            counter.set(state);
        }
    });
}

unsafe impl std::alloc::GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        record_allocation(layout.size());
        unsafe { std::alloc::System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: std::alloc::Layout) -> *mut u8 {
        record_allocation(layout.size());
        unsafe { std::alloc::System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: std::alloc::Layout) {
        unsafe { std::alloc::System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(
        &self,
        pointer: *mut u8,
        layout: std::alloc::Layout,
        new_size: usize,
    ) -> *mut u8 {
        record_allocation(new_size);
        unsafe { std::alloc::System.realloc(pointer, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn sample_stream(count: usize) -> impl Iterator<Item = RegressionSample> {
    (0..count).map(|index| RegressionSample {
        features: Vec::new(),
        target: index as f64,
    })
}

fn evaluate_with_allocation_count(count: usize) -> (usize, u64, Option<f64>) {
    let mut model = MeanRegressor::default();
    let mut metric = Mae::default();

    // Initialize the thread-local counter before starting the measurement.
    ALLOCATION_COUNTER.with(|counter| counter.set(AllocationCounter::default()));
    ALLOCATION_COUNTER.with(|counter| {
        counter.set(AllocationCounter {
            enabled: true,
            bytes: 0,
        });
    });
    let result = evaluate_regression(&mut model, &mut metric, sample_stream(count));
    let allocated = ALLOCATION_COUNTER.with(|counter| {
        let state = counter.get();
        counter.set(AllocationCounter::default());
        state.bytes
    });

    let final_value = result.expect("progressive evaluation must succeed");
    (allocated, model.samples_seen(), final_value)
}

#[test]
fn progressive_regression_auxiliary_allocation_is_stream_independent() {
    const SMALL: usize = 1_024;
    const LARGE: usize = 65_536;

    let (small_bytes, small_seen, _) = evaluate_with_allocation_count(SMALL);
    let (large_bytes, large_seen, final_mae) = evaluate_with_allocation_count(LARGE);

    assert_eq!(small_seen, SMALL as u64);
    assert_eq!(large_seen, LARGE as u64);
    let final_mae = final_mae.expect("non-empty stream must produce MAE");
    // For y_i = i and predict-before-learn with a running mean, the
    // absolute errors are 0 at i = 0 and (i + 1) / 2 afterwards.
    let n = LARGE as f64;
    let expected_mae = (n - 1.0) * (n + 2.0) / (4.0 * n);
    assert!(
        (final_mae - expected_mae).abs() <= 1e-10 * expected_mae,
        "unexpected final MAE for {LARGE} streaming samples: \
         actual={final_mae}, expected={expected_mae}"
    );
    assert!(
        large_bytes <= 4_096 && large_bytes <= small_bytes.saturating_add(4_096),
        "auxiliary allocation grew with the stream: small={small_bytes} bytes, \
         large={large_bytes} bytes"
    );
}

#[test]
fn progressive_regression_and_steps_have_identical_final_state() {
    const COUNT: usize = 257;

    let mut plain_model = MeanRegressor::default();
    let mut plain_metric = Mae::default();
    let plain_final =
        evaluate_regression(&mut plain_model, &mut plain_metric, sample_stream(COUNT)).unwrap();

    let mut stepped_model = MeanRegressor::default();
    let mut stepped_metric = Mae::default();
    let (stepped_final, steps) = evaluate_regression_with_steps(
        &mut stepped_model,
        &mut stepped_metric,
        sample_stream(COUNT),
    )
    .unwrap();

    assert_eq!(plain_final, stepped_final);
    assert_eq!(plain_model.mean(), stepped_model.mean());
    assert_eq!(plain_model.samples_seen(), stepped_model.samples_seen());
    assert_eq!(plain_metric.samples_seen(), stepped_metric.samples_seen());
    assert_eq!(steps.len(), COUNT);
    assert_eq!(
        steps.last().and_then(|step| step.metric_value),
        stepped_final
    );
    for (index, step) in steps.iter().enumerate() {
        assert_eq!(step.index, index);
        assert!(step.metric_value.is_some());
    }
}
