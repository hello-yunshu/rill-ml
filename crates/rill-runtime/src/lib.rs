//! Independently distributable runtime for RillML.
//!
//! Implementation modules (`archive`, `handler`, `handler_package`, `package`,
//! `server`) are `pub(crate)` so that downstream code — including the
//! `rill-runtime` and `rill-pack` binaries, integration tests, and external
//! crates — depends only on the top-level re-exports declared in this file.
//! This avoids the dual-module-path problem where both
//! `rill_runtime::handler::wasm::WasmInvokeHandler` and
//! `rill_runtime::WasmInvokeHandler` would otherwise be part of the 1.x
//! public API surface. Only the re-export path is stable.

pub(crate) mod adaptive_runtime;
#[cfg(feature = "wasm")]
pub(crate) mod adaptive_wasm_executor;
pub(crate) mod archive;
mod backend;
pub(crate) mod handler;
pub(crate) mod handler_package;
pub(crate) mod package;
#[doc(hidden)]
pub mod preview_fs;
pub(crate) mod preview_pack;
pub(crate) mod server;
pub(crate) mod stateful;
#[cfg(feature = "wasm")]
pub(crate) mod stateful_wasm;

pub use adaptive_runtime::{
    AdaptiveCandidateV1, AdaptiveError, AdaptiveLearnerExecutorV1, AdaptiveMethodV1,
    AdaptiveOutcomeV1, AdaptiveReplyV1, AdaptiveRuntimeConfigV1, AdaptiveRuntimeEngineV1,
    AdaptiveRuntimeSnapshotV1, AdaptiveScopeV1, AdaptiveViewV1, AdminRecordV1, AssetProvenanceV1,
    CancelReceiptV1, CandidateAssetV1, DecisionPolicyDiagnosticsV1, DecisionReceiptV1,
    DecisionRiskV1, EvidenceStateV1, FeedbackReceiptV1, NativeAdaptiveLearnerExecutorV1,
    QueryObservationV1, QueryReceiptV1, adaptive_decide_request_id, routing_feature_schema_v4,
    routing_heuristic_v4, validate_v4_features,
};
#[cfg(feature = "wasm")]
pub use adaptive_wasm_executor::WasmAdaptiveLearnerExecutorV1;
pub use archive::{
    ArchiveError, ReleaseIndexError, TrustStore, canonical_json, sign_release_index,
    sign_release_index_with_generation, trust_metadata_digest, verify_release_index,
    verify_release_index_with_trust_metadata,
};
pub use handler::builtin::{LINEAR_REGRESSION_CAPABILITY, LinearRegressionInvokeHandler};
#[cfg(feature = "wasm")]
pub use handler::wasm::WasmInvokeHandler;
#[cfg(feature = "wasm")]
pub use handler::wasm::{
    CONFIGURE_FUEL, EPOCH_DEADLINE, EPOCH_TICK_INTERVAL, INVOKE_FUEL, MAX_IO_BYTES,
    MAX_MEMORY_BYTES, MAX_TABLE_ELEMENTS,
};
pub use handler::{HandlerIdentity, HandlerLoadError, effective_capabilities};
pub use handler_package::{
    HandlerPackError, HandlerPackInspection, LoadedHandlerPack, build_signed_handler_pack,
    load_handler_pack,
};
pub use package::{
    LoadedModelPack, ModelPackError, ModelPackInspection, build_signed_model_pack, load_model_pack,
};
pub use preview_pack::{
    LoadedPreviewHandlerPackV1, LoadedPreviewModelPackV1, PREVIEW_ADAPTIVE_CAPABILITY_V1,
    PreviewHandlerManifestV1, PreviewModelManifestV1, PreviewPackErrorV1,
    build_signed_preview_handler_pack_v1, build_signed_preview_model_pack_v1,
    load_preview_handler_pack_v1, load_preview_model_pack_v1,
};
pub use server::{
    EngineResponse, HostLogSink, InvokeError, InvokeErrorKind, InvokeHandler, MAX_DETAIL_BYTES,
    RuntimeEngine, StderrLogSink,
};
pub use stateful::{
    DecisionLedgerEntryV3, PartitionRuntimeSnapshotV3, PartitionScopeV3, RuntimeDiagnosticsV1,
    RuntimeHealthStatusV1, RuntimeResourceUsageV1, StatefulHandlerErrorKindV2,
    StatefulHandlerErrorV2, StatefulHandlerMetadataV2, StatefulHandlerResultV2, StatefulHandlerV2,
    StatefulRuntimeConfigV3, StatefulRuntimeEngineV3, StatefulRuntimeSnapshotV3,
    StatefulStateMigratorV1, StatefulStateSnapshotV2,
};
#[cfg(feature = "wasm")]
pub use stateful_wasm::{
    STATEFUL_CONFIGURE_FUEL, STATEFUL_EPOCH_DEADLINE, STATEFUL_EPOCH_TICK_INTERVAL,
    STATEFUL_HANDLE_FUEL, WasmStatefulHandlerV2,
};
