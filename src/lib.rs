//! Node agent: pod sync loop, node lease renewal.

pub mod backoff;
pub mod cert;
pub mod cert_files;
pub mod conditions;
pub mod dedupe_store;
pub mod lease;
pub mod logseg;
pub mod migration;
pub mod net;
pub mod probe;
pub mod sync;

pub use backoff::{plan_with_backoff, BackoffConfig, RestartTracker};
// Leaf CSR request/renew planners: when each Pod (or Service endpoint
// pair) needs a certificate requested or renewed, with failure backoff
// (see `cert` module docs).
pub use cert::{
    CertInput, CertPlannerConfig, LeafValidity, PodCertConfig, PodCertInput, PodCertPlanner,
    PodKey, ServiceCertConfig, ServiceCertInput, ServiceCertPlanner, ServiceKey,
};
// Atomic owner-only file delivery of Pod and Service leaf pairs
// (see `cert_files` module docs).
pub use cert_files::{
    pod_cert_dir, remove_pod_leaf, remove_service_leaf, service_cert_dir, write_pod_leaf,
    write_service_leaf, CertFilesError, CERT_FILE_NAME, KEY_FILE_NAME, SERVICES_DIR_NAME,
};
pub use conditions::{
    parse_meminfo, Condition, ConditionConfig, ConditionMonitor, ConditionPublisher, DiskSample,
    DiskSignal, HostSampler, MemorySample, MemorySignal, NodeConditions, Observation,
    ProcHostSampler, CONDITIONS_PUBLISH_INTERVAL_MS,
};
pub use dedupe_store::{DedupeSnapshotStore, DedupeStoreError};
pub use lease::LeaseRenewer;
pub use logseg::{Caps, LogError, LogRecord, PodLogs, SegmentWriter, Stream};
pub use migration::{
    Action, ActionKind, DedupeSnapshotError, Disposition, Event, EventKind, LeaseProof,
    MigrationCommand, MigrationExecutor, MigrationStep, Outcome, Report, StepKind,
    MAX_COMPLETED_DEDUPE_ENTRIES, MAX_DEDUPE_SNAPSHOT_BYTES,
};
pub use net::PodNetwork;
pub use probe::{
    ExecExecutor, ExecProbeRunner, NetProbeRunner, ProbeConfig, ProbeOutcome, ProbeResult,
    ProbeRunner, ProbeTracker,
};
pub use sync::{
    apply, plan, plan_fenced, ContainerKey, ContainerRuntime, ContainerState, ContainerStats,
    NatEgress, Op, RunningContainer, RuntimeError, Wanted,
};
