//! ONNX Runtime. No other module names it.

use crate::tensors::{Port, Tensors};
use ort::environment::Environment;
use ort::inputs;
use ort::logging::LogLevel;
use ort::session::Session;
use ort::session::builder::AutoDevicePolicy;

use ort::value::{Outlet, TensorElementType, TensorRef, ValueType};
use rinchess_rl::encode::CONTEXT_SIZE;
use std::num::NonZeroUsize;
use std::sync::OnceLock;

/// Where an agent is evaluated.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Device {
    /// The processor.
    #[default]
    Cpu,
    /// The NVIDIA GPU with this number. **Never tested on one.**
    #[cfg(feature = "cuda")]
    Cuda(i32),
}

/// A process can only have one environment, which all sessions share.
static ENVIRONMENT: OnceLock<Result<Environment, String>> = OnceLock::new();

fn environment() -> Result<&'static Environment, String> {
    let found = ENVIRONMENT.get_or_init(|| {
        let environment = ort::init().with_telemetry(false).build();
        environment
            // Its warnings are hints about its own optimizations.
            .inspect(|environment| environment.set_log_level(LogLevel::Error))
            .map_err(|error| error.to_string())
    });
    found.as_ref().map_err(Clone::clone)
}

/// A file that is ready to be evaluated.
pub(crate) struct Runtime {
    session: Session,
}

impl Runtime {
    pub(crate) fn open(data: &[u8], threads: NonZeroUsize, device: Device) -> Result<Self, String> {
        let environment = environment()?;
        let session = session(environment, data, threads, device);
        let session = session.map_err(|error| error.to_string())?;
        Ok(Self { session })
    }

    pub(crate) fn metadata(&self, key: &str) -> ort::Result<Option<String>> {
        Ok(self.session.metadata()?.custom(key))
    }

    pub(crate) fn inputs(&self) -> Vec<Port> {
        self.session.inputs().iter().map(port).collect()
    }

    pub(crate) fn outputs(&self) -> Vec<Port> {
        self.session.outputs().iter().map(port).collect()
    }

    /// Returns the values of all boards and actions, and the chosen actions.
    pub(crate) fn run(&mut self, tensors: &Tensors) -> ort::Result<(Vec<f32>, Vec<i64>)> {
        let Tensors {
            batch,
            relations,
            piece_index,
        } = tensors;
        let (boards, history, actions) = (batch.slots, batch.history, batch.actions);
        let bytes = |data| TensorRef::from_array_view(([boards, actions], data));
        let found = self.session.run(inputs![
            "pieces" => TensorRef::from_array_view(([boards, 64], &*batch.pieces))?,
            "history_pieces" =>
                TensorRef::from_array_view(([boards, history, 64], &*batch.history_pieces))?,
            "history_valid" =>
                TensorRef::from_array_view(([boards, history], &*batch.history_valid))?,
            "context" => TensorRef::from_array_view(([boards, CONTEXT_SIZE], &*batch.context))?,
            "from_square" => bytes(&*batch.from_square)?,
            "to_square" => bytes(&*batch.to_square)?,
            "promotion" => bytes(&*batch.promotion)?,
            "action_kind" => bytes(&*batch.action_kind)?,
            "claim_rule" => bytes(&*batch.claim_rule)?,
            "legal_mask" => TensorRef::from_array_view(([boards, actions], &*batch.legal_mask))?,
            "attacks" => TensorRef::from_array_view(([boards, 64, 64], &*relations.attacks))?,
            "between" => TensorRef::from_array_view(([boards, 64, 64], &*relations.between))?,
            "piece_index" => TensorRef::from_array_view(([piece_index.len()], &**piece_index))?,
        ])?;
        let (_, values) = found["q"].try_extract_tensor::<f32>()?;
        let (_, chosen) = found["action"].try_extract_tensor::<i64>()?;
        Ok((values.to_vec(), chosen.to_vec()))
    }
}

fn session(
    environment: &Environment,
    data: &[u8],
    threads: NonZeroUsize,
    device: Device,
) -> ort::Result<Session> {
    let builder = Session::builder(environment)?
        .with_log_level(LogLevel::Error)?
        .with_intra_threads(threads.get())?;
    let mut builder = match device {
        // Without this it chooses CoreML on a Mac, which is much slower here. To
        // name the processor as the only provider does not prevent that.
        Device::Cpu => builder.with_auto_device(AutoDevicePolicy::PreferCPU)?,
        #[cfg(feature = "cuda")]
        Device::Cuda(number) => {
            let cuda = ort::ep::CUDA::default().with_device_id(number).build();
            builder.with_execution_providers([cuda.error_on_failure()])?
        }
    };
    builder.commit_from_memory(data)
}

fn port(outlet: &Outlet) -> Port {
    let (kind, sizes) = match outlet.dtype() {
        ValueType::Tensor { ty, shape, .. } => {
            let kind = match ty {
                TensorElementType::Uint8 => "uint8",
                TensorElementType::Bool => "bool",
                TensorElementType::Int32 => "int32",
                TensorElementType::Int64 => "int64",
                TensorElementType::Float32 => "float32",
                _ => "another type",
            };
            (kind, shape.to_vec())
        }
        _ => ("no tensor", Vec::new()),
    };
    Port {
        name: outlet.name().to_owned(),
        kind: kind.to_owned(),
        sizes,
    }
}
