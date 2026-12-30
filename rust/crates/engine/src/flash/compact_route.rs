//! Compact expert operators and the device ownership of their two pools.
use std::sync::Arc;

use crate::error::EngineError;
use euhedral_inference_cuda::launch::flash_kernels::Qwen4Kernel;
use euhedral_inference_cuda::shapes::KernelArguments;
use euhedral_inference_cuda::{CudaError, DeviceBuffer, DevicePtr, KernelOps};
use euhedral_memory::Claim;

pub(super) const MAX_PREFILL_ROWS: u32 = 6912;

const CELLS: u64 = 10_240;
const TABLE_LENGTHS: u64 = 163_840;
const SCALE_BYTES: u64 = 8 * 196608;
pub(super) const PROOF_OFFSET: u64 = 1 << 19;
const VIEW_OFFSET: u64 = PROOF_OFFSET + CELLS * 24;
const RESOLVED_OFFSET: u64 = VIEW_OFFSET + 256 * 40;
const STATUS_OFFSET: u64 = RESOLVED_OFFSET + 8 * 48;

#[derive(Clone, Copy)]
pub(super) struct PrefillRoute {
    pub tiles: DevicePtr,
    pub pairs: DevicePtr,
    pub packed: DevicePtr,
    pub scratch: DevicePtr,
    pub output: DevicePtr,
    pub terminal: DevicePtr,
    pub layer: u32,
    pub rows: u32,
    pub pair_count: u32,
    pub gate: u32,
    pub down: u32,
}

pub(super) struct DecodeRoute {
    pub layer: u32,
    pub ids: DevicePtr,
    pub weights: DevicePtr,
    pub desc: DevicePtr,
    pub terminal: DevicePtr,
}

type Result<T> = std::result::Result<T, EngineError>;
#[derive(Debug)]
pub(super) struct Bank {
    body: DeviceBuffer,
    control: DeviceBuffer,
    scales: DeviceBuffer,
    route: DeviceBuffer,
    pool_bytes: [u64; 2],
    _bank_claim: Claim,
    _aux_claim: Claim,
}

impl Bank {
    pub(super) fn bind(
        body: DeviceBuffer,
        pool_bytes: [u64; 2],
        control: DeviceBuffer,
        scales: DeviceBuffer,
        route: DeviceBuffer,
        bank: Claim,
        aux: Claim,
    ) -> Result<Self> {
        Ok(Self {
            body,
            control,
            scales,
            route,
            pool_bytes,
            _bank_claim: bank,
            _aux_claim: aux,
        })
    }

    pub(super) fn bytes(&self) -> u64 {
        (self.body.bytes() + self.control.bytes() + self.scales.bytes() + self.route.bytes()) as u64
    }

    pub(super) fn bank_view(&self) -> super::static_bank::BankView {
        super::static_bank::BankView {
            table: self.route.ptr(),
            arena: 0,
        }
    }

    fn control(&self, offset: u64) -> u64 {
        self.control.addr() + offset
    }
    fn scales(&self) -> u64 {
        self.scales.addr()
    }
    fn views(&self) -> u64 {
        self.control(VIEW_OFFSET)
    }
    fn status(&self) -> u64 {
        self.control(STATUS_OFFSET)
    }

    pub(super) fn wave(
        &self,
        kernels: &mut dyn KernelOps,
        r: PrefillRoute,
        wave: super::moe::compact_waves::Wave,
        first: bool,
    ) -> std::result::Result<(), CudaError> {
        let mma = r.tiles.offset(16 * u64::from(wave.mma.0)).get();
        let scalar = r.tiles.offset(16 * u64::from(wave.scalar.0)).get();
        let resolved = self.control(RESOLVED_OFFSET);
        let bind = KernelArguments::new()
            .int64(self.control(0))
            .int64(self.control(TABLE_LENGTHS))
            .int64(self.control(PROOF_OFFSET))
            .int64(self.body.addr())
            .int64(self.pool_bytes[0])
            .int64(self.pool_bytes[0])
            .int64(self.body.addr() + self.pool_bytes[0])
            .int64(self.pool_bytes[1])
            .int64(self.scales())
            .int64(SCALE_BYTES)
            .int64(wave.keys)
            .int32(wave.count)
            .int64(mma)
            .int32(wave.mma.1)
            .int64(scalar)
            .int32(wave.scalar.1)
            .int32(r.pair_count)
            .int32(u32::from(first))
            .int64(resolved)
            .int64(self.views())
            .int64(self.status())
            .int64(r.terminal.get())
            .int32(r.layer);
        self.launch(kernels, Qwen4Kernel::CompactPrefillBind, [1, 1, 1], 32, bind)?;
        let unpack = KernelArguments::new();
        unpack
            .int64(resolved)
            .int32(wave.count)
            .int64(self.status())
            .int64(self.status() + 4);
        for blocks in [128, 64] {
            self.launch(
                kernels,
                Qwen4Kernel::CompactPrefillRestore,
                [blocks, wave.count, 1],
                128,
                unpack,
            )?;
        }
        let seal = KernelArguments::new().int64(self.status()).int64(r.terminal.get());
        self.launch(kernels, Qwen4Kernel::CompactPrefillFinish, [1, 1, 1], 1, seal)?;
        let ranges = [(mma, wave.mma.1, 32, 1), (scalar, wave.scalar.1, 4, 8)];
        for (index, (tiles, count, width, depth)) in ranges.into_iter().enumerate() {
            if count == 0 {
                continue;
            }
            let gate = KernelArguments::new()
                .int64(r.packed.get())
                .int64(r.scratch.get())
                .int64(self.views())
                .int64(tiles)
                .int64(r.output.get())
                .int64(r.pairs.get())
                .int32(r.rows)
                .int32(r.gate)
                .int64(self.status());
            self.launch(
                kernels,
                [
                    Qwen4Kernel::CompactPrefillGateMma,
                    Qwen4Kernel::CompactPrefillGateScalar,
                ][index],
                [512 / width, count, depth],
                128,
                gate,
            )?;
        }
        for (tiles, count, _, _) in ranges {
            if count == 0 {
                continue;
            }
            let pack = KernelArguments::new()
                .int64(r.scratch.get())
                .int64(tiles)
                .int32(r.down)
                .int64(self.status());
            self.launch(kernels, Qwen4Kernel::BankPackDown, [16, count, 1], 128, pack)?;
        }
        for (index, (tiles, count, width, depth)) in ranges.into_iter().enumerate() {
            if count == 0 {
                continue;
            }
            let down = KernelArguments::new()
                .int64(r.packed.get())
                .int64(r.scratch.get())
                .int64(self.views())
                .int64(tiles)
                .int64(r.output.get())
                .int64(r.pairs.get())
                .int32(r.rows)
                .int32(r.down)
                .int64(self.status());
            self.launch(
                kernels,
                [
                    Qwen4Kernel::CompactPrefillDownMma,
                    Qwen4Kernel::CompactPrefillDownScalar,
                ][index],
                [2048 / width, count, depth],
                128,
                down,
            )?;
        }
        Ok(())
    }

    pub(super) fn guard_output(
        &self,
        kernels: &mut dyn KernelOps,
        r: PrefillRoute,
    ) -> std::result::Result<(), CudaError> {
        let args = KernelArguments::new()
            .int64(r.output.get())
            .int64(r.terminal.get())
            .int32(r.pair_count);
        self.launch(
            kernels,
            Qwen4Kernel::CompactPrefillGuard,
            [(r.pair_count * 2048).div_ceil(256), 1, 1],
            256,
            args,
        )
    }

    pub(super) fn prepare(
        &self,
        kernels: &mut dyn KernelOps,
        route: DecodeRoute,
    ) -> std::result::Result<(), CudaError> {
        let bind = KernelArguments::new()
            .int64(self.control(0))
            .int64(self.control(TABLE_LENGTHS))
            .int64(self.control(PROOF_OFFSET))
            .int64(self.body.addr())
            .int64(self.pool_bytes[0])
            .int64(self.pool_bytes[0])
            .int64(self.body.addr() + self.pool_bytes[0])
            .int64(self.pool_bytes[1])
            .int64(self.scales())
            .int64(SCALE_BYTES)
            .int64(route.ids.get())
            .int64(route.weights.get())
            .int64(route.desc.get())
            .int64(self.views())
            .int64(self.status())
            .int64(route.terminal.get())
            .int32(route.layer);
        self.launch(kernels, Qwen4Kernel::CompactDecodeBind, [1, 1, 1], 32, bind)?;
        for blocks in [128, 64] {
            let args = KernelArguments::new()
                .int64(self.views())
                .int64(self.scales())
                .int64(self.status());
            self.launch(kernels, Qwen4Kernel::CompactDecodeRestore, [blocks, 8, 1], 128, args)?;
        }
        let args = KernelArguments::new().int64(self.status()).int64(route.terminal.get());
        self.launch(kernels, Qwen4Kernel::CompactDecodeFinish, [1, 1, 1], 32, args)
    }

    pub(super) fn project(
        &self,
        kernels: &mut dyn KernelOps,
        gate: bool,
        packed: DevicePtr,
        out: DevicePtr,
        scale: u32,
    ) -> std::result::Result<(), CudaError> {
        let args = KernelArguments::new()
            .int64(packed.get())
            .int64(out.get())
            .int32(scale)
            .int64(self.views())
            .int64(self.status());
        let (kernel, blocks) = if gate {
            (Qwen4Kernel::CompactDecodeGate, 128)
        } else {
            (Qwen4Kernel::CompactDecodeDown, 512)
        };
        self.launch(kernels, kernel, [blocks, 8, 1], 128, args)
    }

    fn launch(
        &self,
        kernels: &mut dyn KernelOps,
        kernel: Qwen4Kernel,
        grid: [u32; 3],
        block: u32,
        args: KernelArguments,
    ) -> std::result::Result<(), CudaError> {
        kernel.launch(grid, [block, 1, 1], args).queue(kernels)
    }
}

pub(super) struct RefuseFetch;

impl super::moe::source::ExpertSource for RefuseFetch {
    fn fetch(
        &self,
        _: crate::residency::experts::ExpertId,
        _: bool,
        _: Arc<std::sync::atomic::AtomicBool>,
        _: super::moe::source::Arrival,
    ) -> std::result::Result<(), String> {
        Err("compact serving does not own a native expert source".into())
    }
}
