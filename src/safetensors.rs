#![allow(dead_code)]

use crate::cuda_mem::{CudaEvent, DType, GpuBuf, PinnedBuf};
use crate::ffi;
use crate::json::{self, JsonValue};
use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::File;
use std::io::Read;
use std::os::windows::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

/// Metadata for a single tensor in a safetensors file.
#[derive(Debug, Clone)]
pub struct TensorMeta {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub file_offset: u64, // absolute offset from start of file
    pub nbytes: usize,
}

/// Parsed safetensors header (no tensor data loaded yet).
pub struct SafetensorsFile {
    pub path: PathBuf,
    pub data_base: u64,
    pub metadata: HashMap<String, String>,
    pub tensors: HashMap<String, TensorMeta>,
    pub ordered_names: Vec<String>,
}

impl SafetensorsFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let path = path.as_ref().to_path_buf();
        let mut f = File::open(&path).map_err(|e| format!("open {}: {}", path.display(), e))?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)
            .map_err(|e| format!("read header len {}: {}", path.display(), e))?;
        let header_len = u64::from_le_bytes(len_buf) as usize;
        let mut header_bytes = vec![0u8; header_len];
        f.read_exact(&mut header_bytes)
            .map_err(|e| format!("read header {}: {}", path.display(), e))?;
        let header_str =
            std::str::from_utf8(&header_bytes).map_err(|e| format!("utf8 header: {}", e))?;
        let root = json::parse_json(header_str)?;
        let obj = root
            .as_object()
            .ok_or_else(|| "safetensors header is not an object".to_string())?;

        let data_base = 8u64 + header_len as u64;
        let mut metadata = HashMap::new();
        let mut tensors = HashMap::new();

        for (k, v) in obj {
            if k == "__metadata__" {
                if let Some(m) = v.as_object() {
                    for (mk, mv) in m {
                        if let Some(s) = mv.as_str() {
                            metadata.insert(mk.clone(), s.to_string());
                        }
                    }
                }
                continue;
            }
            let dtype_s = v
                .get("dtype")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| format!("missing dtype for {}", k))?;
            let dtype = DType::from_safetensors(dtype_s)?;
            let shape_arr = v
                .get("shape")
                .and_then(JsonValue::as_array)
                .ok_or_else(|| format!("missing shape for {}", k))?;
            let mut shape = Vec::with_capacity(shape_arr.len());
            for dim in shape_arr {
                shape.push(dim.as_u64().ok_or("bad shape dim")? as usize);
            }
            let offs = v
                .get("data_offsets")
                .and_then(JsonValue::as_array)
                .ok_or_else(|| format!("missing data_offsets for {}", k))?;
            if offs.len() != 2 {
                return Err(format!("invalid data_offsets for {}", k));
            }
            let start = offs[0].as_u64().ok_or("bad offset start")?;
            let end = offs[1].as_u64().ok_or("bad offset end")?;
            tensors.insert(
                k.clone(),
                TensorMeta {
                    name: k.clone(),
                    dtype,
                    shape,
                    file_offset: data_base + start,
                    nbytes: (end - start) as usize,
                },
            );
        }

        // Sort tensors by file_offset so sequential/ring-buffered reads stay contiguous
        let mut ordered_names: Vec<String> = tensors.keys().cloned().collect();
        ordered_names.sort_by_key(|name| tensors[name].file_offset);

        Ok(Self {
            path,
            data_base,
            metadata,
            tensors,
            ordered_names,
        })
    }

    pub fn read_tensor_host(&self, name: &str) -> Result<Vec<u8>, String> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor '{}' not found", name))?;
        let f = File::open(&self.path).map_err(|e| e.to_string())?;
        let mut buf = vec![0u8; meta.nbytes];
        read_exact_at(&f, meta.file_offset, &mut buf)?;
        Ok(buf)
    }

    pub fn total_data_bytes(&self) -> usize {
        self.tensors.values().map(|t| t.nbytes).sum()
    }
}

fn read_exact_at(file: &File, mut offset: u64, mut dst: &mut [u8]) -> Result<(), String> {
    while !dst.is_empty() {
        let n = file
            .seek_read(dst, offset)
            .map_err(|e| format!("seek_read at {}: {}", offset, e))?;
        if n == 0 {
            return Err(format!("unexpected EOF at offset {}", offset));
        }
        offset += n as u64;
        dst = &mut dst[n..];
    }
    Ok(())
}

/// Read a contiguous byte range from `path` in parallel using `num_threads` independent Windows file handles.
/// Opening one handle per thread avoids Windows kernel file-object lock contention (2-3x faster on NVMe).
pub fn parallel_read_range(
    path: &Path,
    file_offset: u64,
    dst: &mut [u8],
    num_threads: usize,
) -> Result<(), String> {
    let total = dst.len();
    if total == 0 {
        return Ok(());
    }
    let threads = num_threads.max(1).min((total / (4 * 1024 * 1024)).max(1));
    if threads == 1 {
        let f = File::open(path).map_err(|e| format!("open {}: {}", path.display(), e))?;
        return read_exact_at(&f, file_offset, dst);
    }

    // Align chunk boundaries to 64 KiB for optimal NVMe / OS page cache alignment
    let align = 64 * 1024usize;
    let raw_chunk = (total + threads - 1) / threads;
    let chunk_size = ((raw_chunk + align - 1) / align) * align;

    let mut slices: Vec<(u64, &mut [u8])> = Vec::with_capacity(threads);
    let mut rem = dst;
    let mut cur_off = file_offset;
    while !rem.is_empty() {
        let take = rem.len().min(chunk_size);
        let (head, tail) = rem.split_at_mut(take);
        slices.push((cur_off, head));
        cur_off += take as u64;
        rem = tail;
    }

    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(slices.len());
        for (off, slice) in slices {
            let p = path;
            handles.push(scope.spawn(move || -> Result<(), String> {
                // Independent file handle per thread!
                let f = File::open(p).map_err(|e| format!("open {}: {}", p.display(), e))?;
                read_exact_at(&f, off, slice)
            }));
        }
        for h in handles {
            h.join().map_err(|_| "reader thread panicked".to_string())??;
        }
        Ok(())
    })
}

/// Reusable 4-slot pinned host memory ring buffer for overlapped NVMe -> Pinned -> VRAM streaming.
/// Default slot size matches the RTX 5090 reference design: 4 x 2 GiB (or smaller when requested).
pub struct PinnedRingLoader {
    slots: Vec<PinnedBuf>,
    events: Vec<CudaEvent>,
    pub slot_bytes: usize,
    pub num_threads: usize,
}

impl PinnedRingLoader {
    pub fn new(num_slots: usize, slot_bytes: usize, num_threads: usize) -> Self {
        let mut slots = Vec::with_capacity(num_slots);
        let mut events = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            slots.push(PinnedBuf::alloc(slot_bytes));
            events.push(CudaEvent::new());
        }
        Self {
            slots,
            events,
            slot_bytes,
            num_threads,
        }
    }

    /// Default RTX 5090 configuration: 4 slots x 2 GiB pinned, 8 parallel file-handle threads.
    pub fn new_rtx5090_default() -> Self {
        Self::new(4, 2 * 1024 * 1024 * 1024, 8)
    }

    /// Compact ring for smaller models (e.g. VAE / LoRA): 4 slots x 512 MiB pinned, 8 threads.
    pub fn new_compact() -> Self {
        Self::new(4, 512 * 1024 * 1024, 8)
    }

    /// Streams all selected tensors from a safetensors file directly into a single contiguous GPU arena.
    /// Returns the allocated `GpuBuf` arena and a map from tensor name -> (byte_offset, TensorMeta).
    /// Tensors are 256-byte aligned in the GPU arena for optimal TMA / CUTLASS / vectorized access.
    pub fn load_safetensors_to_gpu<F>(
        &mut self,
        st: &SafetensorsFile,
        transfer_stream: *mut c_void,
        mut filter: F,
    ) -> Result<GpuWeightArena, String>
    where
        F: FnMut(&str, &TensorMeta) -> bool,
    {
        const ALIGN: usize = 256;
        let align_up = |x: usize| (x + ALIGN - 1) & !(ALIGN - 1);

        // 1. Collect matching tensors in file-offset order & plan GPU arena offsets
        let mut selected: Vec<&TensorMeta> = Vec::new();
        let mut gpu_offsets: Vec<usize> = Vec::new();
        let mut total_gpu_bytes: usize = 0;

        for name in &st.ordered_names {
            let meta = &st.tensors[name];
            if filter(name, meta) {
                selected.push(meta);
                gpu_offsets.push(total_gpu_bytes);
                total_gpu_bytes = align_up(total_gpu_bytes + meta.nbytes);
            }
        }

        let arena = GpuBuf::alloc(total_gpu_bytes);
        let num_slots = self.slots.len();
        let mut slot_in_flight = vec![false; num_slots];
        let mut slot_idx = 0usize;

        // 2. Group contiguous file spans up to `slot_bytes` and stream via 8-thread read + async H2D
        let mut i = 0usize;
        while i < selected.len() {
            // Wait if this ring slot's previous H2D DMA is still running
            if slot_in_flight[slot_idx] {
                self.events[slot_idx].sync();
                slot_in_flight[slot_idx] = false;
            }

            let first = selected[i];
            // Handle single tensor larger than slot_bytes (rare, e.g. > 2 GiB) in chunks
            if first.nbytes > self.slot_bytes {
                let mut copied = 0usize;
                while copied < first.nbytes {
                    if slot_in_flight[slot_idx] {
                        self.events[slot_idx].sync();
                        slot_in_flight[slot_idx] = false;
                    }
                    let chunk = (first.nbytes - copied).min(self.slot_bytes);
                    let buf_slice = &mut self.slots[slot_idx].as_mut_slice()[..chunk];
                    parallel_read_range(
                        &st.path,
                        first.file_offset + copied as u64,
                        buf_slice,
                        self.num_threads,
                    )?;
                    ffi::cuda_check(
                        unsafe {
                            ffi::h3_cuda_memcpy_h2d_async(
                                arena.offset_ptr(gpu_offsets[i] + copied),
                                self.slots[slot_idx].ptr as *const c_void,
                                chunk,
                                transfer_stream,
                            )
                        },
                        "ring h2d large",
                    );
                    self.events[slot_idx].record(transfer_stream);
                    slot_in_flight[slot_idx] = true;
                    slot_idx = (slot_idx + 1) % num_slots;
                    copied += chunk;
                }
                i += 1;
                continue;
            }

            // Batch multiple contiguous tensors into a single large parallel NVMe read!
            let span_start = first.file_offset;
            let mut span_end = first.file_offset + first.nbytes as u64;
            let batch_start = i;
            let mut j = i + 1;
            while j < selected.len() {
                let next = selected[j];
                let next_end = next.file_offset + next.nbytes as u64;
                // Merge if contiguous (or tiny gap <= 64 KiB) and fits in one ring slot
                if next.file_offset >= span_end
                    && next.file_offset - span_end <= 64 * 1024
                    && (next_end - span_start) as usize <= self.slot_bytes
                {
                    span_end = next_end;
                    j += 1;
                } else {
                    break;
                }
            }

            let span_len = (span_end - span_start) as usize;
            let dst_slice = &mut self.slots[slot_idx].as_mut_slice()[..span_len];
            parallel_read_range(&st.path, span_start, dst_slice, self.num_threads)?;

            // Dispatch async H2D copies for each tensor in this batch
            // (If tensors are packed identically, issue per-tensor async copies—all queued on transfer_stream!)
            let slot_base_ptr = self.slots[slot_idx].ptr;
            for k in batch_start..j {
                let t = selected[k];
                let rel = (t.file_offset - span_start) as usize;
                ffi::cuda_check(
                    unsafe {
                        ffi::h3_cuda_memcpy_h2d_async(
                            arena.offset_ptr(gpu_offsets[k]),
                            slot_base_ptr.add(rel) as *const c_void,
                            t.nbytes,
                            transfer_stream,
                        )
                    },
                    "ring h2d batch",
                );
            }
            self.events[slot_idx].record(transfer_stream);
            slot_in_flight[slot_idx] = true;
            slot_idx = (slot_idx + 1) % num_slots;
            i = j;
        }

        // Wait for all in-flight H2D transfers to finish before returning
        for s in 0..num_slots {
            if slot_in_flight[s] {
                self.events[s].sync();
            }
        }

        let mut entries = HashMap::with_capacity(selected.len());
        for (idx, meta) in selected.into_iter().enumerate() {
            entries.insert(
                meta.name.clone(),
                GpuTensorView {
                    offset: gpu_offsets[idx],
                    dtype: meta.dtype,
                    shape: meta.shape.clone(),
                    nbytes: meta.nbytes,
                },
            );
        }

        Ok(GpuWeightArena {
            buf: arena,
            tensors: entries,
        })
    }

    /// Stream an already-preloaded HostRamModel directly into VRAM via pinned ring (zero disk I/O!).
    pub fn load_host_ram_to_gpu<F>(
        &mut self,
        host: &HostRamModel,
        transfer_stream: *mut c_void,
        mut filter: F,
    ) -> Result<GpuWeightArena, String>
    where
        F: FnMut(&str, &TensorMeta) -> bool,
    {
        let mut selected: Vec<&TensorMeta> = host
            .st
            .tensors
            .values()
            .filter(|t| filter(&t.name, t))
            .collect();
        selected.sort_by_key(|t| t.file_offset);

        let mut total_gpu_bytes = 0usize;
        let mut gpu_offsets = Vec::with_capacity(selected.len());
        let mut entries = HashMap::with_capacity(selected.len());
        for t in &selected {
            total_gpu_bytes = (total_gpu_bytes + 255) & !255;
            gpu_offsets.push(total_gpu_bytes);
            entries.insert(
                t.name.clone(),
                GpuTensorView {
                    offset: total_gpu_bytes,
                    nbytes: t.nbytes,
                    shape: t.shape.clone(),
                    dtype: t.dtype,
                },
            );
            total_gpu_bytes += t.nbytes;
        }
        let arena = GpuBuf::alloc(total_gpu_bytes);
        let num_slots = self.slots.len();
        let mut slot_in_flight = vec![false; num_slots];
        let mut slot_idx = 0usize;

        let mut i = 0usize;
        while i < selected.len() {
            let first = selected[i];
            if slot_in_flight[slot_idx] {
                self.events[slot_idx].sync();
                slot_in_flight[slot_idx] = false;
            }
            if first.nbytes > self.slot_bytes {
                let mut copied = 0usize;
                while copied < first.nbytes {
                    if slot_in_flight[slot_idx] {
                        self.events[slot_idx].sync();
                        slot_in_flight[slot_idx] = false;
                    }
                    let chunk = (first.nbytes - copied).min(self.slot_bytes);
                    let ram_off = (first.file_offset - host.data_start_offset) as usize + copied;
                    self.slots[slot_idx].as_mut_slice()[..chunk]
                        .copy_from_slice(&host.raw_data[ram_off..ram_off + chunk]);
                    ffi::cuda_check(
                        unsafe {
                            ffi::h3_cuda_memcpy_h2d_async(
                                arena.offset_ptr(gpu_offsets[i] + copied),
                                self.slots[slot_idx].ptr as *const c_void,
                                chunk,
                                transfer_stream,
                            )
                        },
                        "ring ram->gpu large",
                    );
                    self.events[slot_idx].record(transfer_stream);
                    slot_in_flight[slot_idx] = true;
                    slot_idx = (slot_idx + 1) % num_slots;
                    copied += chunk;
                }
                i += 1;
                continue;
            }

            let span_start = first.file_offset;
            let mut span_end = first.file_offset + first.nbytes as u64;
            let batch_start = i;
            let mut j = i + 1;
            while j < selected.len() {
                let next = selected[j];
                let next_end = next.file_offset + next.nbytes as u64;
                if next.file_offset >= span_end
                    && next.file_offset - span_end <= 64 * 1024
                    && (next_end - span_start) as usize <= self.slot_bytes
                {
                    span_end = next_end;
                    j += 1;
                } else {
                    break;
                }
            }

            let span_len = (span_end - span_start) as usize;
            let ram_off = (span_start - host.data_start_offset) as usize;
            self.slots[slot_idx].as_mut_slice()[..span_len]
                .copy_from_slice(&host.raw_data[ram_off..ram_off + span_len]);

            let slot_base_ptr = self.slots[slot_idx].ptr;
            for k in batch_start..j {
                let t = selected[k];
                let rel = (t.file_offset - span_start) as usize;
                ffi::cuda_check(
                    unsafe {
                        ffi::h3_cuda_memcpy_h2d_async(
                            arena.offset_ptr(gpu_offsets[k]),
                            slot_base_ptr.add(rel) as *const c_void,
                            t.nbytes,
                            transfer_stream,
                        )
                    },
                    "ring ram->gpu batch",
                );
            }
            self.events[slot_idx].record(transfer_stream);
            slot_in_flight[slot_idx] = true;
            slot_idx = (slot_idx + 1) % num_slots;
            i = j;
        }
        for s in 0..num_slots {
            if slot_in_flight[s] {
                self.events[s].sync();
            }
        }
        Ok(GpuWeightArena {
            buf: arena,
            tensors: entries,
        })
    }
}

#[derive(Debug, Clone)]
pub struct GpuTensorView {
    pub offset: usize,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub nbytes: usize,
}

pub struct GpuWeightArena {
    pub buf: GpuBuf,
    pub tensors: HashMap<String, GpuTensorView>,
}

impl GpuWeightArena {
    pub fn ptr(&self, name: &str) -> *mut c_void {
        let v = self
            .tensors
            .get(name)
            .unwrap_or_else(|| panic!("GPU tensor '{}' not found in arena", name));
        self.buf.offset_ptr(v.offset)
    }

    pub fn try_ptr(&self, name: &str) -> Option<*mut c_void> {
        self.tensors.get(name).map(|v| self.buf.offset_ptr(v.offset))
    }

    pub fn view(&self, name: &str) -> &GpuTensorView {
        self.tensors
            .get(name)
            .unwrap_or_else(|| panic!("GPU tensor '{}' not found in arena", name))
    }
}

/// Background host-RAM preloader (for hiding Stage-2 1088p model load behind Stage-1 768p compute).
/// Supports pausing/deferring start until disk-heavy 32B text encoder finishes (`gate`).
pub struct BackgroundRamPreload {
    handle: Option<thread::JoinHandle<Result<HostRamModel, String>>>,
}

pub struct HostRamModel {
    pub st: SafetensorsFile,
    pub raw_data: Vec<u8>,
    pub data_start_offset: u64,
}

impl BackgroundRamPreload {
    pub fn spawn(path: PathBuf, disk_busy_flag: Arc<AtomicBool>, num_threads: usize) -> Self {
        let handle = thread::spawn(move || -> Result<HostRamModel, String> {
            // Wait while 32B text encoder is reading from the same disk
            while disk_busy_flag.load(Ordering::Acquire) {
                thread::sleep(std::time::Duration::from_millis(20));
            }
            let st = SafetensorsFile::open(&path)?;
            let file_len = std::fs::metadata(&path)
                .map_err(|e| e.to_string())?
                .len();
            let data_base = st.data_base;
            let data_len = (file_len - data_base) as usize;
            let mut raw_data = vec![0u8; data_len];
            parallel_read_range(&path, data_base, &mut raw_data, num_threads)?;
            Ok(HostRamModel {
                st,
                raw_data,
                data_start_offset: data_base,
            })
        });
        Self {
            handle: Some(handle),
        }
    }

    pub fn join(mut self) -> Result<HostRamModel, String> {
        self.handle
            .take()
            .unwrap()
            .join()
            .map_err(|_| "preload thread panicked".to_string())?
    }
}
