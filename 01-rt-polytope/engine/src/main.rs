mod model;
mod vk_ctx;

use ash::vk;
use bytemuck::{Pod, Zeroable};
use model::RtModel;
use std::env;
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use vk_ctx::{ComputePipeline, VkCtx};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InferPush {
    batch_size: u32,
    num_trees: u32,
    num_features: u32,
    num_classes: u32,
    record_leaves: u32,
    test_mod: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GemmPush {
    num_elems: u32,
    iters: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TraceSamplePush {
    sample_idx: u32,
    num_trees: u32,
    num_features: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ViewerPush {
    cam_pos: [f32; 4],   // xyz, w = fov_tan
    cam_fwd: [f32; 4],   // xyz, w = aspect
    cam_right: [f32; 4], // xyz, w = time
    cam_up: [f32; 4],    // xyz, w = f32::from_bits(focus_tree)
    width: u32,
    height: u32,
    num_active_rays: u32,
    mode: u32,
}

fn vec3_sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn vec3_cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn vec3_norm(a: [f32; 3]) -> [f32; 3] {
    let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt().max(1e-8);
    [a[0] / l, a[1] / l, a[2] / l]
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn save_rgba_png(path: &Path, width: u32, height: u32, pixels: &[u32]) -> Result<(), String> {
    let file = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let w = BufWriter::new(file);
    let mut encoder = png::Encoder::new(w, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(|e| format!("png header: {e}"))?;
    let bytes: &[u8] = bytemuck::cast_slice(pixels);
    writer.write_image_data(bytes).map_err(|e| format!("png write: {e}"))?;
    Ok(())
}

fn run_bench(
    ctx: &VkCtx,
    model: &RtModel,
    spv_dir: &Path,
    out_dir: &Path,
    batch_size: u32,
    iters: usize,
    model_stem: &str,
) -> Result<(), String> {
    println!("========================================================================");
    println!("  RT-POLYTOPE BENCHMARK & HARDWARE PROOF");
    println!("  GPU: {} (async compute queue: {})", ctx.device_name, ctx.has_distinct_async_queue);
    println!(
        "  Model: {} trees | depth {} | {} leaves | {} triangles | {} test samples ({}D, {} classes)",
        model.num_trees, model.max_depth, model.num_leaves, model.num_tris, model.num_test, model.num_features, model.num_classes
    );
    println!("========================================================================");

    // 1. Build hardware BLAS + TLAS
    let accel = ctx.build_tlas(&model.vertices, model.num_tris)?;
    println!(
        "[BVH] Hardware BLAS+TLAS built in {:.2} ms | BLAS: {:.2} MB | TLAS: {:.1} KB",
        accel.build_ms,
        accel.blas_bytes as f64 / (1024.0 * 1024.0),
        accel.tlas_bytes as f64 / 1024.0
    );

    // 2. Build fair CPU SAH Software BVH over the exact same triangles
    let t_swb = std::time::Instant::now();
    let (sw_bvh_nodes, sw_bvh_tris) = model.build_sw_bvh();
    println!(
        "[SW-BVH] Built {} SAH nodes / {} tris in {:.1} ms",
        sw_bvh_nodes.len(),
        sw_bvh_tris.len(),
        t_swb.elapsed().as_secs_f64() * 1000.0
    );

    // 3. Upload shared GPU buffers
    let ssbo = vk::BufferUsageFlags::STORAGE_BUFFER;
    let buf_wall_cells = ctx.upload_device_local(&model.wall_cells, ssbo)?;
    let buf_leaf_logits = ctx.upload_device_local(&model.leaf_logits, ssbo)?;
    let buf_trees = ctx.upload_device_local(&model.trees, ssbo)?;
    let buf_test_x = ctx.upload_device_local(&model.test_x, ssbo)?;
    let buf_base_logits = ctx.upload_device_local(&model.base_logits, ssbo)?;
    let buf_nodes = ctx.upload_device_local(&model.nodes, ssbo)?;
    let buf_sw_bvh_nodes = ctx.upload_device_local(&sw_bvh_nodes, ssbo)?;
    let buf_sw_bvh_tris = ctx.upload_device_local(&sw_bvh_tris, ssbo)?;

    let max_out_preds = (batch_size.max(model.num_test) as u64) * 4;
    let buf_out_preds = ctx.create_buffer(
        max_out_preds,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let leaves_bytes = (model.num_test as u64) * (model.num_trees as u64) * 4;
    let buf_out_leaves = ctx.create_buffer(
        leaves_bytes,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;

    // 4. Create all 4 compute pipelines with VK_KHR_pipeline_executable_properties capture!
    let sb = vk::DescriptorType::STORAGE_BUFFER;
    let as_t = vk::DescriptorType::ACCELERATION_STRUCTURE_KHR;

    let pipe_rt = ctx.create_compute_pipeline(
        &spv_dir.join("rt_infer.spv"),
        &[as_t, sb, sb, sb, sb, sb, sb, sb],
        std::mem::size_of::<InferPush>() as u32,
        true,
    )?;
    let pipe_sw_bvh = ctx.create_compute_pipeline(
        &spv_dir.join("sw_bvh_infer.spv"),
        &[sb, sb, sb, sb, sb, sb, sb, sb],
        std::mem::size_of::<InferPush>() as u32,
        true,
    )?;
    let pipe_sw_tree = ctx.create_compute_pipeline(
        &spv_dir.join("sw_tree_infer.spv"),
        &[sb, sb, sb, sb, sb, sb],
        std::mem::size_of::<InferPush>() as u32,
        true,
    )?;
    let pipe_gemm = ctx.create_compute_pipeline(
        &spv_dir.join("gemm_stress.spv"),
        &[sb],
        std::mem::size_of::<GemmPush>() as u32,
        false,
    )?;

    // 5. Inspect compiled hardware shader statistics & NVIDIA internal IR/SASS dumps!
    println!("\n--- DRIVER PIPELINE EXECUTABLE INSPECTION (VK_KHR_pipeline_executable_properties) ---");
    for (label, p) in [
        ("rt_infer", &pipe_rt),
        ("sw_bvh_infer", &pipe_sw_bvh),
        ("sw_tree_infer", &pipe_sw_tree),
    ] {
        match ctx.inspect_pipeline(p.pipeline, label, out_dir) {
            Ok(reps) => {
                for r in reps {
                    println!("  [{label}] executable='{}' subgroup={}", r.name, r.subgroup_size);
                    for (k, v) in &r.stats {
                        println!("      stat: {k} = {v}");
                    }
                    if !r.ir_dump_paths.is_empty() {
                        println!("      IR dumps: {:?}", r.ir_dump_paths);
                    }
                }
            }
            Err(e) => println!("  [{label}] inspect unavailable: {e}"),
        }
    }

    // 6. Bind descriptor sets
    let ds_rt = ctx.allocate_and_update_ds(
        pipe_rt.ds_layout,
        Some((0, accel.tlas)),
        &[
            (1, &buf_wall_cells),
            (2, &buf_leaf_logits),
            (3, &buf_trees),
            (4, &buf_test_x),
            (5, &buf_base_logits),
            (6, &buf_out_preds),
            (7, &buf_out_leaves),
        ],
    )?;
    let ds_sw_bvh = ctx.allocate_and_update_ds(
        pipe_sw_bvh.ds_layout,
        None,
        &[
            (0, &buf_sw_bvh_nodes),
            (1, &buf_sw_bvh_tris),
            (2, &buf_wall_cells),
            (3, &buf_leaf_logits),
            (4, &buf_trees),
            (5, &buf_test_x),
            (6, &buf_base_logits),
            (7, &buf_out_preds),
        ],
    )?;
    let ds_sw_tree = ctx.allocate_and_update_ds(
        pipe_sw_tree.ds_layout,
        None,
        &[
            (0, &buf_nodes),
            (1, &buf_leaf_logits),
            (2, &buf_trees),
            (3, &buf_test_x),
            (4, &buf_base_logits),
            (5, &buf_out_preds),
        ],
    )?;

    // 7. FULL TEST-SET EXACTNESS AUDIT (Every single ray & every single prediction!)
    println!("\n--- EXACTNESS AUDIT ({} test samples x {} trees = {} rays) ---",
        model.num_test, model.num_trees, (model.num_test as u64) * (model.num_trees as u64));

    let audit_push = InferPush {
        batch_size: model.num_test,
        num_trees: model.num_trees,
        num_features: model.num_features,
        num_classes: model.num_classes,
        record_leaves: 1,
        test_mod: model.num_test,
    };
    let audit_gx = (model.num_test + 63) / 64;

    let _ = ctx.timed_dispatch(&pipe_rt, ds_rt, bytemuck::bytes_of(&audit_push), audit_gx, 1, 1)?;
    let rt_preds: Vec<u32> = ctx.download_buffer(&buf_out_preds, model.num_test as usize)?;
    let rt_leaves: Vec<u32> = ctx.download_buffer(&buf_out_leaves, (model.num_test as usize) * (model.num_trees as usize))?;

    let _ = ctx.timed_dispatch(&pipe_sw_bvh, ds_sw_bvh, bytemuck::bytes_of(&audit_push), audit_gx, 1, 1)?;
    let sw_bvh_preds: Vec<u32> = ctx.download_buffer(&buf_out_preds, model.num_test as usize)?;

    let _ = ctx.timed_dispatch(&pipe_sw_tree, ds_sw_tree, bytemuck::bytes_of(&audit_push), audit_gx, 1, 1)?;
    let sw_tree_preds: Vec<u32> = ctx.download_buffer(&buf_out_preds, model.num_test as usize)?;

    let acc_of = |preds: &[u32]| -> f64 {
        let ok = preds.iter().zip(&model.test_y).filter(|(a, b)| a == b).count();
        100.0 * ok as f64 / model.num_test as f64
    };
    let eq_ref = |preds: &[u32]| -> (usize, f64) {
        let ok = preds.iter().zip(&model.ref_preds).filter(|(a, b)| a == b).count();
        (ok, 100.0 * ok as f64 / model.num_test as f64)
    };
    let total_rays_audit = model.ref_leaf_ids.len();
    let exact_ray_hits = rt_leaves
        .iter()
        .zip(&model.ref_leaf_ids)
        .filter(|(a, b)| a == b)
        .count();
    let ray_match_pct = 100.0 * exact_ray_hits as f64 / total_rays_audit as f64;

    let cpu_acc = acc_of(&model.ref_preds);
    let rt_acc = acc_of(&rt_preds);
    let sw_bvh_acc = acc_of(&sw_bvh_preds);
    let sw_tree_acc = acc_of(&sw_tree_preds);
    let (rt_eq_cnt, rt_eq_pct) = eq_ref(&rt_preds);
    let (swb_eq_cnt, swb_eq_pct) = eq_ref(&sw_bvh_preds);
    let (swt_eq_cnt, swt_eq_pct) = eq_ref(&sw_tree_preds);

    println!("  CPU Float64 Reference : acc = {:.2}%", cpu_acc);
    println!("  Hardware RT Core      : acc = {:.2}% | pred match = {}/{} ({:.3}%) | per-ray leaf match = {}/{} ({:.4}%)",
        rt_acc, rt_eq_cnt, model.num_test, rt_eq_pct, exact_ray_hits, total_rays_audit, ray_match_pct);
    println!("  Software BVH (ALU)    : acc = {:.2}% | pred match = {}/{} ({:.3}%)", sw_bvh_acc, swb_eq_cnt, model.num_test, swb_eq_pct);
    println!("  Direct Tree (ALU)     : acc = {:.2}% | pred match = {}/{} ({:.3}%)", sw_tree_acc, swt_eq_cnt, model.num_test, swt_eq_pct);

    // 8. STEADY-STATE THROUGHPUT BENCHMARK (GPU Hardware Timestamps!)
    let bench_rays = (batch_size as f64) * (model.num_trees as f64);
    println!(
        "\n--- STEADY-STATE GPU TIMESTAMP BENCHMARK (batch = {}, {:.2}M rays/dispatch, median of {} runs) ---",
        batch_size,
        bench_rays / 1e6,
        iters
    );

    let bench_push = InferPush {
        batch_size,
        num_trees: model.num_trees,
        num_features: model.num_features,
        num_classes: model.num_classes,
        record_leaves: 0,
        test_mod: model.num_test,
    };
    let bench_gx = (batch_size + 63) / 64;

    let run_timing = |name: &str, pipe: &ComputePipeline, ds: vk::DescriptorSet| -> Result<f64, String> {
        // Warmup
        for _ in 0..3 {
            let _ = ctx.timed_dispatch(pipe, ds, bytemuck::bytes_of(&bench_push), bench_gx, 1, 1)?;
        }
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            samples.push(ctx.timed_dispatch(pipe, ds, bytemuck::bytes_of(&bench_push), bench_gx, 1, 1)?);
        }
        let med_ms = median(samples);
        let m_samples_s = (batch_size as f64) / (med_ms * 1e-3) / 1e6;
        let g_rays_s = bench_rays / (med_ms * 1e-3) / 1e9;
        println!(
            "  {:<22}: {:7.3} ms | {:7.2} M samples/s | {:6.2} GRays/s (or tree-evals/s)",
            name, med_ms, m_samples_s, g_rays_s
        );
        Ok(med_ms)
    };

    let rt_ms = run_timing("Hardware RT Core", &pipe_rt, ds_rt)?;
    let sw_bvh_ms = run_timing("Software BVH (ALU)", &pipe_sw_bvh, ds_sw_bvh)?;
    let sw_tree_ms = run_timing("Direct Tree (ALU)", &pipe_sw_tree, ds_sw_tree)?;

    let speedup_vs_sw_bvh = sw_bvh_ms / rt_ms;
    let ratio_vs_sw_tree = sw_tree_ms / rt_ms;
    println!("  ==> Hardware RT Core vs Software BVH (same mesh/rays): {:.2}x FASTER", speedup_vs_sw_bvh);
    println!("  ==> Hardware RT Core vs Direct Oblique Tree (ALU)    : {:.2}x ({})",
        ratio_vs_sw_tree,
        if ratio_vs_sw_tree >= 1.0 { "RT faster" } else { "Direct ALU faster — honest baseline!" }
    );

    // 9. TRUE MULTI-QUEUE CO-EXECUTION BENCHMARK (RT Core + Compute-Bound FP32 FMA Stress)
    println!("\n--- CO-EXECUTION TEST (Queue 0: RT Core Inference + Async Queue 1: FP32 FMA Stress) ---");
    let gemm_elems: u32 = 262_144;
    let buf_gemm = ctx.create_buffer(
        (gemm_elems as u64) * 16,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let ds_gemm = ctx.allocate_and_update_ds(pipe_gemm.ds_layout, None, &[(0, &buf_gemm)])?;
    let gemm_gx = (gemm_elems + 255) / 256;

    // Calibrate gemm_stress iterations so 1 dispatch matches ~rt_ms
    let probe_push = GemmPush { num_elems: gemm_elems, iters: 2048 };
    let _ = ctx.timed_dispatch(&pipe_gemm, ds_gemm, bytemuck::bytes_of(&probe_push), gemm_gx, 1, 1)?;
    let probe_ms = ctx.timed_dispatch(&pipe_gemm, ds_gemm, bytemuck::bytes_of(&probe_push), gemm_gx, 1, 1)?;
    let target_iters = ((2048.0 * (rt_ms / probe_ms.max(0.05))) as u32).clamp(256, 200_000);
    let gemm_push = GemmPush { num_elems: gemm_elems, iters: target_iters };

    let reps: u32 = ((25.0 / rt_ms.max(0.2)) as u32).clamp(8, 64);
    // Warmup & measure RT alone (single batched command buffer — apples-to-apples!)
    let _ = ctx.single_batch_submit(&pipe_rt, ds_rt, bytemuck::bytes_of(&bench_push), bench_gx, reps, false)?;
    let rt_alone_ms = {
        let mut s = Vec::new();
        for _ in 0..5 {
            s.push(ctx.single_batch_submit(&pipe_rt, ds_rt, bytemuck::bytes_of(&bench_push), bench_gx, reps, false)?);
        }
        median(s)
    };
    let _ = ctx.single_batch_submit(&pipe_gemm, ds_gemm, bytemuck::bytes_of(&gemm_push), gemm_gx, reps, true)?;
    let gemm_alone_ms = {
        let mut s = Vec::new();
        for _ in 0..5 {
            s.push(ctx.single_batch_submit(&pipe_gemm, ds_gemm, bytemuck::bytes_of(&gemm_push), gemm_gx, reps, true)?);
        }
        median(s)
    };
    // Measure BOTH submitted concurrently!
    let coexec_ms = {
        // warmup
        let _ = ctx.concurrent_submit(
            &pipe_rt, ds_rt, bytemuck::bytes_of(&bench_push), bench_gx, reps,
            &pipe_gemm, ds_gemm, bytemuck::bytes_of(&gemm_push), gemm_gx, reps,
        )?;
        let mut s = Vec::new();
        for _ in 0..5 {
            s.push(ctx.concurrent_submit(
                &pipe_rt, ds_rt, bytemuck::bytes_of(&bench_push), bench_gx, reps,
                &pipe_gemm, ds_gemm, bytemuck::bytes_of(&gemm_push), gemm_gx, reps,
            )?);
        }
        median(s)
    };
    let serial_sum_ms = rt_alone_ms + gemm_alone_ms;
    let overlap_speedup = serial_sum_ms / coexec_ms;
    println!("  RT Inference alone ({reps}x)  : {:.2} ms", rt_alone_ms);
    println!("  FP32 FMA Stress alone ({reps}x): {:.2} ms (iters={target_iters})", gemm_alone_ms);
    println!("  Serial sum                  : {:.2} ms", serial_sum_ms);
    println!("  Concurrent (Queue0+Queue1)  : {:.2} ms  (overlap speedup = {:.2}x vs serial)", coexec_ms, overlap_speedup);

    // Save structured JSON summary
    let json_path = out_dir.join(format!("bench_{model_stem}.json"));
    let json_text = format!(
        r#"{{
  "gpu": "{}",
  "model": "{}",
  "num_trees": {},
  "max_depth": {},
  "num_leaves": {},
  "num_tris": {},
  "num_test": {},
  "num_features": {},
  "num_classes": {},
  "blas_build_ms": {:.3},
  "blas_bytes": {},
  "cpu_ref_acc": {:.4},
  "rt_core_acc": {:.4},
  "rt_pred_match_pct": {:.4},
  "rt_ray_leaf_match_pct": {:.6},
  "sw_bvh_acc": {:.4},
  "sw_tree_acc": {:.4},
  "batch_size": {},
  "rt_ms": {:.4},
  "rt_msamples_s": {:.4},
  "rt_grays_s": {:.4},
  "sw_bvh_ms": {:.4},
  "sw_bvh_msamples_s": {:.4},
  "sw_bvh_grays_s": {:.4},
  "sw_tree_ms": {:.4},
  "sw_tree_msamples_s": {:.4},
  "speedup_rt_vs_sw_bvh": {:.4},
  "ratio_rt_vs_sw_tree": {:.4},
  "coexec_rt_alone_ms": {:.3},
  "coexec_fma_alone_ms": {:.3},
  "coexec_serial_ms": {:.3},
  "coexec_concurrent_ms": {:.3},
  "coexec_overlap_speedup": {:.4}
}}
"#,
        ctx.device_name,
        model_stem,
        model.num_trees,
        model.max_depth,
        model.num_leaves,
        model.num_tris,
        model.num_test,
        model.num_features,
        model.num_classes,
        accel.build_ms,
        accel.blas_bytes,
        cpu_acc,
        rt_acc,
        rt_eq_pct,
        ray_match_pct,
        sw_bvh_acc,
        sw_tree_acc,
        batch_size,
        rt_ms,
        (batch_size as f64) / (rt_ms * 1e-3) / 1e6,
        bench_rays / (rt_ms * 1e-3) / 1e9,
        sw_bvh_ms,
        (batch_size as f64) / (sw_bvh_ms * 1e-3) / 1e6,
        bench_rays / (sw_bvh_ms * 1e-3) / 1e9,
        sw_tree_ms,
        (batch_size as f64) / (sw_tree_ms * 1e-3) / 1e6,
        speedup_vs_sw_bvh,
        ratio_vs_sw_tree,
        rt_alone_ms,
        gemm_alone_ms,
        serial_sum_ms,
        coexec_ms,
        overlap_speedup
    );
    fs::write(&json_path, json_text).map_err(|e| format!("write json: {e}"))?;
    println!("\n[saved] {}", json_path.display());

    Ok(())
}

fn run_render_or_live(
    ctx: &VkCtx,
    model: &RtModel,
    spv_dir: &Path,
    out_prefix: &Path,
    mode_str: &str,
    sample_idx: u32,
    focus_tree: u32,
    width: u32,
    height: u32,
    frames: u32,
    interactive: bool,
) -> Result<(), String> {
    let accel = ctx.build_tlas(&model.vertices, model.num_tris)?;
    let ssbo = vk::BufferUsageFlags::STORAGE_BUFFER;
    let leaf_colors = model.build_leaf_colors();

    let buf_wall_cells = ctx.upload_device_local(&model.wall_cells, ssbo)?;
    let buf_wall_meta = ctx.upload_device_local(&model.wall_meta, ssbo)?;
    let buf_leaf_colors = ctx.upload_device_local(&leaf_colors, ssbo)?;
    let buf_trees = ctx.upload_device_local(&model.trees, ssbo)?;
    let buf_test_x = ctx.upload_device_local(&model.test_x, ssbo)?;

    let buf_active_rays = ctx.create_buffer(
        (model.num_trees as u64) * 48,
        ssbo,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let buf_hit_flags = ctx.create_buffer(
        (model.num_tris as u64) * 4,
        ssbo | vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let buf_image = ctx.create_buffer(
        (width as u64) * (height as u64) * 4,
        ssbo | vk::BufferUsageFlags::TRANSFER_SRC,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;

    let sb = vk::DescriptorType::STORAGE_BUFFER;
    let as_t = vk::DescriptorType::ACCELERATION_STRUCTURE_KHR;

    let pipe_trace = ctx.create_compute_pipeline(
        &spv_dir.join("trace_sample.spv"),
        &[as_t, sb, sb, sb, sb, sb, sb],
        std::mem::size_of::<TraceSamplePush>() as u32,
        false,
    )?;
    let pipe_view = ctx.create_compute_pipeline(
        &spv_dir.join("crystal_viewer.spv"),
        &[as_t, sb, sb, sb, sb, sb, sb, sb],
        std::mem::size_of::<ViewerPush>() as u32,
        false,
    )?;

    let ds_trace = ctx.allocate_and_update_ds(
        pipe_trace.ds_layout,
        Some((0, accel.tlas)),
        &[
            (1, &buf_wall_cells),
            (2, &buf_leaf_colors),
            (3, &buf_trees),
            (4, &buf_test_x),
            (5, &buf_active_rays),
            (6, &buf_hit_flags),
        ],
    )?;
    let ds_view = ctx.allocate_and_update_ds(
        pipe_view.ds_layout,
        Some((0, accel.tlas)),
        &[
            (1, &accel.vertex_buf),
            (2, &buf_wall_cells),
            (3, &buf_wall_meta),
            (4, &buf_leaf_colors),
            (5, &buf_active_rays),
            (6, &buf_hit_flags),
            (7, &buf_image),
        ],
    )?;

    let trace_one_sample = |sid: u32| -> Result<(), String> {
        // Clear hit_flags to 0, then dispatch trace_sample
        ctx.run_oneshot(|cmd| unsafe {
            ctx.device
                .cmd_fill_buffer(cmd, buf_hit_flags.buffer, 0, vk::WHOLE_SIZE, 0);
        })?;
        let tp = TraceSamplePush {
            sample_idx: sid % model.num_test,
            num_trees: model.num_trees,
            num_features: model.num_features,
            pad: 0,
        };
        let gx = (model.num_trees + 63) / 64;
        let _ = ctx.timed_dispatch(&pipe_trace, ds_trace, bytemuck::bytes_of(&tp), gx, 1, 1)?;
        Ok(())
    };

    let render_frame = |yaw: f32, pitch: f32, dist: f32, target: [f32; 3], mode_id: u32, ftree: u32, time: f32| -> Result<(Vec<u32>, f64), String> {
        let cam_pos = [
            target[0] + dist * pitch.cos() * yaw.sin(),
            target[1] + dist * pitch.sin(),
            target[2] + dist * pitch.cos() * yaw.cos(),
        ];
        let fwd = vec3_norm(vec3_sub(target, cam_pos));
        let right = vec3_norm(vec3_cross(fwd, [0.0, 1.0, 0.0]));
        let up = vec3_norm(vec3_cross(right, fwd));
        let fov_tan = (42.0f32.to_radians() * 0.5).tan();
        let aspect = width as f32 / height as f32;

        let vp = ViewerPush {
            cam_pos: [cam_pos[0], cam_pos[1], cam_pos[2], fov_tan],
            cam_fwd: [fwd[0], fwd[1], fwd[2], aspect],
            cam_right: [right[0], right[1], right[2], time],
            cam_up: [up[0], up[1], up[2], f32::from_bits(ftree)],
            width,
            height,
            num_active_rays: model.num_trees,
            mode: mode_id,
        };
        let ms = ctx.timed_dispatch(
            &pipe_view,
            ds_view,
            bytemuck::bytes_of(&vp),
            (width + 15) / 16,
            (height + 15) / 16,
            1,
        )?;
        let px: Vec<u32> = ctx.download_buffer(&buf_image, (width as usize) * (height as usize))?;
        Ok((px, ms))
    };

    let mut mode_id: u32 = if mode_str == "crystal" { 1 } else { 0 };
    let grid_extent = (model.grid_cols as f32) * 3.0;
    let default_city_dist = (grid_extent * 1.18).max(16.0);
    let mut cur_sample = sample_idx % model.num_test;
    let mut cur_tree = focus_tree % model.num_trees;

    trace_one_sample(cur_sample)?;

    if !interactive {
        for f in 0..frames {
            let frac = if frames <= 1 { 0.0 } else { f as f32 / frames as f32 };
            let target = if mode_id == 1 {
                let o = model.trees[cur_tree as usize].offset;
                [o[0], o[1], o[2]]
            } else {
                [0.0, -0.3, 0.0]
            };
            let dist = if mode_id == 1 { 4.75 } else { default_city_dist };
            let yaw = if frames <= 1 {
                0.72
            } else {
                0.55 + frac * std::f32::consts::TAU
            };
            let pitch = if mode_id == 1 { 0.34 } else { 0.46 };

            if frames > 1 && f % 15 == 0 {
                cur_sample = (sample_idx + f / 15) % model.num_test;
                trace_one_sample(cur_sample)?;
            }

            let (rgba, ms) = render_frame(yaw, pitch, dist, target, mode_id, cur_tree, frac)?;
            let out_path = if frames == 1 {
                PathBuf::from(format!("{}.png", out_prefix.display()))
            } else {
                PathBuf::from(format!("{}_{:04}.png", out_prefix.display(), f))
            };
            save_rgba_png(&out_path, width, height, &rgba)?;
            println!(
                "[render] frame {}/{} | mode={} | sample={} (true={} pred={}) | {:.2} ms -> {}",
                f + 1,
                frames,
                if mode_id == 1 { "crystal" } else { "city" },
                cur_sample,
                model.test_y[cur_sample as usize],
                model.ref_preds[cur_sample as usize],
                ms,
                out_path.display()
            );
        }
        return Ok(());
    }

    // Interactive 60 FPS Live Window (minifb)
    use minifb::{Key, KeyRepeat, Window, WindowOptions};
    let mut window = Window::new(
        "RT-Polytope Live Hardware Ray-Traced ML Viewer (Arrows: Orbit | W/S: Zoom | Space: Next Sample | Tab: City/Crystal)",
        width as usize,
        height as usize,
        WindowOptions::default(),
    )
    .map_err(|e| format!("minifb window failed: {e}"))?;
    window.set_target_fps(60);

    let mut yaw: f32 = 0.65;
    let mut pitch: f32 = 0.48;
    let mut dist: f32 = if mode_id == 1 { 4.0 } else { default_city_dist };
    let mut auto_orbit = true;
    let mut fb_argb = vec![0u32; (width as usize) * (height as usize)];

    while window.is_open() && !window.is_key_down(Key::Escape) {
        if window.is_key_down(Key::Left) { yaw -= 0.03; auto_orbit = false; }
        if window.is_key_down(Key::Right) { yaw += 0.03; auto_orbit = false; }
        if window.is_key_down(Key::Up) { pitch = (pitch + 0.025).min(1.45); }
        if window.is_key_down(Key::Down) { pitch = (pitch - 0.025).max(0.05); }
        if window.is_key_down(Key::W) { dist = (dist * 0.96).max(2.0); }
        if window.is_key_down(Key::S) { dist = (dist * 1.04).min(120.0); }
        if window.is_key_pressed(Key::Space, KeyRepeat::No) {
            cur_sample = (cur_sample + 1) % model.num_test;
            trace_one_sample(cur_sample)?;
        }
        if window.is_key_pressed(Key::Tab, KeyRepeat::No) {
            mode_id ^= 1;
            dist = if mode_id == 1 { 4.0 } else { default_city_dist };
        }
        if window.is_key_pressed(Key::T, KeyRepeat::No) {
            cur_tree = (cur_tree + 1) % model.num_trees;
        }
        if auto_orbit {
            yaw += 0.008;
        }

        let target = if mode_id == 1 {
            let o = model.trees[cur_tree as usize].offset;
            [o[0], o[1], o[2]]
        } else {
            [0.0, -0.2, 0.0]
        };

        let (rgba, _ms) = render_frame(yaw, pitch, dist, target, mode_id, cur_tree, yaw)?;
        // Convert ABGR (Vulkan RGBA8 u32) -> 0x00RRGGBB for minifb
        for (dst, &src) in fb_argb.iter_mut().zip(rgba.iter()) {
            let r = src & 0xFF;
            let g = (src >> 8) & 0xFF;
            let b = (src >> 16) & 0xFF;
            *dst = (r << 16) | (g << 8) | b;
        }
        window
            .update_with_buffer(&fb_argb, width as usize, height as usize)
            .map_err(|e| format!("minifb update: {e}"))?;
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("Usage:");
        eprintln!("  rt-polytope bench  <model.rtm> [--batch 131072] [--iters 15]");
        eprintln!("  rt-polytope render <model.rtm> [--mode city|crystal] [--sample 0] [--tree 0] [--width 1920] [--height 1080] [--frames 1] [--out artifacts/render]");
        eprintln!("  rt-polytope live   <model.rtm> [--mode city|crystal] [--width 1280] [--height 720]");
        std::process::exit(1);
    }

    let cmd = args[1].as_str();
    let model_path = PathBuf::from(&args[2]);
    let model_stem = model_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model")
        .to_string();

    let mut batch_size: u32 = 131_072;
    let mut iters: usize = 15;
    let mut mode_str = "city".to_string();
    let mut sample_idx: u32 = 0;
    let mut focus_tree: u32 = 0;
    let mut width: u32 = 1920;
    let mut height: u32 = 1080;
    let mut frames: u32 = 1;
    let mut out_prefix = PathBuf::from("artifacts/render");
    let mut spv_dir = PathBuf::from("shaders/spv");
    let mut out_dir = PathBuf::from("artifacts");

    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--batch" if i + 1 < args.len() => { batch_size = args[i + 1].parse().unwrap(); i += 2; }
            "--iters" if i + 1 < args.len() => { iters = args[i + 1].parse().unwrap(); i += 2; }
            "--mode" if i + 1 < args.len() => { mode_str = args[i + 1].clone(); i += 2; }
            "--sample" if i + 1 < args.len() => { sample_idx = args[i + 1].parse().unwrap(); i += 2; }
            "--tree" if i + 1 < args.len() => { focus_tree = args[i + 1].parse().unwrap(); i += 2; }
            "--width" if i + 1 < args.len() => { width = args[i + 1].parse().unwrap(); i += 2; }
            "--height" if i + 1 < args.len() => { height = args[i + 1].parse().unwrap(); i += 2; }
            "--frames" if i + 1 < args.len() => { frames = args[i + 1].parse().unwrap(); i += 2; }
            "--out" if i + 1 < args.len() => { out_prefix = PathBuf::from(&args[i + 1]); i += 2; }
            "--spv-dir" if i + 1 < args.len() => { spv_dir = PathBuf::from(&args[i + 1]); i += 2; }
            "--out-dir" if i + 1 < args.len() => { out_dir = PathBuf::from(&args[i + 1]); i += 2; }
            other => {
                eprintln!("Unknown arg: {other}");
                std::process::exit(1);
            }
        }
    }

    let _ = fs::create_dir_all(&out_dir);
    let model = RtModel::load(&model_path).expect("Failed to load .rtm model");
    let ctx = VkCtx::new().expect("Failed to initialize Vulkan 1.3 RT Context");

    let res = match cmd {
        "bench" => run_bench(&ctx, &model, &spv_dir, &out_dir, batch_size, iters, &model_stem),
        "render" => run_render_or_live(&ctx, &model, &spv_dir, &out_prefix, &mode_str, sample_idx, focus_tree, width, height, frames, false),
        "live" => {
            let lw = if width == 1920 { 1280 } else { width };
            let lh = if height == 1080 { 720 } else { height };
            run_render_or_live(&ctx, &model, &spv_dir, &out_prefix, &mode_str, sample_idx, focus_tree, lw, lh, 1, true)
        }
        other => Err(format!("Unknown command: {other}")),
    };

    if let Err(e) = res {
        eprintln!("ERROR: {e}");
        std::process::exit(1);
    }
}
