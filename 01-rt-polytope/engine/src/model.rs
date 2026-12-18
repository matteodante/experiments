use bytemuck::{Pod, Zeroable};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct TreeMeta {
    pub feats: [u32; 4],  // feat_a, feat_b, feat_c, root_node
    pub offset: [f32; 4], // ox, oy, oz, scale
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GpuNode {
    pub wb: [f32; 4],       // wx, wy, wz, b
    pub children: [i32; 4], // left, right, pad0, pad1
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct SwBvhNode {
    pub bmin: [f32; 4], // xyz = min, w = f32::from_bits(left_or_first)
    pub bmax: [f32; 4], // xyz = max, w = f32::from_bits(tri_count: 0 => internal)
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct SwTri {
    pub v0: [f32; 4], // xyz = v0, w = f32::from_bits(orig_prim_id)
    pub e1: [f32; 4], // xyz = v1 - v0
    pub e2: [f32; 4], // xyz = v2 - v0
}

pub struct RtModel {
    pub num_trees: u32,
    pub num_features: u32,
    pub num_classes: u32,
    pub num_tris: u32,
    pub num_leaves: u32,
    pub num_nodes: u32,
    pub num_test: u32,
    pub grid_cols: u32,
    pub max_depth: u32,

    pub vertices: Vec<[f32; 3]>,    // num_tris * 3
    pub wall_cells: Vec<[i32; 2]>,  // num_tris
    pub wall_meta: Vec<[u32; 2]>,   // num_tris
    pub leaf_logits: Vec<f32>,      // num_leaves * num_classes
    pub trees: Vec<TreeMeta>,       // num_trees
    pub feat_scale: Vec<[f32; 2]>,  // num_features
    pub nodes: Vec<GpuNode>,        // num_nodes
    pub base_logits: Vec<f32>,      // num_classes
    pub test_x: Vec<f32>,           // num_test * num_features
    pub test_y: Vec<u32>,           // num_test
    pub ref_preds: Vec<u32>,        // num_test
    pub ref_leaf_ids: Vec<u32>,     // num_test * num_trees
}

fn read_pod_vec<T: Pod>(r: &mut impl Read, count: usize) -> std::io::Result<Vec<T>> {
    let mut v = vec![T::zeroed(); count];
    r.read_exact(bytemuck::cast_slice_mut(&mut v))?;
    Ok(v)
}

impl RtModel {
    pub fn load(path: &Path) -> std::io::Result<Self> {
        let f = File::open(path)?;
        let mut r = BufReader::new(f);
        let hdr = read_pod_vec::<u32>(&mut r, 16)?;
        assert_eq!(hdr[0], 0x314D5452, "Invalid RTM1 magic header");

        let num_trees = hdr[1];
        let num_features = hdr[2];
        let num_classes = hdr[3];
        let num_tris = hdr[4];
        let num_leaves = hdr[5];
        let num_nodes = hdr[6];
        let num_test = hdr[7];
        let grid_cols = hdr[8];
        let max_depth = hdr[9];

        let vertices = read_pod_vec::<[f32; 3]>(&mut r, (num_tris as usize) * 3)?;
        let wall_cells = read_pod_vec::<[i32; 2]>(&mut r, num_tris as usize)?;
        let wall_meta = read_pod_vec::<[u32; 2]>(&mut r, num_tris as usize)?;
        let leaf_logits = read_pod_vec::<f32>(&mut r, (num_leaves as usize) * (num_classes as usize))?;
        let trees = read_pod_vec::<TreeMeta>(&mut r, num_trees as usize)?;
        let feat_scale = read_pod_vec::<[f32; 2]>(&mut r, num_features as usize)?;
        let nodes = read_pod_vec::<GpuNode>(&mut r, num_nodes as usize)?;
        let base_logits = read_pod_vec::<f32>(&mut r, num_classes as usize)?;
        let test_x = read_pod_vec::<f32>(&mut r, (num_test as usize) * (num_features as usize))?;
        let test_y = read_pod_vec::<u32>(&mut r, num_test as usize)?;
        let ref_preds = read_pod_vec::<u32>(&mut r, num_test as usize)?;
        let ref_leaf_ids = read_pod_vec::<u32>(&mut r, (num_test as usize) * (num_trees as usize))?;

        Ok(Self {
            num_trees,
            num_features,
            num_classes,
            num_tris,
            num_leaves,
            num_nodes,
            num_test,
            grid_cols,
            max_depth,
            vertices,
            wall_cells,
            wall_meta,
            leaf_logits,
            trees,
            feat_scale,
            nodes,
            base_logits,
            test_x,
            test_y,
            ref_preds,
            ref_leaf_ids,
        })
    }

    pub fn build_leaf_colors(&self) -> Vec<[f32; 4]> {
        const PALETTE: [[f32; 3]; 10] = [
            [0.08, 0.78, 1.00], // 0: electric cyan
            [1.00, 0.30, 0.24], // 1: crimson coral
            [0.16, 0.94, 0.50], // 2: neon emerald
            [1.00, 0.80, 0.10], // 3: solar gold
            [0.72, 0.36, 1.00], // 4: royal violet
            [1.00, 0.28, 0.72], // 5: hot magenta
            [0.12, 0.94, 0.88], // 6: aqua mint
            [1.00, 0.54, 0.12], // 7: tangerine
            [0.36, 0.58, 1.00], // 8: cobalt blue
            [0.76, 0.98, 0.20], // 9: acid lime
        ];
        let c = self.num_classes as usize;
        let mut out = Vec::with_capacity(self.num_leaves as usize);
        for l in 0..(self.num_leaves as usize) {
            let slice = &self.leaf_logits[l * c..(l + 1) * c];
            let mut best = 0usize;
            let mut best_v = slice[0];
            for k in 1..c {
                if slice[k] > best_v {
                    best_v = slice[k];
                    best = k;
                }
            }
            let p = PALETTE[best % PALETTE.len()];
            out.push([p[0], p[1], p[2], best as f32]);
        }
        out
    }

    /// Build a clean binned-SAH CPU BVH over the exact same triangles for fair sw_bvh_infer baseline.
    pub fn build_sw_bvh(&self) -> (Vec<SwBvhNode>, Vec<SwTri>) {
        let n = self.num_tris as usize;
        let mut bmin = vec![[0.0f32; 3]; n];
        let mut bmax = vec![[0.0f32; 3]; n];
        let mut cent = vec![[0.0f32; 3]; n];

        for i in 0..n {
            let v0 = self.vertices[i * 3];
            let v1 = self.vertices[i * 3 + 1];
            let v2 = self.vertices[i * 3 + 2];
            for a in 0..3 {
                bmin[i][a] = v0[a].min(v1[a]).min(v2[a]) - 1e-5;
                bmax[i][a] = v0[a].max(v1[a]).max(v2[a]) + 1e-5;
                cent[i][a] = (v0[a] + v1[a] + v2[a]) * (1.0 / 3.0);
            }
        }

        let mut indices: Vec<u32> = (0..n as u32).collect();
        let mut nodes: Vec<SwBvhNode> = Vec::with_capacity(n * 2);
        nodes.push(SwBvhNode::zeroed());

        fn bounds_of(
            indices: &[u32],
            bmin: &[[f32; 3]],
            bmax: &[[f32; 3]],
        ) -> ([f32; 3], [f32; 3]) {
            let mut mn = [f32::INFINITY; 3];
            let mut mx = [f32::NEG_INFINITY; 3];
            for &id in indices {
                let i = id as usize;
                for a in 0..3 {
                    mn[a] = mn[a].min(bmin[i][a]);
                    mx[a] = mx[a].max(bmax[i][a]);
                }
            }
            (mn, mx)
        }

        fn surface_area(mn: [f32; 3], mx: [f32; 3]) -> f32 {
            let d0 = (mx[0] - mn[0]).max(0.0);
            let d1 = (mx[1] - mn[1]).max(0.0);
            let d2 = (mx[2] - mn[2]).max(0.0);
            2.0 * (d0 * d1 + d1 * d2 + d2 * d0)
        }

        fn subdivide(
            node_idx: usize,
            start: usize,
            end: usize,
            depth: usize,
            indices: &mut [u32],
            bmin: &[[f32; 3]],
            bmax: &[[f32; 3]],
            cent: &[[f32; 3]],
            nodes: &mut Vec<SwBvhNode>,
        ) {
            let count = end - start;
            let (mn, mx) = bounds_of(&indices[start..end], bmin, bmax);

            if count <= 4 || depth >= 26 {
                nodes[node_idx] = SwBvhNode {
                    bmin: [mn[0], mn[1], mn[2], f32::from_bits(start as u32)],
                    bmax: [mx[0], mx[1], mx[2], f32::from_bits(count as u32)],
                };
                return;
            }

            // 8-bin SAH split across all 3 axes
            const BINS: usize = 8;
            let mut best_cost = f32::INFINITY;
            let mut best_axis = 0usize;
            let mut best_split = 0.0f32;

            let mut cmin = [f32::INFINITY; 3];
            let mut cmax = [f32::NEG_INFINITY; 3];
            for &id in &indices[start..end] {
                let c = cent[id as usize];
                for a in 0..3 {
                    cmin[a] = cmin[a].min(c[a]);
                    cmax[a] = cmax[a].max(c[a]);
                }
            }

            for axis in 0..3 {
                let extent = cmax[axis] - cmin[axis];
                if extent < 1e-6 {
                    continue;
                }
                let mut bin_mn = [[f32::INFINITY; 3]; BINS];
                let mut bin_mx = [[f32::NEG_INFINITY; 3]; BINS];
                let mut bin_cnt = [0u32; BINS];
                let scale = (BINS as f32) / extent;

                for &id in &indices[start..end] {
                    let i = id as usize;
                    let b = (((cent[i][axis] - cmin[axis]) * scale) as usize).min(BINS - 1);
                    bin_cnt[b] += 1;
                    for a in 0..3 {
                        bin_mn[b][a] = bin_mn[b][a].min(bmin[i][a]);
                        bin_mx[b][a] = bin_mx[b][a].max(bmax[i][a]);
                    }
                }

                let mut left_area = [0.0f32; BINS - 1];
                let mut left_cnt = [0u32; BINS - 1];
                let mut lmn = [f32::INFINITY; 3];
                let mut lmx = [f32::NEG_INFINITY; 3];
                let mut lc = 0u32;
                for b in 0..(BINS - 1) {
                    if bin_cnt[b] > 0 {
                        for a in 0..3 {
                            lmn[a] = lmn[a].min(bin_mn[b][a]);
                            lmx[a] = lmx[a].max(bin_mx[b][a]);
                        }
                        lc += bin_cnt[b];
                    }
                    left_cnt[b] = lc;
                    left_area[b] = if lc > 0 { surface_area(lmn, lmx) } else { 0.0 };
                }

                let mut rmn = [f32::INFINITY; 3];
                let mut rmx = [f32::NEG_INFINITY; 3];
                let mut rc = 0u32;
                for b in (1..BINS).rev() {
                    if bin_cnt[b] > 0 {
                        for a in 0..3 {
                            rmn[a] = rmn[a].min(bin_mn[b][a]);
                            rmx[a] = rmx[a].max(bin_mx[b][a]);
                        }
                        rc += bin_cnt[b];
                    }
                    let split_i = b - 1;
                    if left_cnt[split_i] > 0 && rc > 0 {
                        let cost = left_cnt[split_i] as f32 * left_area[split_i]
                            + rc as f32 * surface_area(rmn, rmx);
                        if cost < best_cost {
                            best_cost = cost;
                            best_axis = axis;
                            best_split = cmin[axis] + (b as f32) * (extent / BINS as f32);
                        }
                    }
                }
            }

            let mut mid = start;
            if best_cost.is_finite() {
                let mut i = start;
                let mut j = end;
                while i < j {
                    if cent[indices[i] as usize][best_axis] < best_split {
                        i += 1;
                    } else {
                        j -= 1;
                        indices.swap(i, j);
                    }
                }
                mid = i;
            }
            if mid == start || mid == end {
                mid = start + count / 2;
            }

            let left_idx = nodes.len();
            nodes.push(SwBvhNode::zeroed());
            nodes.push(SwBvhNode::zeroed());

            nodes[node_idx] = SwBvhNode {
                bmin: [mn[0], mn[1], mn[2], f32::from_bits(left_idx as u32)],
                bmax: [mx[0], mx[1], mx[2], f32::from_bits(0u32)],
            };

            subdivide(left_idx, start, mid, depth + 1, indices, bmin, bmax, cent, nodes);
            subdivide(left_idx + 1, mid, end, depth + 1, indices, bmin, bmax, cent, nodes);
        }

        subdivide(0, 0, n, 0, &mut indices, &bmin, &bmax, &cent, &mut nodes);

        let mut sw_tris = Vec::with_capacity(n);
        for &id in &indices {
            let i = id as usize;
            let v0 = self.vertices[i * 3];
            let v1 = self.vertices[i * 3 + 1];
            let v2 = self.vertices[i * 3 + 2];
            sw_tris.push(SwTri {
                v0: [v0[0], v0[1], v0[2], f32::from_bits(id)],
                e1: [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2], 0.0],
                e2: [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2], 0.0],
            });
        }

        (nodes, sw_tris)
    }
}
