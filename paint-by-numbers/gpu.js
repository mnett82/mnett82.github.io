const UPSCALE_WGSL = /* wgsl */ `
struct UpscaleParams {
  dst_width: u32,
  dst_height: u32,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_samp: sampler;
@group(0) @binding(2) var<storage, read_write> out_pixels: array<u32>;
@group(0) @binding(3) var<uniform> params: UpscaleParams;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.dst_width || gid.y >= params.dst_height) {
    return;
  }
  let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(f32(params.dst_width), f32(params.dst_height));
  let c = clamp(textureSampleLevel(src_tex, src_samp, uv, 0.0), vec4<f32>(0.0), vec4<f32>(1.0));
  let r = u32(round(c.r * 255.0));
  let g = u32(round(c.g * 255.0));
  let b = u32(round(c.b * 255.0));
  let idx = gid.y * params.dst_width + gid.x;
  out_pixels[idx] = r | (g << 8u) | (b << 16u) | (255u << 24u);
}
`;

const BILATERAL_WGSL = /* wgsl */ `
struct BilateralParams {
  width: u32,
  height: u32,
  radius: i32,
  spatial_denom: f32,
  color_denom: f32,
};

@group(0) @binding(0) var<storage, read> in_pixels: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_pixels: array<u32>;
@group(0) @binding(2) var<uniform> params: BilateralParams;

fn unpack_rgb(p: u32) -> vec3<f32> {
  return vec3<f32>(
    f32(p & 0xffu),
    f32((p >> 8u) & 0xffu),
    f32((p >> 16u) & 0xffu)
  );
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) {
    return;
  }

  let w = i32(params.width);
  let h = i32(params.height);
  let x = i32(gid.x);
  let y = i32(gid.y);
  let idx = gid.y * params.width + gid.x;
  let center = unpack_rgb(in_pixels[idx]);

  let x0 = max(0, x - params.radius);
  let x1 = min(w - 1, x + params.radius);
  let y0 = max(0, y - params.radius);
  let y1 = min(h - 1, y + params.radius);

  var sum_w: f32 = 0.0;
  var acc: vec3<f32> = vec3<f32>(0.0);

  for (var ny: i32 = y0; ny <= y1; ny = ny + 1) {
    let dy = f32(ny - y);
    let row_off = ny * w;
    for (var nx: i32 = x0; nx <= x1; nx = nx + 1) {
      let dx = f32(nx - x);
      let neighbor = unpack_rgb(in_pixels[u32(row_off + nx)]);
      let diff = neighbor - center;
      let spatial_d2 = dx * dx + dy * dy;
      let color_d2 = dot(diff, diff);
      let weight = exp(-spatial_d2 / params.spatial_denom - color_d2 / params.color_denom);
      sum_w = sum_w + weight;
      acc = acc + neighbor * weight;
    }
  }

  let out_rgb = clamp(round(acc / sum_w), vec3<f32>(0.0), vec3<f32>(255.0));
  let r = u32(out_rgb.x);
  let g = u32(out_rgb.y);
  let b = u32(out_rgb.z);
  out_pixels[idx] = r | (g << 8u) | (b << 16u) | (255u << 24u);
}
`;

const ASSIGN_WGSL = /* wgsl */ `
struct AssignParams {
  width: u32,
  height: u32,
  palette_len: u32,
};

struct PaletteColor {
  l: f32,
  a: f32,
  b: f32,
  packed_rgba: u32,
};

@group(0) @binding(0) var<storage, read> in_pixels: array<u32>;
@group(0) @binding(1) var<storage, read> palette: array<PaletteColor>;
@group(0) @binding(2) var<storage, read_write> out_indices: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_rgba: array<u32>;
@group(0) @binding(4) var<uniform> params: AssignParams;

fn srgb_to_linear(c: f32) -> f32 {
  if (c <= 0.04045) {
    return c / 12.92;
  }
  return pow((c + 0.055) / 1.055, 2.4);
}

fn cbrt_pos(x: f32) -> f32 {
  return pow(max(x, 0.0), 1.0 / 3.0);
}

fn rgb_to_oklab(p: u32) -> vec3<f32> {
  let r = srgb_to_linear(f32(p & 0xffu) / 255.0);
  let g = srgb_to_linear(f32((p >> 8u) & 0xffu) / 255.0);
  let b = srgb_to_linear(f32((p >> 16u) & 0xffu) / 255.0);

  let l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b;
  let m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b;
  let s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b;

  let l_ = cbrt_pos(l);
  let m_ = cbrt_pos(m);
  let s_ = cbrt_pos(s);

  return vec3<f32>(
    0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
    1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
    0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
  );
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) {
    return;
  }

  let idx = gid.y * params.width + gid.x;
  let lab = rgb_to_oklab(in_pixels[idx]);

  var best_idx: u32 = 0u;
  var best_dist: f32 = 1e30;
  for (var i: u32 = 0u; i < params.palette_len; i = i + 1u) {
    let pc = palette[i];
    let diff = lab - vec3<f32>(pc.l, pc.a, pc.b);
    let d = dot(diff, diff);
    if (d < best_dist) {
      best_dist = d;
      best_idx = i;
    }
  }

  out_indices[idx] = best_idx;
  out_rgba[idx] = palette[best_idx].packed_rgba;
}
`;

const MAJORITY_WGSL = /* wgsl */ `
struct GridParams {
  width: u32,
  height: u32,
};

@group(0) @binding(0) var<storage, read> in_indices: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_indices: array<u32>;
@group(0) @binding(2) var<uniform> params: GridParams;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) {
    return;
  }

  let w = i32(params.width);
  let h = i32(params.height);
  let x = i32(gid.x);
  let y = i32(gid.y);
  let idx = gid.y * params.width + gid.x;
  let cur_color = in_indices[idx];

  let x0 = max(0, x - 1);
  let x1 = min(w - 1, x + 1);
  let y0 = max(0, y - 1);
  let y1 = min(h - 1, y + 1);

  var labels: array<u32, 9>;
  var counts: array<u32, 9>;
  var n_unique: u32 = 0u;

  for (var ny: i32 = y0; ny <= y1; ny = ny + 1) {
    let row_off = ny * w;
    for (var nx: i32 = x0; nx <= x1; nx = nx + 1) {
      let c = in_indices[u32(row_off + nx)];
      var found = false;
      for (var k: u32 = 0u; k < n_unique; k = k + 1u) {
        if (labels[k] == c) {
          counts[k] = counts[k] + 1u;
          found = true;
          break;
        }
      }
      if (!found) {
        labels[n_unique] = c;
        counts[n_unique] = 1u;
        n_unique = n_unique + 1u;
      }
    }
  }

  var cur_count: u32 = 0u;
  for (var k: u32 = 0u; k < n_unique; k = k + 1u) {
    if (labels[k] == cur_color) {
      cur_count = counts[k];
      break;
    }
  }

  var best_color: u32 = cur_color;
  var best_count: u32 = cur_count;
  for (var k: u32 = 0u; k < n_unique; k = k + 1u) {
    if (counts[k] > best_count) {
      best_count = counts[k];
      best_color = labels[k];
    }
  }

  out_indices[idx] = best_color;
}
`;

const DIST_INIT_WGSL = /* wgsl */ `
struct DistParams {
  width: u32,
  height: u32,
  min_radius: u32,
};

@group(0) @binding(0) var<storage, read> in_indices: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_dist: array<u32>;
@group(0) @binding(2) var<uniform> params: DistParams;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) {
    return;
  }

  let x = gid.x;
  let y = gid.y;
  let w = params.width;
  let h = params.height;
  let idx = y * w + x;

  if (x == 0u || y == 0u || x + 1u == w || y + 1u == h) {
    out_dist[idx] = 0u;
    return;
  }

  let c = in_indices[idx];
  if (in_indices[idx - 1u] != c || in_indices[idx + 1u] != c ||
      in_indices[idx - w] != c || in_indices[idx + w] != c) {
    out_dist[idx] = 0u;
  } else {
    out_dist[idx] = params.min_radius;
  }
}
`;

const DIST_STEP_WGSL = /* wgsl */ `
struct GridParams {
  width: u32,
  height: u32,
};

@group(0) @binding(0) var<storage, read> in_dist: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_dist: array<u32>;
@group(0) @binding(2) var<uniform> params: GridParams;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) {
    return;
  }

  let x = gid.x;
  let y = gid.y;
  let w = params.width;
  let h = params.height;
  let idx = y * w + x;
  var d = in_dist[idx];

  if (d == 0u) {
    out_dist[idx] = 0u;
    return;
  }

  if (x > 0u) { d = min(d, in_dist[idx - 1u] + 1u); }
  if (x + 1u < w) { d = min(d, in_dist[idx + 1u] + 1u); }
  if (y > 0u) { d = min(d, in_dist[idx - w] + 1u); }
  if (y + 1u < h) { d = min(d, in_dist[idx + w] + 1u); }
  out_dist[idx] = d;
}
`;

const OPEN_INIT_WGSL = /* wgsl */ `
struct DistParams {
  width: u32,
  height: u32,
  min_radius: u32,
};

@group(0) @binding(0) var<storage, read> in_dist: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_seeds: array<u32>;
@group(0) @binding(2) var<uniform> params: DistParams;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) {
    return;
  }
  let idx = gid.y * params.width + gid.x;
  if (in_dist[idx] >= params.min_radius) {
    out_seeds[idx] = (gid.x & 0xffffu) | ((gid.y & 0xffffu) << 16u);
  } else {
    out_seeds[idx] = 0xffffffffu;
  }
}
`;

const OPEN_JFA_WGSL = /* wgsl */ `
struct JfaParams {
  width: u32,
  height: u32,
  step: i32,
};

@group(0) @binding(0) var<storage, read> in_seeds: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_seeds: array<u32>;
@group(0) @binding(2) var<uniform> params: JfaParams;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) {
    return;
  }

  let w = i32(params.width);
  let h = i32(params.height);
  let x = i32(gid.x);
  let y = i32(gid.y);
  let idx = gid.y * params.width + gid.x;

  var best_seed = in_seeds[idx];
  var best_dist: u32 = 0xffffffffu;
  if (best_seed != 0xffffffffu) {
    let sx = i32(best_seed & 0xffffu);
    let sy = i32(best_seed >> 16u);
    best_dist = u32(abs(sx - x) + abs(sy - y));
  }

  for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
    let ny = y + dy * params.step;
    if (ny < 0 || ny >= h) { continue; }
    for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
      let nx = x + dx * params.step;
      if (nx < 0 || nx >= w) { continue; }
      let seed = in_seeds[u32(ny * w + nx)];
      if (seed != 0xffffffffu) {
        let sx = i32(seed & 0xffffu);
        let sy = i32(seed >> 16u);
        let d = u32(abs(sx - x) + abs(sy - y));
        if (d < best_dist) {
          best_dist = d;
          best_seed = seed;
        }
      }
    }
  }

  out_seeds[idx] = best_seed;
}
`;

const OPEN_RESOLVE_WGSL = /* wgsl */ `
struct GridParams {
  width: u32,
  height: u32,
};

@group(0) @binding(0) var<storage, read> in_indices: array<u32>;
@group(0) @binding(1) var<storage, read> in_seeds: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_indices: array<u32>;
@group(0) @binding(3) var<uniform> params: GridParams;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) {
    return;
  }
  let idx = gid.y * params.width + gid.x;
  let seed = in_seeds[idx];
  if (seed == 0xffffffffu) {
    out_indices[idx] = in_indices[idx];
  } else {
    let sx = seed & 0xffffu;
    let sy = seed >> 16u;
    out_indices[idx] = in_indices[sy * params.width + sx];
  }
}
`;

const RENDER_OUTPUTS_WGSL = /* wgsl */ `
struct GridParams {
  width: u32,
  height: u32,
};

@group(0) @binding(0) var<storage, read> region_ids: array<u32>;
@group(0) @binding(1) var<storage, read> color_indices: array<u32>;
@group(0) @binding(2) var<storage, read> palette_rgba: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_preview: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_template: array<u32>;
@group(0) @binding(5) var<uniform> params: GridParams;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) {
    return;
  }
  let x = gid.x;
  let y = gid.y;
  let w = params.width;
  let h = params.height;
  let idx = y * w + x;

  out_preview[idx] = palette_rgba[color_indices[idx]];

  let rid = region_ids[idx];
  let diff_right = (x + 1u < w) && (region_ids[idx + 1u] != rid);
  let diff_bottom = (y + 1u < h) && (region_ids[idx + w] != rid);
  if (diff_right || diff_bottom) {
    // Charcoal border RGB(70, 70, 70, 255)
    out_template[idx] = 0xff464646u;
  } else {
    out_template[idx] = 0xffffffffu;
  }
}
`;

let gpuStatePromise = null;

function makeComputePipeline(device, code) {
  const module = device.createShaderModule({ code });
  return device.createComputePipeline({
    layout: 'auto',
    compute: { module, entryPoint: 'main' },
  });
}

async function getGpuState() {
  if (!gpuStatePromise) {
    gpuStatePromise = (async () => {
      if (!navigator.gpu) {
        throw new Error('WebGPU is not supported in this browser.');
      }
      const adapter = await navigator.gpu.requestAdapter();
      if (!adapter) {
        throw new Error('No WebGPU adapter available.');
      }
      const device = await adapter.requestDevice();

      const sampler = device.createSampler({
        magFilter: 'linear',
        minFilter: 'linear',
        addressModeU: 'clamp-to-edge',
        addressModeV: 'clamp-to-edge',
      });

      return {
        device,
        sampler,
        upscalePipeline: makeComputePipeline(device, UPSCALE_WGSL),
        bilateralPipeline: makeComputePipeline(device, BILATERAL_WGSL),
        assignPipeline: makeComputePipeline(device, ASSIGN_WGSL),
        majorityPipeline: makeComputePipeline(device, MAJORITY_WGSL),
        distInitPipeline: makeComputePipeline(device, DIST_INIT_WGSL),
        distStepPipeline: makeComputePipeline(device, DIST_STEP_WGSL),
        openInitPipeline: makeComputePipeline(device, OPEN_INIT_WGSL),
        openJfaPipeline: makeComputePipeline(device, OPEN_JFA_WGSL),
        openResolvePipeline: makeComputePipeline(device, OPEN_RESOLVE_WGSL),
        renderOutputsPipeline: makeComputePipeline(device, RENDER_OUTPUTS_WGSL),
      };
    })();
  }
  return gpuStatePromise;
}

function makeUniform(device, u32Values) {
  const buf = device.createBuffer({
    size: 16,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(buf, 0, new Uint32Array(u32Values));
  return buf;
}

function dispatch2d(encoder, pipeline, entries, width, height) {
  const bindGroup = encoder._device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries,
  });
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8));
  pass.end();
}

/**
 * Runs Upscale -> Bilateral Smooth -> Palette Selection (WASM) ->
 * OKLab Pixel Assignment (GPU) -> Majority Filter (GPU) -> Morphological Opening (GPU).
 */
export async function runGpuStages(
  bitmap,
  upscaleFactor,
  blurAmount,
  selectPaletteFn,
  onProgress
) {
  const state = await getGpuState();
  const { device, sampler } = state;
  const srcWidth = bitmap.width;
  const srcHeight = bitmap.height;
  const dstWidth = srcWidth * upscaleFactor;
  const dstHeight = srcHeight * upscaleFactor;
  const byteSize = dstWidth * dstHeight * 4;
  const tempBuffers = [];

  const track = (buf) => {
    tempBuffers.push(buf);
    return buf;
  };
  const makeStorage = (extraUsage = 0) =>
    track(
      device.createBuffer({
        size: byteSize,
        usage: GPUBufferUsage.STORAGE | extraUsage,
      })
    );

  const srcTex = device.createTexture({
    size: [srcWidth, srcHeight, 1],
    format: 'rgba8unorm',
    usage:
      GPUTextureUsage.TEXTURE_BINDING |
      GPUTextureUsage.COPY_DST |
      GPUTextureUsage.RENDER_ATTACHMENT,
  });

  device.queue.copyExternalImageToTexture(
    { source: bitmap },
    { texture: srcTex },
    [srcWidth, srcHeight]
  );

  const upscaledBuf = makeStorage(GPUBufferUsage.COPY_SRC);
  const upscaleParamBuf = track(makeUniform(device, [dstWidth, dstHeight, 0, 0]));

  const encoder = device.createCommandEncoder();
  encoder._device = device;
  dispatch2d(
    encoder,
    state.upscalePipeline,
    [
      { binding: 0, resource: srcTex.createView() },
      { binding: 1, resource: sampler },
      { binding: 2, resource: { buffer: upscaledBuf } },
      { binding: 3, resource: { buffer: upscaleParamBuf } },
    ],
    dstWidth,
    dstHeight
  );

  let smoothedGpuBuf = upscaledBuf;
  if (blurAmount > 0) {
    onProgress('smooth');
    const radius = Math.min(5, Math.max(1, Math.ceil(blurAmount * 2.0)));
    const spatialDenom = 2.0 * blurAmount * blurAmount;
    const colorSigma = 28.0;
    const colorDenom = 2.0 * colorSigma * colorSigma;

    const smoothedBuf = makeStorage(GPUBufferUsage.COPY_SRC);
    const bilateralParamBuf = track(
      device.createBuffer({
        size: 32,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      })
    );
    const paramBytes = new ArrayBuffer(32);
    new Uint32Array(paramBytes)[0] = dstWidth;
    new Uint32Array(paramBytes)[1] = dstHeight;
    new Int32Array(paramBytes)[2] = radius;
    new Float32Array(paramBytes)[3] = spatialDenom;
    new Float32Array(paramBytes)[4] = colorDenom;
    device.queue.writeBuffer(bilateralParamBuf, 0, paramBytes);

    dispatch2d(
      encoder,
      state.bilateralPipeline,
      [
        { binding: 0, resource: { buffer: upscaledBuf } },
        { binding: 1, resource: { buffer: smoothedBuf } },
        { binding: 2, resource: { buffer: bilateralParamBuf } },
      ],
      dstWidth,
      dstHeight
    );
    smoothedGpuBuf = smoothedBuf;
  }

  const smoothedReadBuf = track(
    device.createBuffer({
      size: byteSize,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    })
  );
  encoder.copyBufferToBuffer(smoothedGpuBuf, 0, smoothedReadBuf, 0, byteSize);
  device.queue.submit([encoder.finish()]);

  await smoothedReadBuf.mapAsync(GPUMapMode.READ);
  const smoothedRgba = new Uint8Array(smoothedReadBuf.getMappedRange()).slice();
  smoothedReadBuf.unmap();

  // Select K palette colors from smoothedRgba (60k subsample on CPU), then assign & clean up on GPU.
  onProgress('quantize');
  const { selectedPaletteJson, colors } = selectPaletteFn(
    smoothedRgba,
    dstWidth,
    dstHeight
  );

  const paletteBuf = track(
    device.createBuffer({
      size: colors.length * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    })
  );
  const paletteData = new ArrayBuffer(colors.length * 16);
  const pF32 = new Float32Array(paletteData);
  const pU32 = new Uint32Array(paletteData);
  for (let i = 0; i < colors.length; i++) {
    const c = colors[i];
    pF32[i * 4 + 0] = c.lab[0];
    pF32[i * 4 + 1] = c.lab[1];
    pF32[i * 4 + 2] = c.lab[2];
    pU32[i * 4 + 3] =
      (c.rgb[0] & 0xff) |
      ((c.rgb[1] & 0xff) << 8) |
      ((c.rgb[2] & 0xff) << 16) |
      (255 << 24);
  }
  device.queue.writeBuffer(paletteBuf, 0, paletteData);

  const indicesA = makeStorage(GPUBufferUsage.COPY_SRC);
  const indicesB = makeStorage(GPUBufferUsage.COPY_SRC);
  const quantizedBuf = makeStorage(GPUBufferUsage.COPY_SRC);
  const assignParamBuf = track(
    makeUniform(device, [dstWidth, dstHeight, colors.length, 0])
  );
  const gridParamBuf = track(makeUniform(device, [dstWidth, dstHeight, 0, 0]));

  const postEncoder = device.createCommandEncoder();
  postEncoder._device = device;

  dispatch2d(
    postEncoder,
    state.assignPipeline,
    [
      { binding: 0, resource: { buffer: smoothedGpuBuf } },
      { binding: 1, resource: { buffer: paletteBuf } },
      { binding: 2, resource: { buffer: indicesA } },
      { binding: 3, resource: { buffer: quantizedBuf } },
      { binding: 4, resource: { buffer: assignParamBuf } },
    ],
    dstWidth,
    dstHeight
  );

  onProgress('cleanup');
  // 2 passes of 3x3 majority filter: indicesA -> indicesB -> indicesA
  dispatch2d(
    postEncoder,
    state.majorityPipeline,
    [
      { binding: 0, resource: { buffer: indicesA } },
      { binding: 1, resource: { buffer: indicesB } },
      { binding: 2, resource: { buffer: gridParamBuf } },
    ],
    dstWidth,
    dstHeight
  );
  dispatch2d(
    postEncoder,
    state.majorityPipeline,
    [
      { binding: 0, resource: { buffer: indicesB } },
      { binding: 1, resource: { buffer: indicesA } },
      { binding: 2, resource: { buffer: gridParamBuf } },
    ],
    dstWidth,
    dstHeight
  );

  let finalIndicesBuf = indicesA;
  if (upscaleFactor > 0) {
    const distParamBuf = track(
      makeUniform(device, [dstWidth, dstHeight, upscaleFactor, 0])
    );
    let distA = makeStorage();
    let distB = makeStorage();

    dispatch2d(
      postEncoder,
      state.distInitPipeline,
      [
        { binding: 0, resource: { buffer: indicesA } },
        { binding: 1, resource: { buffer: distA } },
        { binding: 2, resource: { buffer: distParamBuf } },
      ],
      dstWidth,
      dstHeight
    );

    for (let step = 1; step < upscaleFactor; step++) {
      dispatch2d(
        postEncoder,
        state.distStepPipeline,
        [
          { binding: 0, resource: { buffer: distA } },
          { binding: 1, resource: { buffer: distB } },
          { binding: 2, resource: { buffer: gridParamBuf } },
        ],
        dstWidth,
        dstHeight
      );
      [distA, distB] = [distB, distA];
    }

    let seedsA = makeStorage();
    let seedsB = makeStorage();
    dispatch2d(
      postEncoder,
      state.openInitPipeline,
      [
        { binding: 0, resource: { buffer: distA } },
        { binding: 1, resource: { buffer: seedsA } },
        { binding: 2, resource: { buffer: distParamBuf } },
      ],
      dstWidth,
      dstHeight
    );

    const maxDim = Math.max(dstWidth, dstHeight);
    let jfaStep = 1;
    while (jfaStep * 2 < maxDim) jfaStep *= 2;
    for (; jfaStep >= 1; jfaStep >>= 1) {
      const jfaParamBuf = track(
        makeUniform(device, [dstWidth, dstHeight, jfaStep, 0])
      );
      dispatch2d(
        postEncoder,
        state.openJfaPipeline,
        [
          { binding: 0, resource: { buffer: seedsA } },
          { binding: 1, resource: { buffer: seedsB } },
          { binding: 2, resource: { buffer: jfaParamBuf } },
        ],
        dstWidth,
        dstHeight
      );
      [seedsA, seedsB] = [seedsB, seedsA];
    }

    dispatch2d(
      postEncoder,
      state.openResolvePipeline,
      [
        { binding: 0, resource: { buffer: indicesA } },
        { binding: 1, resource: { buffer: seedsA } },
        { binding: 2, resource: { buffer: indicesB } },
        { binding: 3, resource: { buffer: gridParamBuf } },
      ],
      dstWidth,
      dstHeight
    );
    finalIndicesBuf = indicesB;
  }

  const indicesReadBuf = track(
    device.createBuffer({
      size: byteSize,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    })
  );
  const quantizedReadBuf = track(
    device.createBuffer({
      size: byteSize,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    })
  );
  postEncoder.copyBufferToBuffer(finalIndicesBuf, 0, indicesReadBuf, 0, byteSize);
  postEncoder.copyBufferToBuffer(quantizedBuf, 0, quantizedReadBuf, 0, byteSize);
  device.queue.submit([postEncoder.finish()]);

  await Promise.all([
    indicesReadBuf.mapAsync(GPUMapMode.READ),
    quantizedReadBuf.mapAsync(GPUMapMode.READ),
  ]);
  const colorIndices = new Uint32Array(indicesReadBuf.getMappedRange()).slice();
  const quantizedRgba = new Uint8Array(quantizedReadBuf.getMappedRange()).slice();
  indicesReadBuf.unmap();
  quantizedReadBuf.unmap();

  srcTex.destroy();
  for (const buf of tempBuffers) {
    buf.destroy();
  }

  return {
    width: dstWidth,
    height: dstHeight,
    smoothedRgba,
    quantizedRgba,
    colorIndices,
    selectedPaletteJson,
  };
}

/**
 * Renders the flat-color preview and the white+border template base on WebGPU.
 */
export async function renderOutputsOnGpu(
  regionIds,
  colorIndices,
  paletteRgba,
  width,
  height
) {
  const { device, renderOutputsPipeline } = await getGpuState();
  const byteSize = width * height * 4;
  const tempBuffers = [];
  const track = (b) => {
    tempBuffers.push(b);
    return b;
  };

  const regionBuf = track(
    device.createBuffer({
      size: byteSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    })
  );
  device.queue.writeBuffer(regionBuf, 0, regionIds);

  const indexBuf = track(
    device.createBuffer({
      size: byteSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    })
  );
  device.queue.writeBuffer(indexBuf, 0, colorIndices);

  const paletteBuf = track(
    device.createBuffer({
      size: Math.max(4, paletteRgba.byteLength),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    })
  );
  device.queue.writeBuffer(paletteBuf, 0, paletteRgba);

  const previewBuf = track(
    device.createBuffer({
      size: byteSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    })
  );
  const templateBuf = track(
    device.createBuffer({
      size: byteSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    })
  );
  const paramBuf = track(makeUniform(device, [width, height, 0, 0]));

  const encoder = device.createCommandEncoder();
  encoder._device = device;
  dispatch2d(
    encoder,
    renderOutputsPipeline,
    [
      { binding: 0, resource: { buffer: regionBuf } },
      { binding: 1, resource: { buffer: indexBuf } },
      { binding: 2, resource: { buffer: paletteBuf } },
      { binding: 3, resource: { buffer: previewBuf } },
      { binding: 4, resource: { buffer: templateBuf } },
      { binding: 5, resource: { buffer: paramBuf } },
    ],
    width,
    height
  );

  const previewReadBuf = track(
    device.createBuffer({
      size: byteSize,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    })
  );
  const templateReadBuf = track(
    device.createBuffer({
      size: byteSize,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    })
  );
  encoder.copyBufferToBuffer(previewBuf, 0, previewReadBuf, 0, byteSize);
  encoder.copyBufferToBuffer(templateBuf, 0, templateReadBuf, 0, byteSize);
  device.queue.submit([encoder.finish()]);

  await Promise.all([
    previewReadBuf.mapAsync(GPUMapMode.READ),
    templateReadBuf.mapAsync(GPUMapMode.READ),
  ]);
  const previewRgba = new Uint8Array(previewReadBuf.getMappedRange()).slice();
  const templateRgba = new Uint8Array(templateReadBuf.getMappedRange()).slice();
  previewReadBuf.unmap();
  templateReadBuf.unmap();

  for (const b of tempBuffers) {
    b.destroy();
  }

  return { previewRgba, templateRgba };
}
