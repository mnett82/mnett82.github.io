import init, {
  available_palettes,
  finish_paint_by_numbers,
  select_palette_colors,
} from './pkg/paint_by_numbers.js';
import { renderOutputsOnGpu, runGpuStages } from './gpu.js';

const wasmReady = init().then(() => {
  const palettes = JSON.parse(available_palettes());
  self.postMessage({ type: 'palettes', palettes });
});

async function rgbaToPngBuffer(rgba, width, height) {
  const canvas = new OffscreenCanvas(width, height);
  const ctx = canvas.getContext('2d');
  ctx.putImageData(
    new ImageData(new Uint8ClampedArray(rgba.buffer, rgba.byteOffset, rgba.byteLength), width, height),
    0,
    0
  );
  const blob = await canvas.convertToBlob({ type: 'image/png' });
  return blob.arrayBuffer();
}

async function drawTemplateAndEncodePng(templateRgba, labels, width, height) {
  const canvas = new OffscreenCanvas(width, height);
  const ctx = canvas.getContext('2d');
  ctx.putImageData(
    new ImageData(
      new Uint8ClampedArray(templateRgba.buffer, templateRgba.byteOffset, templateRgba.byteLength),
      width,
      height
    ),
    0,
    0
  );

  ctx.fillStyle = '#0f0f0f';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';

  for (const label of labels) {
    const fontSize = label.max_dist >= 28 ? 22 : label.max_dist >= 16 ? 15 : 10;
    ctx.font = `600 ${fontSize}px system-ui, -apple-system, sans-serif`;
    ctx.fillText(String(label.number), label.x + 0.5, label.y + 0.5);
  }

  const blob = await canvas.convertToBlob({ type: 'image/png' });
  return blob.arrayBuffer();
}

self.addEventListener('message', async (event) => {
  const { id, bytes, blur, colors, minRegionSize, paletteId, upscaleFactor } =
    event.data;
  try {
    await wasmReady;

    const sendProgress = (step) => self.postMessage({ id, type: 'progress', step });
    sendProgress('decode');
    const bitmap = await createImageBitmap(new Blob([bytes]));
    let gpuResult;
    try {
      gpuResult = await runGpuStages(
        bitmap,
        upscaleFactor,
        blur,
        (smoothedRgba, w, h) => {
          const selectedPaletteJson = select_palette_colors(
            smoothedRgba,
            w,
            h,
            colors,
            paletteId
          );
          const parsed = JSON.parse(selectedPaletteJson);
          return { selectedPaletteJson, colors: parsed.colors };
        },
        sendProgress
      );
    } finally {
      bitmap.close();
    }

    const output = finish_paint_by_numbers(
      gpuResult.colorIndices,
      gpuResult.width,
      gpuResult.height,
      minRegionSize,
      gpuResult.selectedPaletteJson,
      upscaleFactor,
      sendProgress
    );

    const regionIds = output.region_ids;
    const finalColorIndices = output.color_indices;
    const paletteRgba = output.palette_rgba;
    const labels = JSON.parse(output.labels_json);
    const manifest = JSON.parse(output.manifest_json);
    output.free();

    const { previewRgba, templateRgba } = await renderOutputsOnGpu(
      regionIds,
      finalColorIndices,
      paletteRgba,
      gpuResult.width,
      gpuResult.height
    );

    const [template, preview, smoothed, quantized] = await Promise.all([
      drawTemplateAndEncodePng(templateRgba, labels, gpuResult.width, gpuResult.height),
      rgbaToPngBuffer(previewRgba, gpuResult.width, gpuResult.height),
      rgbaToPngBuffer(gpuResult.smoothedRgba, gpuResult.width, gpuResult.height),
      rgbaToPngBuffer(gpuResult.quantizedRgba, gpuResult.width, gpuResult.height),
    ]);

    self.postMessage(
      {
        id,
        template,
        preview,
        smoothed,
        quantized,
        manifest,
      },
      [template, preview, smoothed, quantized]
    );
  } catch (err) {
    self.postMessage({
      id,
      error: err instanceof Error ? err.message : String(err),
    });
  }
});
