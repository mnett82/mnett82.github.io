/* tslint:disable */
/* eslint-disable */

/**
 * Region segmentation, coverage-sorted palette, and label placements for GPU rendering.
 */
export class WasmOutput {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    readonly color_indices: Uint32Array;
    readonly labels_json: string;
    readonly manifest_json: string;
    readonly palette_rgba: Uint32Array;
    readonly region_ids: Uint32Array;
}

/**
 * Returns JSON metadata for all available built-in palettes.
 */
export function available_palettes(): string;

/**
 * Runs post-quantization region merging and label placement, returning data for GPU rendering.
 */
export function finish_paint_by_numbers(color_indices: Uint32Array | number[], width: number, height: number, min_region_size: number, selected_palette_json: string, upscale_factor: number, on_progress: any): WasmOutput;

/**
 * Selects the top `color_count` colors from `allowed_palette` using a subsample of `rgba_bytes`.
 */
export function select_palette_colors(rgba_bytes: Uint8Array | number[], width: number, height: number, color_count: number, palette_id: string): string;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_wasmoutput_free: (a: number, b: number) => void;
    readonly available_palettes: () => [number, number, number, number];
    readonly finish_paint_by_numbers: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: any) => [number, number, number];
    readonly select_palette_colors: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => [number, number, number, number];
    readonly wasmoutput_color_indices: (a: number) => [number, number];
    readonly wasmoutput_labels_json: (a: number) => [number, number];
    readonly wasmoutput_manifest_json: (a: number) => [number, number];
    readonly wasmoutput_palette_rgba: (a: number) => [number, number];
    readonly wasmoutput_region_ids: (a: number) => [number, number];
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
