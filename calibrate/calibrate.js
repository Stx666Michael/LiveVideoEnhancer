(async () => {
  const VU = globalThis.__VU;
  const $ = (id) => document.getElementById(id);
  const s = await VU.loadSettings();
  const slider = $('v');
  if (+s.displayPeak > 0) slider.value = s.displayPeak;

  if (!matchMedia('(dynamic-range: high)').matches) {
    $('warn').textContent = 'This screen is not in HDR mode. On Windows, turn on Settings > System > Display > Use HDR; on a Mac, use a built-in XDR display or an HDR monitor.';
  }

  const canvas = $('c');
  const adapter = await navigator.gpu?.requestAdapter();
  const device = await adapter?.requestDevice();
  if (!device) { $('warn').textContent = 'WebGPU is not available in this browser.'; return; }
  const ctx = canvas.getContext('webgpu');
  ctx.configure({ device, format: 'rgba16float', colorSpace: 'display-p3', toneMapping: { mode: 'extended' }, alphaMode: 'opaque' });

  const code = `
struct U { v: f32, p0: f32, p1: f32, p2: f32 };
@group(0) @binding(0) var<uniform> u: U;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  return vec4f(p[i], 0.0, 1.0);
}
fn enc(x: f32) -> f32 { return select(1.055 * pow(x, 1.0 / 2.4) - 0.055, x * 12.92, x <= 0.0031308); }
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let p = pos.xy / 640.0;
  var lin = 0.0;
  if (all(p > vec2f(0.15)) && all(p < vec2f(0.85))) {
    lin = 32.0;                                   // well past any display's maximum
    let d = abs(p - vec2f(0.5));
    if ((d.x < 0.025 && d.y < 0.2) || (d.y < 0.025 && d.x < 0.2)) { lin = u.v; }
  }
  let e = enc(lin);
  return vec4f(e, e, e, 1.0);
}`;
  const module = device.createShaderModule({ code });
  const pipe = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module, entryPoint: 'vs' },
    fragment: { module, entryPoint: 'fs', targets: [{ format: 'rgba16float' }] },
  });
  const ubuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const bg = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: ubuf } }] });

  function draw() {
    const v = +slider.value;
    $('vo').textContent = `${v.toFixed(1)}× white`;
    device.queue.writeBuffer(ubuf, 0, new Float32Array([v, 0, 0, 0]));
    const enc = device.createCommandEncoder();
    const pass = enc.beginRenderPass({ colorAttachments: [{ view: ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
    pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.draw(3); pass.end();
    device.queue.submit([enc.finish()]);
  }
  slider.addEventListener('input', draw);
  $('save').addEventListener('click', async () => {
    await VU.saveSettings({ displayPeak: +slider.value });
    $('msg').textContent = `Saved: ${(+slider.value).toFixed(1)}× SDR white.`;
  });
  $('clear').addEventListener('click', async () => {
    await VU.saveSettings({ displayPeak: 0 });
    $('msg').textContent = 'Calibration removed.';
  });
  draw();
})();
