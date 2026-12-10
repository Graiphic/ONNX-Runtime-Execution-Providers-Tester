<div style="font-family:Arial, sans-serif; line-height:1.6; max-width:900px; margin:auto; padding:20px;">

<p align="center">
  <img src="https://github.com/microsoft/onnxruntime/raw/main/docs/images/ONNX_Runtime_logo_dark.png" alt="ONNX Runtime Logo" width="320"/>
</p>

<h1>Welcome to the ONNX Runtime – Execution Provider Coverage Tester</h1>

<p>
  The <a href="https://github.com/Graiphic/ONNX-Runtime-Execution-Providers-Tester" target="_blank">Execution Provider Coverage Tester</a> measures operator coverage across <strong><a href="https://github.com/microsoft/onnxruntime" target="_blank">ONNX Runtime</a></strong> execution providers. <strong><a href="https://graiphic.io/" target="_blank">Graiphic</a></strong> maintains the open-source tester as part of <strong><a href="https://graiphic.io/download/" target="_blank">SOTA</a></strong>, its ONNX-based tools for LabVIEW.
</p>

<p>
  This repository contains the tester and the Windows inference campaign from <strong>2026-12-09</strong>.
</p>

<h2>🎯 Project Objectives</h2>
<ul>
  <li>Systematically test and report ONNX operator coverage per Execution Provider.</li>
  <li>Deliver up-to-date insights to guide industrial and academic ONNX Runtime adoption.</li>
  <li>Help developers, maintainers, and hardware vendors prioritize missing or broken operator support.</li>
</ul>

<h2>🧪 What’s Tested</h2>

<ul>
  <li>Minimal ONNX models exercise each operator on the execution providers listed in the opset dashboards.</li>
  <li>The overview shows where inference ran. Provider reports include numerical checks and individual outcomes.</li>
  <li>The typed campaign recorded <strong>38,446 fixture outcomes</strong> across <strong>15 provider/opset configurations</strong>. The reports include FP16, BF16 and other schema types.</li>
</ul>

<h2>📐 How’s Tested</h2>

<h3>Inference</h3>

<p>
  Each model declares its opset. ONNX Runtime profiles the target operator to confirm which provider ran it.
</p>

<a name="opset-dashboards" id="opset-dashboards"></a>

<p>
  <em>For detailed results and EP lists, see the per-opset dashboards.</em>
</p>

<ul>
  <li><a href="./opset_20/" target="_blank">opset_20</a></li>
  <li><a href="./opset_22/" target="_blank">opset_22</a></li>
  <li><a href="./opset_25/" target="_blank">opset_25</a></li>
  <li><a href="./opset_28/" target="_blank">opset_28</a></li>
  <li><a href="./opset_29/" target="_blank">opset_29</a></li>
</ul>

<p>
  <a href="./RESULTS.md">Detailed results</a> · <a href="./TYPED_RESULTS.md">Typed results and FP16/BF16 comparison</a> · <a href="./audit/TYPED_RECHECKS.md">Targeted rechecks</a> · <a href="./METHODOLOGY.md">Test methodology</a> · <a href="./COVERAGE.md">Coverage and input types</a> · <a href="./audit/">Model generation audit</a> · <a href="./repro/">Generator fixes and reproduction</a>
</p>

<h2>📊 Results at a Glance</h2>
<p><strong>Standard ONNX cases on the requested provider</strong> in the first inference pass. Each cell shows the number of cases with confirmed direct placement out of all listed cases.</p>
<table border="1" cellpadding="6" cellspacing="0">
  <thead>
    <tr><th>Execution Provider</th><th>ORT</th><th>20</th><th>22</th><th>25</th><th>28</th><th>29</th></tr>
  </thead>
  <tbody>
    <tr><td>CPU</td><td>1.32.0</td><td><a href="./opset_20/CPU/">175/196</a></td><td><a href="./opset_22/CPU/">168/196</a></td><td>—</td><td><a href="./opset_28/CPU/">161/203</a></td><td><a href="./opset_29/#model-opset-compatibility">Rejected</a></td></tr>
    <tr><td>CUDA</td><td>1.32.0</td><td><a href="./opset_20/NVIDIA%20-%20CUDA/">136/196</a></td><td><a href="./opset_22/NVIDIA%20-%20CUDA/">130/196</a></td><td>—</td><td><a href="./opset_28/NVIDIA%20-%20CUDA/">126/203</a></td><td><a href="./opset_29/#model-opset-compatibility">Rejected</a></td></tr>
    <tr><td>TensorRT</td><td>1.32.0</td><td><a href="./opset_20/NVIDIA%20-%20TensorRT/">129/196</a></td><td><a href="./opset_22/NVIDIA%20-%20TensorRT/">130/196</a></td><td>—</td><td><a href="./opset_28/NVIDIA%20-%20TensorRT/">130/203</a></td><td><a href="./opset_29/#model-opset-compatibility">Rejected</a></td></tr>
    <tr><td>DirectML</td><td>1.24.4</td><td><a href="./opset_20/Windows%20-%20DirectML/">144/196</a></td><td><a href="./opset_22/Windows%20-%20DirectML/">110/196</a></td><td><a href="./opset_25/Windows%20-%20DirectML/">96/198</a></td><td><a href="./opset_28/#model-opset-compatibility">Rejected</a></td><td><a href="./opset_29/#model-opset-compatibility">Rejected</a></td></tr>
    <tr><td>OpenVINO CPU</td><td>1.24.1</td><td><a href="./opset_20/Intel%20-%20OpenVINO%E2%84%A2/">0/196</a></td><td><a href="./opset_22/Intel%20-%20OpenVINO%E2%84%A2/">0/196</a></td><td><a href="./opset_25/Intel%20-%20OpenVINO%E2%84%A2/">0/198</a></td><td><a href="./opset_28/#model-opset-compatibility">Rejected</a></td><td><a href="./opset_29/#model-opset-compatibility">Rejected</a></td></tr>
  </tbody>
</table>

<p>“Rejected” means the runtime could not load that model opset. A dash marks a configuration outside the campaign.</p>

<p><a href="./RESULTS.md">ONNX core placement</a> · <a href="./MICROSOFT_RESULTS.md">Microsoft custom operator placement</a> · <a href="./TYPED_RESULTS.md">Typed results and FP16/BF16 comparison</a></p>

<p><img src="./providers-opset-22.png" alt="First-pass ONNX core placement by provider at model opset 22" /></p>

<p>The <a href="https://github.com/Graiphic/ONNX-Runtime-Execution-Providers-Tester/tree/22c6901b0af3dd62065ea70671d9197f5d2b2395/">historical Graiphic campaign</a> contains the earlier oneDNN and training results.</p>

<h2>🧭 Related Tools</h2>

<p>
  The <strong><a href="https://onnx.ai/backend-scoreboard/" target="_blank">ONNX Backend Scoreboard</a></strong> summarizes backend compliance using the ONNX backend test suite. The Execution Provider Coverage Tester also records device placement and fallback for individual operator fixtures.
</p>

<h2>🤝 Maintainer</h2>

<p>
  The <a href="https://github.com/Graiphic/ONNX-Runtime-Execution-Providers-Tester" target="_blank">original Execution Provider Coverage Tester</a> is maintained by <strong><a href="https://graiphic.io/" target="_blank">Graiphic</a></strong> as part of the <strong><a href="https://graiphic.io/download/" target="_blank">SOTA</a></strong> initiative.
</p>

<p style="margin-top:20px;">
  📬 <strong>Contact:</strong> <a href="mailto:contact@graiphic.io">contact@graiphic.io</a><br/>
  🌐 <strong>Website:</strong> <a href="https://graiphic.io/" target="_blank">graiphic.io</a><br/>
  🧠 <strong>Learn more about SOTA:</strong> <a href="https://graiphic.io/download/" target="_blank">graiphic.io/download</a>
</p>

</div>
