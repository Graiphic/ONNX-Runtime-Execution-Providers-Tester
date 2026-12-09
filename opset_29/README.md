<div style="font-family:Arial, sans-serif; line-height:1.6; max-width:900px; margin:auto; padding:20px;">

<p align="center">
  <img src="https://github.com/microsoft/onnxruntime/raw/main/docs/images/ONNX_Runtime_logo_dark.png" alt="ONNX Runtime Logo" width="320"/>
</p>

<h1>ONNX Runtime — EP Coverage (Opset 29)</h1>

<p>
  <a href="../">Campaign overview</a> · <a href="../COVERAGE.md">Coverage and input types</a> · <a href="../METHODOLOGY.md">Test methodology</a>
</p>

<h2>Model-opset compatibility</h2>

<p>
  The installed runtimes rejected this model opset at load time in the configurations below.
</p>

<table border="1" cellpadding="6" cellspacing="0">
  <thead>
    <tr><th>Execution Provider</th><th>ORT</th><th>Highest opset reported by ORT</th></tr>
  </thead>
  <tbody>
    <tr><td>CPU</td><td>1.32.0</td><td>28</td></tr>
    <tr><td>CUDA</td><td>1.32.0</td><td>28</td></tr>
    <tr><td>TensorRT</td><td>1.32.0</td><td>28</td></tr>
    <tr><td>DirectML</td><td>1.24.4</td><td>25</td></tr>
    <tr><td>OpenVINO CPU</td><td>1.24.1</td><td>25</td></tr>
  </tbody>
</table>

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
