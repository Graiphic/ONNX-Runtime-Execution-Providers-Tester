<div style="font-family:Arial, sans-serif; line-height:1.6; max-width:900px; margin:auto; padding:20px;">

<p align="center">
  <img src="https://github.com/microsoft/onnxruntime/raw/main/docs/images/ONNX_Runtime_logo_dark.png" alt="ONNX Runtime Logo" width="320"/>
</p>

<h1>ONNX Runtime — EP Coverage (Opset 25)</h1>

<p>
  <a href="../">Campaign overview</a> · <a href="../COVERAGE.md">Coverage and input types</a> · <a href="../METHODOLOGY.md">Test methodology</a>
</p>

<h2>🧪 What’s Tested</h2>

<p>
  The typed campaign recorded <strong>5,336 fixture outcomes</strong> across <strong>2 execution providers</strong> at model opset 25.
</p>

<h2>📐 How’s Tested</h2>

<h3>Inference</h3>

<p>
  Minimal ONNX models check execution provider placement and compare outputs with reference values when available. The per-provider pages contain the original inference badges and link to typed fixtures, FP16/BF16 results and model evidence.
</p>

<h2>📦 EPs with results in this opset</h2>

<ul>
  <li><a href="./Intel%20-%20OpenVINO%E2%84%A2/" target="_blank">Intel - OpenVINO™</a> · <a href="./Intel%20-%20OpenVINO%E2%84%A2/TYPED_RESULTS.md">Typed results</a></li>
  <li><a href="./Windows%20-%20DirectML/" target="_blank">Windows - DirectML</a> · <a href="./Windows%20-%20DirectML/TYPED_RESULTS.md">Typed results</a></li>
</ul>

<h2>System / Versions</h2>

<ul>
  <li><strong>Test date:</strong> 2026-12-09</li>
  <li><strong>System:</strong> Windows x86-64, Python 3.12</li>
  <li><strong>CPU:</strong> Intel64 Family 6 Model 158 Stepping 13, GenuineIntel</li>
  <li><strong>GPU:</strong> NVIDIA GeForce RTX 2070</li>
  <li><strong>ONNX:</strong> 1.23.2</li>
  <li><strong>Model opset:</strong> 25</li>
  <li><strong>Runtime packages:</strong> <a href="../repro/">See provider environments</a></li>
</ul>

<p>
  Counts are from the original inference pass. Both tables use the same verdicts, and percentages use the number of cases listed in each domain.
  Returned outputs include validated and unverified cases. See the <a href="../METHODOLOGY.md#inference-verdicts">shared verdict legend</a>,
  <a href="../audit/TENSORRT_COVERAGE.md#worked-examples">TensorRT trace examples</a>, and
  <a href="../audit/REFERENCE_CONTROLS.md">separate numerical controls</a>.
</p>

<h3>ONNX Core Operators</h3>

<table border="1" cellpadding="6" cellspacing="0">
  <thead>
    <tr><th>Execution Provider</th><th>ORT</th><th>Listed</th><th>Returned outputs</th><th>SUCCESS</th><th>FALLBACK</th><th>MIXED</th><th>UNVERIFIED</th><th>UNKNOWN</th><th>FAIL</th><th>NOT TESTED</th><th>SKIPPED</th></tr>
  </thead>
  <tbody>
    <tr><td><a href="./Intel%20-%20OpenVINO%E2%84%A2/" target="_blank">Intel - OpenVINO™</a></td><td>1.24.1</td><td>198</td><td>176 (88.9%)</td><td>0 (0.0%)</td><td>49 (24.7%)</td><td>1 (0.5%)</td><td>4 (2.0%)</td><td>120 (60.6%)</td><td>19 (9.6%)</td><td>5 (2.5%)</td><td>0 (0.0%)</td></tr>
    <tr><td><a href="./Windows%20-%20DirectML/" target="_blank">Windows - DirectML</a></td><td>1.24.4</td><td>198</td><td>177 (89.4%)</td><td>94 (47.5%)</td><td>65 (32.8%)</td><td>2 (1.0%)</td><td>4 (2.0%)</td><td>10 (5.1%)</td><td>18 (9.1%)</td><td>5 (2.5%)</td><td>0 (0.0%)</td></tr>
  </tbody>
</table>

<h3>Microsoft Custom Operators</h3>

<p>The table includes the <a href="../audit/MICROSOFT_VALIDATION.md">Microsoft numerical reference replay</a>. Both operator tables use the same verdicts and listed-case denominator.</p>

<table border="1" cellpadding="6" cellspacing="0">
  <thead>
    <tr><th>Execution Provider</th><th>ORT</th><th>Listed</th><th>Returned outputs</th><th>SUCCESS</th><th>FALLBACK</th><th>MIXED</th><th>UNVERIFIED</th><th>UNKNOWN</th><th>FAIL</th><th>NOT TESTED</th><th>SKIPPED</th></tr>
  </thead>
  <tbody>
    <tr><td><a href="./Intel%20-%20OpenVINO%E2%84%A2/" target="_blank">Intel - OpenVINO™</a></td><td>1.24.1</td><td>107</td><td>55 (51.4%)</td><td>0 (0.0%)</td><td>31 (29.0%)</td><td>0 (0.0%)</td><td>10 (9.3%)</td><td>13 (12.1%)</td><td>45 (42.1%)</td><td>8 (7.5%)</td><td>0 (0.0%)</td></tr>
    <tr><td><a href="./Windows%20-%20DirectML/" target="_blank">Windows - DirectML</a></td><td>1.24.4</td><td>107</td><td>62 (57.9%)</td><td>1 (0.9%)</td><td>24 (22.4%)</td><td>0 (0.0%)</td><td>14 (13.1%)</td><td>21 (19.6%)</td><td>38 (35.5%)</td><td>8 (7.5%)</td><td>1 (0.9%)</td></tr>
  </tbody>
</table>

<a name="typed-coverage" id="typed-coverage"></a>

<h2>Typed Coverage</h2>

<p>
  <a href="./typed-inventory.json">Declared types and fixture gaps</a> · <a href="../TYPED_RESULTS.md">FP16 and BF16 comparison</a>
</p>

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
