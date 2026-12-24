# LMSupply Benchmarks

Performance benchmarks for LMSupply packages using [BenchmarkDotNet](https://benchmarkdotnet.org/).

## Running Benchmarks

```bash
cd benchmark/LMSupply.Benchmarks

# Run all benchmarks (Release mode required)
dotnet run -c Release

# Run specific benchmark class
dotnet run -c Release -- --filter *Embedder*
dotnet run -c Release -- --filter *Transcriber*
dotnet run -c Release -- --filter *Provider*

# List all available benchmarks
dotnet run -c Release -- --list flat
```

## Available Benchmarks

### TranscriberBenchmarks

Tests Whisper transcription performance:
- Model: `fast`, `default`
- Timestamps: enabled/disabled

### EmbedderBenchmarks

Tests text embedding performance:
- Model: `fast`, `default`
- Batch sizes: 1, 8, 32

### Generator options (`generator`)

Measures a GGUF model through `LocalGenerator` under `LlamaOptions` variants, so a server option is judged on
the launch LMSupply builds. It is not a BenchmarkDotNet suite: each variant starts one server and reports
llama-server's own timings, as medians over a set of prompts that all differ (an option that keeps state across
requests, such as n-gram speculative decoding, gains nothing from a repeated prompt).

```bash
dotnet run -c Release -- generator --model path/to/model.gguf \
    --variant auto --variant baseline \
    --variant kv-f16=TypeK:F16,TypeV:F16 \
    --variant fa-off=FlashAttention:false,TypeV:Auto \
    --variant ngram=SpeculativeDecoding:Ngram \
    --prompts 12 --max-tokens 256 --out results.csv
```

- `auto` loads with no `LlamaOptions`: what LMSupply picks for the host.
- Every other variant starts from `baseline`, `LlamaOptions.GetOptimalForHardware` for this model, and sets
  the listed `LlamaOptions` properties (`Property:Value`, comma-separated; `null` clears one).
- Columns: decode and prefill tokens per second, prompt time, load time, and the server process's peak
  resident memory. The resident memory includes the model file's mapped pages, grows with the pages a run
  touches (compare variants over the same prompts and token limit), and on GPUs with their own memory does
  not count what the GPU holds.

### Generator against llama-server by hand (`generator-direct`)

Compares `LocalGenerator` with the same GGUF file on a llama-server started by hand (the binary LMSupply itself runs) and called
with a plain `HttpClient`. Both servers are up at once, so the GPU must hold the model twice; the prompts go to each by turns.

```bash
dotnet run -c Release -- generator-direct --model path/to/model.gguf --prompts 24 --max-tokens 128 --out results.csv
```

- `lmsupply`: through the library, with its default sampling values and temperature 0.
- `direct-same-sampling`: by hand, with those same sampling values. The difference to `lmsupply` is the launch settings and the client.
- `direct`: by hand, with only the temperature set.
- Columns: the time to the first token and the tokens per second as the caller sees them, llama-server's own figures, and the
  time spent outside the server.

### Transcriber accuracy (`transcriber-wer`)

Transcribes recordings with a known transcript through `LocalTranscriber`, so the error rate is that of the file a load
picks and of this package's decoding, not of the original weights. Not a BenchmarkDotNet suite.

```bash
dotnet run -c Release -- transcriber-wer --manifest list.tsv --out results \
    --model entry --model default --model default:fp32 --language en --provider cpu --threads 4
python score_wer.py results/default.tsv                # English: Whisper's text normalizer, word error rate
python score_wer.py --characters results/default.tsv   # Korean: character error rate without spaces
```

- `list.tsv` has one recording per line: the audio path relative to the file, a tab, the transcript.
- Each model writes `results/<model>.tsv` as it goes: the reference, what was heard, and the time taken.
- `score_wer.py` prints the rate with a 95% bootstrap interval over the recordings.
- The figures in [docs/transcriber.md](../docs/transcriber.md) come from LibriSpeech `test-clean` and FLEURS `ko_kr` `test`.

### ProviderBenchmarks

Compares CPU vs GPU/Auto provider performance:
- Useful for diagnosing GPU utilization issues
- Shows performance difference between providers

## Output

Benchmark results are saved to the `BenchmarkResults` directory:
- `*.html` - Interactive HTML report
- `*.md` - Markdown report (GitHub compatible)
- `*.csv` - CSV data for analysis

## Example Output

```
|           Method | ModelAlias | UseTimestamps |      Mean |    StdDev |
|----------------- |----------- |-------------- |----------:|----------:|
| TranscribeAudio  |       fast |         False |  523.4 ms |  12.3 ms  |
| TranscribeAudio  |       fast |          True |  567.8 ms |  15.1 ms  |
| TranscribeAudio  |    default |         False |  891.2 ms |  23.4 ms  |
| TranscribeAudio  |    default |          True |  934.5 ms |  18.7 ms  |
```

## Running with GPU

### CUDA

```bash
dotnet run -c Release -p:EnableCuda=true
```

## Interpreting Results

- **Mean**: Average execution time
- **StdDev**: Standard deviation (lower = more consistent)
- **Allocated**: Memory allocated per operation

### GPU Performance Tips

1. Check "GPU Active" in setup output
2. Compare CPU vs GPU benchmark results
3. For small workloads, CPU may be faster due to data transfer overhead
4. GPU benefits increase with larger batch sizes
