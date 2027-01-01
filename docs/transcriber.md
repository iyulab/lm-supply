# LMSupply.Transcriber

Speech-to-text transcription using Whisper models with ONNX Runtime.

## Quick Start

```csharp
using LMSupply.Transcriber;

// Load the default model (Whisper Base)
var transcriber = await LocalTranscriber.LoadAsync("default");

// Transcribe audio file
var result = await transcriber.TranscribeAsync("audio.wav");
Console.WriteLine(result.Text);
Console.WriteLine($"Language: {result.Language}");
Console.WriteLine($"Duration: {result.DurationSeconds}s");
```

## Installation

```bash
dotnet add package LMSupply.Transcriber
```

## Features

- **Whisper Models**: OpenAI Whisper models optimized for ONNX Runtime
- **Multiple Sizes**: From tiny (39M) to large-v3 (1.5B) parameters
- **Multilingual**: Support for 99+ languages with auto-detection
- **Timestamps**: Segment-level timestamps (word-level timestamps are not produced)
- **Streaming**: Real-time transcription as audio is processed
- **Speaker diarization**: `Diarize = true` labels each segment with its speaker (`S1`, `S2`, …), locally (0.79.0+); `LocalSpeakerDiarizer` returns the speaker turns alone
- **Voice activity detection**: `LocalVoiceActivityDetector` returns the spans of a recording that hold speech (Silero VAD, 2.2 MB, on the CPU), to feed a recognizer only speech or to cut a long recording at its pauses
- **GPU Acceleration**: CUDA and CoreML support
- **Audio formats**: WAV, MP3, and Opus in WebM or Ogg — what a browser records with `MediaRecorder` (Chromium/Edge
  WebM/Opus, Firefox Ogg/Opus) — from a file path, a `Stream` or a `byte[]`; the container is recognised from its
  bytes. Decoding is managed code only (NLayer for MP3, Concentus for Opus). MP4/AAC (Safari, `.m4a`) is not decoded
  and throws `NotSupportedException`.

## Available Models

| Alias | Model | Parameters | Size | WER (published) | Description |
|-------|-------|------------|------|-----|-------------|
| `entry` | Whisper Tiny | 39M | ~150MB | 7.6% | Ultra-fast, lowest accuracy |
| `default` | Whisper Base | 74M | ~290MB | 5.0% | Balanced speed and accuracy |
| `balanced` | Whisper Small | 244M | ~970MB | 3.4% | Higher accuracy |
| `medium` | Whisper Medium | 769M | ~3GB | 3.1% | High quality |
| `frontier` | Whisper Large V3 | 1.5B | ~6GB | — | Highest accuracy |
| `turbo` | Whisper Large V3 Turbo | 809M | ~3GB | — | Large V3 with a small decoder: near its accuracy, several times faster |
| `turbo-ko` | Whisper Large V3 Turbo, tuned for Korean | 809M | ~3GB | — | Korean only |
| `english` | Whisper Base.en | 74M | ~290MB | 4.2% | Optimized for English |
| `parakeet-tdt` | Parakeet TDT 0.6B v3 (int8, NVIDIA/istupakov ONNX) | 600M | ~670MB | — | Conformer + Token-and-Duration Transducer, 25 European languages. No 30 s window, no autoregressive text decoder (no runaway repetition), no translation, no language-id output (`Language` is `"und"` unless hinted). Opt-in by alias only — `auto` never selects it |

WER is the word error rate on LibriSpeech test-clean (read English speech) that the
[Whisper paper](https://arxiv.org/abs/2212.04356) reports for the original weights with greedy decoding, which is how this
package decodes. It says nothing about other languages, and the quantized export a load downloads is not the one the paper
measured. A dash means the model's authors published no such figure.

### Measured word error rates

The files a load without options picks on a medium hardware tier, run on the CPU through `LocalTranscriber` and scored after
Whisper's English text normalization. English is LibriSpeech test-clean, Korean is FLEURS `ko_kr` test (character error rate).
Each row is a sample of the set, so read the interval, not the digit. The recordings are read speech; a meeting or a phone
call does worse.

| Model | Files | Set | Recordings | Error rate (95% interval) | Published |
|-------|-------|-----|-----------|---------------------------|-----------|
| `entry` | fp32 | English | 146 | 7.3% (5.8 – 8.7) | 7.6% |
| `entry:int8` | int8 | English | 437 | 12.5% (11.2 – 13.8) | 7.6% |
| `default` | int8 | English | 313 | 4.8% (4.1 – 5.6) | 5.0% |
| `english` | int8 | English | 277 | 4.0% (3.3 – 4.7) | 4.2% |
| `balanced` | int8 | English | 253 | 3.1% (2.5 – 3.7) | 3.4% |
| `turbo` | int8 | English | 60 | 2.2% (1.2 – 3.3) | — |
| `balanced` | int8 | Korean | 126 | 8.6% of characters (6.6 – 11.0) | — |
| `turbo` | int8 | Korean | 60 | 4.5% of characters (2.8 – 6.5) | — |
| `turbo-ko` | int8 | Korean | 60 | 7.8% of characters (5.4 – 10.4) | — |

Much of the Korean error is spelling, not hearing: the references write numbers in digits and foreign names in Latin letters,
and `turbo-ko` writes both in Hangul. On the 39 of the 60 recordings without either, `turbo` has 1.3% (0.6 – 2.3) and `turbo-ko`
1.9% (1.0 – 2.9). So read speech gives no reason to prefer `turbo-ko`; try both on your own recordings.

The int8 files of Whisper Tiny lose much of its accuracy, so `entry` loads the full-precision ones; `entry:int8` still
takes the smaller files. `benchmark/README.md` has the commands to repeat this.

## API Usage

### Basic Transcription

```csharp
// Transcribe from file
var result = await transcriber.TranscribeAsync("audio.wav");

// Transcribe from stream
using var stream = File.OpenRead("audio.wav");
var fromStream = await transcriber.TranscribeAsync(stream);

// Transcribe from byte array
var audioData = await File.ReadAllBytesAsync("audio.wav");
var fromBytes = await transcriber.TranscribeAsync(audioData);
```

### Streaming Transcription

```csharp
// Get segments as they're processed
await foreach (var segment in transcriber.TranscribeStreamingAsync("audio.wav"))
{
    Console.WriteLine($"[{segment.Start:F2}s - {segment.End:F2}s] {segment.Text}");
}
```

### Transcription Options

```csharp
var options = new TranscribeOptions
{
    Language = "en",        // Force specific language (null: identified from the first 30 s, see below)
    Translate = true,       // Translate to English
    WordTimestamps = true,  // Segment timestamps: the model places segment boundaries
    InitialPrompt = "Technical discussion about AI" // Guide transcription style
};

var result = await transcriber.TranscribeAsync("audio.wav", options);
```

### Language auto-detection

With `Language = null` (the default) the transcriber runs Whisper's language-identification step on
the first 30-second window — one decoder step prompted with `<|startoftranscript|>` alone, argmax
over the language tokens — and uses that language for every window of the file. The result reports
what was found:

```csharp
var result = await transcriber.TranscribeAsync("meeting.wav");
Console.WriteLine($"{result.Language} (p={result.LanguageProbability:F2})"); // e.g. "ko (p=0.97)"
```

A hint (`Language = "ko"`) skips the step and leaves `LanguageProbability` null. The hint is checked before anything
is decoded: a code (`"ko"`), an English name (`"korean"`) or a code with a region (`"ko-KR"`) is accepted and
`result.Language` reports the code; null, an empty string and white space all mean no hint, so the language is identified; any
other value — `"kor"`, `"xx"` — throws an `ArgumentException` that lists the codes Whisper decodes, and so does a code the
chosen model does not transcribe (`"en"` for `turbo-ko`, `"ko"` for an English-only or a Parakeet model). A hint is never
dropped silently. English-only
models (`*.en`) have no language tokens and always report `en`. Before v0.58.0 the step did not
exist — the prompt simply omitted the language token, which decoded non-English audio as English.

### Long audio

Audio longer than 30 seconds is decoded window by window, and a window does not advance by a fixed
30 seconds. Each window starts where the previous window's last complete segment ended, so speech cut
by a window boundary — or skipped because the decoder closed its last segment and stopped — is decoded
again, whole, in the next window. This is Whisper's long-form seek; it needs timestamp tokens, so long
audio decodes with them even when `WordTimestamps` is false. It costs a few extra seconds of audio per
window. Before v0.68.2 windows advanced by a fixed 30 seconds and the speech just before each boundary
could be lost.

Trailing audio shorter than 500 ms after the last window is not decoded on its own: zero-padded to a
full window it is mostly silence, and Whisper hallucinates text into silence.

A window shorter than 30 seconds — the last one, which usually starts at a seek point — is zero-padded
to 30 seconds, but no timestamp is placed past its real audio: every segment ends at or before the end
of the input. Before v0.68.3 a decode that went astray over the padding (most often under a language
hint that does not match the speech) could close segments several seconds past the end.

### Initial prompt

`InitialPrompt` is text the model reads as what came before the audio. Use it for names, terms and
spelling the transcript should follow — the standard way to raise recognition of proper nouns and jargon:

```csharp
var options = new TranscribeOptions { InitialPrompt = "Attendees: Meena, Joon. Agenda: Q3 OKRs." };
```

It is encoded with the model's BPE merges and placed before the start-of-transcript token behind
`<|startofprev|>`, as Whisper does, for every 30-second window; only its last 223 tokens are used. It
guides rather than forces: the audio still decides. Before v0.64.0 the option was accepted and ignored.

A prompt can also make the model leave a sentence out, and nothing in the text says so. Every window is
therefore decoded a second time without the prompt, and that text is used only if it holds clearly more;
otherwise the prompted text stays. The same goes for a window the prompt makes the model write without
timestamps, when more audio follows: the next window would start at the wrong place. In a window written
without the prompt, the prompt does not guide the words. The second decode
reuses the encoder's output; with Whisper Base on the CPU a call with a prompt takes about twice as long as one without.

### Temperature and fallback

Each 30-second window is first decoded at `Temperature` — 0 (the default) is greedy, above 0 samples
from the token distribution. When the result looks like a failure, the window is decoded again at a
temperature raised by `TemperatureIncrementOnFallback`, up to 1.0 — Whisper's reference fallback:

- **too repetitive**: its text compresses above `CompressionRatioThreshold` (2.4), the typical shape of
  a hallucination loop;
- **too unsure**: its tokens average below `LogProbThreshold` (-1.0) log-probability.

A window whose no-speech probability is above `NoSpeechThreshold` (0.6) holds no speech: it is not
decoded again and nothing is written for it, so noise and silence do not come back as words, and the
language is taken from the first window that holds speech. On Whisper Base and Small, noise and digital
silence measure above 0.6, and speech below 0.1, three quiet seconds in a window of noise included. Set
the threshold above 1 to keep such windows; `TranscriptionSegment.NoSpeechProb` gives the value.

The first attempt that passes is kept. When none
passes, the best one is: an attempt that is not too repetitive before one that is, then the highest
average log-probability, then the earlier. Segments of the kept attempt still above
`CompressionRatioThreshold` are dropped.

```csharp
var options = new TranscribeOptions
{
    TemperatureIncrementOnFallback = 0f,  // decode every window once (fastest, no retries)
    LogProbThreshold = null               // judge windows by compression ratio only
};
```

A sampled decode — above temperature 0, or a fallback — draws differently on each call, so audio
without clear speech, whose windows fall back, can read differently from one call to the next. Set
`Seed` to make every call with the same audio and options give the same text:

```csharp
var seeded = await transcriber.TranscribeAsync("audio.wav", new TranscribeOptions { Seed = 1234 });
```

Beam search is not offered: the decoder is greedy (or sampling, above temperature 0). Before v0.64.0
`BeamWidth` existed but nothing read it, and `Temperature` changed nothing.

### Leaving out lines nobody said

A model can be sure of a sentence nobody said, typically a closing line over the music or noise after the last
word; its no-speech probability is then near 0. `SpeechOnly = true` leaves such segments out: voice activity detection
(Silero VAD, MIT, 2.2 MB, on the CPU, about 1-3 s for a 140 s recording) runs over the recording, and a segment is left
out when less than half a second and less than a quarter of it is speech, and the speech at it is also too short to say its
text. `[Music]` and the like go with it. In five recordings of news and meetings,
as they are, 20 dB quieter under noise, and followed by 25 s of noise, with Whisper Base, Small and Turbo, this left out
13 of 801 segments, all of them written over music or noise.

In a dialogue it also loses words that were said, mostly short answers such as «No.» or «Yeah.»: the detector does not hear
all of them. In eight recordings of one speaker each from medical consultations (CC BY 4.0, 72 minutes, much of it silence), with the text a
person wrote down to compare:

| Left out | `default` | `parakeet-tdt` |
|---|---|---|
| segments that were said | 18 of 500 | 14 of 380 |
| segments nobody said, or badly misheard | 26 of 59 | 5 of 24 |

Where a lost «No.» matters, read `LeftOutSegments` before you rely on the filter. It
is off by default; the detector is downloaded on the first call that asks for it (`LocalVoiceActivityDetector.DownloadAsync`
fetches it ahead).

```csharp
var clean = await transcriber.TranscribeAsync("news.wav", new TranscribeOptions { SpeechOnly = true });
foreach (var segment in clean.LeftOutSegments)   // what the filter took out: times, text, AvgLogProb
    Console.WriteLine($"left out: {segment}");
```

`TranscribeStreamingAsync` passes over such segments silently. In a `ModelLifecycle` the detector is
`VoiceActivityArtifacts` (kind `"voice-activity"`, id `"default"`): its own status, download and delete.

### Speaker diarization

`Diarize = true` labels every segment with the speaker who said it — `TranscriptionSegment.Speaker` is `"S1"`,
`"S2"`, … in speaking order, stable within one recording. A label names a voice, not a person; mapping labels to names
is yours.

```csharp
var result = await transcriber.TranscribeAsync("meeting.wav", new TranscribeOptions
{
    Diarize = true,
    MaxSpeakers = 5          // optional: at most the attendees; the count is still estimated
});

foreach (var segment in result.Segments)
    Console.WriteLine($"{segment.Speaker}: {segment.Text}");
```

It runs locally, on both Whisper and Parakeet models, with two small models fetched on first use into the same
cache and under the same `DisableAutoDownload` rule as the transcription model: pyannote segmentation-3.0 (MIT,
~6 MB) and a WeSpeaker ResNet34 speaker embedding (CC-BY-4.0, ~27 MB). The pipeline is pyannote's:
- 10-second windows with a 1-second step, each yielding up to three local speakers;
- one voice embedding per window and speaker;
- complete-linkage clustering on cosine distance, with pyannote's small-cluster rule: a cluster of a few stray
  windows (fewer than 12, or a tenth of the embeddings on a short recording) is not a speaker of its own and joins
  the nearest large one;
- each segment takes the speaker whose turns overlap it most.

- **`MaxSpeakers`** / **`MinSpeakers`** (0.89.0+) — bounds on the estimate. When you know how many people *could*
  speak (a meeting's attendees), set `MaxSpeakers`: a recording with fewer voices keeps its own count.
- **`NumSpeakers`** — forces an exact count and overrides the three options above. Set it only when you know exactly
  how many voices are in the recording: with fewer distinct voices, one is split to reach it; when the audio cannot
  yield that many, you get the nearest count it can.
- **`SpeakerThreshold`** — the cosine-distance cut for the estimate (default 0.4 since 0.89.0; 0.5 before). Smaller
  finds more speakers, larger fewer. Tune it on your own recordings if voices merge or split.
- A recording of 10 seconds or less goes through the same clustering, so the options above apply to it too (0.89.0+).
- With Whisper, segments follow speech (timestamp tokens are turned on) rather than 30-second windows.
- At most two speakers are detected at the same instant. A segment in which the speaker changes takes the one who
  talks longer in it.
- It needs the whole recording, so `TranscribeStreamingAsync` rejects `Diarize` (`NotSupportedException`).

**Fetching the pair ahead** (0.82.0+). By default the pair downloads on the first `Diarize = true` call. Where downloads
may happen only at a known step (an install or consent screen, an offline machine prepared ahead), fetch it with the
transcription model instead:

```csharp
// Install step: one load fetches the transcription model and the diarization pair through the same progress.
var install = new TranscriberOptions { PreloadDiarization = true };
await using (await LocalTranscriber.LoadAsync("default", install, new Progress<DownloadProgress>(p =>
    Console.WriteLine($"{p.FileName}: {p.BytesDownloaded}/{p.TotalBytes}"))))
{
}

// Later, without a request: diarize only when the pair is on disk.
var diarize = await LocalTranscriber.IsDiarizationDownloadedAsync();
Console.WriteLine($"Diarization models ({LocalTranscriber.DiarizationDownloadSizeBytes / 1_000_000} MB) cached: {diarize}");
```

- `PreloadDiarization` obeys `DisableAutoDownload`: with downloads disabled and the pair not cached, the load fails
  (`ModelNotFoundException`) the way a missing transcription model does — not later, in the middle of a transcription.
- `IsDiarizationDownloadedAsync` reads only `CacheDirectory` from the options, makes no request and writes nothing. It
  is true when a diarized call would open both files without a download.
- `DiarizationDownloadSizeBytes` is the pair's size as the repositories list it (32.5 MB), for a consent screen.
- `GetDownloadSizeBytesAsync(options)` (0.86.0+) is the model's part of a first `LoadAsync` with the same options: the files
  the load picks — the quantization from `QuantizationHint` (or a `:int8` qualifier), otherwise this machine's hardware
  tier — plus the pair when `PreloadDiarization` is set. It reads the repository listing once (cached for a day and
  reused by the load) and downloads nothing; a model on local disk adds 0. It does **not** count the native ONNX Runtime
  package a first load also provisions once per host (about 160 MB for the CPU package of 1.31.0): the whole first-run
  figure is `new TranscriberArtifacts(options).GetRemainingDownloadAsync(id)` — `ModelBytes`, `RuntimeBytes` and their
  sum `TotalBytes`. `TranscriberModelInfo.SizeBytes` is the full-precision export's size and is **not** what a load
  downloads: for `default` it says 290 MB, while which export a load takes depends on the machine's hardware tier — the
  full-precision files (about 295 MB) on a high or ultra tier (seen on Apple Silicon), the int8 pair (about 81 MB) on a medium
  tier, a smaller one still on a low tier. Ask `GetDownloadSizeBytesAsync` rather than assuming one.

```csharp
var install = new TranscriberOptions { PreloadDiarization = true };
long modelBytes = await LocalTranscriber.GetDownloadSizeBytesAsync(install);        // the model's files
var first = await new TranscriberArtifacts(install).GetRemainingDownloadAsync("default");
long? whole = first.TotalBytes;                                                       // model + runtime: the consent figure
```
- `IsModelDownloadedAsync(options)` (0.93.0+) answers whether that load would open cached files only: every file it
  picks (same alias, qualifier and quantization as `GetDownloadSizeBytesAsync`) is on disk at the length the
  repository lists, and none is a Git LFS pointer. It makes no request and loads nothing. A repository directory
  without its files, a partial file, or a cache that never listed the repository is `false`; a model on local disk is
  `true`. The diarization pair is not part of the answer — `IsDiarizationDownloadedAsync` answers for it.
- The load's `progress` reports one sequence per model: the transcription model's files, then the two diarization
  files. (Before 0.82.0 `LoadAsync` accepted `progress` but never passed it to the download.)
- In a `ModelLifecycle`, the pair is `DiarizationArtifacts` (kind `"diarization"`, id `"default"`): its own status,
  download (shared and cancellable like any kind's) and delete. `TranscriberArtifacts` covers the transcription model
  only, whatever `PreloadDiarization` says, so a cached model reads as available before the pair is installed.
- `LocalTranscriber.Pool` keys models by id only: a pooled model that was loaded without `PreloadDiarization` is
  returned as is, and its pair loads on the first diarized call.

#### Who spoke when, without transcribing

`LocalSpeakerDiarizer` runs the same diarization on a recording and returns the speaker turns, with no transcription
model loaded. The audio goes in whole — a path, a stream or bytes in any container the library decodes (WAV, MP3,
Opus …); the sample rate is read from the container.

```csharp
await using var diarizer = await LocalSpeakerDiarizer.LoadAsync();

var result = await diarizer.DiarizeAsync("meeting.wav", new DiarizeOptions { MaxSpeakers = 5 });

Console.WriteLine($"{result.SpeakerCount} speakers in {result.DurationSeconds:F0} s");
foreach (var turn in result.Turns)
    Console.WriteLine($"{turn.Speaker}: {turn.Start:F1}-{turn.End:F1} s");
```

- A `SpeakerTurn` is `(Start, End, Speaker)` in seconds from the start of the recording, ordered by start. `Speaker` is
  the same label a diarized transcription gives its segments (`"S1"`, `"S2"`, … in speaking order), so the two outputs
  of one recording line up. Turns of different speakers may overlap (at most two at one instant); a recording with no
  speech gives no turns.
- `DiarizeOptions` carries `NumSpeakers`, `MinSpeakers`, `MaxSpeakers` and `SpeakerThreshold` with the meaning and
  defaults described above. A setting out of range throws `ArgumentOutOfRangeException` before the audio is read; audio
  that is empty or no readable format throws `InvalidDataException`.
- The models are the same pair and the same cache. `LocalSpeakerDiarizer.IsDownloadedAsync` (no request, writes
  nothing), `DownloadAsync` (fetch without loading) and `DownloadSizeBytes` (32.5 MB) serve an install or consent step;
  `SpeakerDiarizerOptions.DisableAutoDownload` refuses a download.
- On the CPU the windows of a recording run in parallel, one thread each: half the logical processors, at most 16, or
  `SpeakerDiarizerOptions.ThreadCount` (`TranscriberOptions.ThreadCount` for `Diarize = true`). Each takes about 10 MB
  while it runs. The turns do not depend on the number. An 87 s recording takes about 8 s with 16 and about 60 s of CPU
  time with any number, so `ThreadCount = 1` takes about as long as the recording. The number holds for each call:
  concurrent calls each use it.
- One loaded diarizer serves concurrent calls. The recording is decoded into memory, so very long recordings take
  memory in proportion to their length (16 kHz mono floats: about 3.8 MB a minute).
- There is no overload for raw samples: decode or resample to a container first (a WAV header is enough) — the input
  contract stays one thing, whatever the caller's pipeline holds.

#### Where speech is, without transcribing

`LocalVoiceActivityDetector` finds the spans of a recording that hold speech — what to hand a recognizer, or what to keep of
a recording. The input is the same as above: a path, a stream or bytes in any container the library decodes.

```csharp
await using var detector = await LocalVoiceActivityDetector.LoadAsync();

var result = await detector.DetectAsync("meeting.wav", new VadOptions
{
    MinSilenceDuration = TimeSpan.FromMilliseconds(500),   // a pause this long ends a span
    MaxSpeechDuration = TimeSpan.FromSeconds(30),           // cut longer runs, for a 30 s recognizer window
});

Console.WriteLine($"{result.SpeechSeconds:F0} s of speech in {result.DurationSeconds:F0} s");
foreach (var span in result.Segments)
    Console.WriteLine($"{span.Start:F1}-{span.End:F1} s");
```

- A `SpeechSegment` is `(Start, End)` in seconds on the recording's own time axis, ordered by start and not overlapping; a
  recording with no speech gives none. The model is Silero VAD (MIT, about 2.2 MB), fetched on first use into the shared
  cache and run on the CPU unless `VoiceActivityDetectorOptions.Provider` names another provider (`Auto` means the CPU
  here: the model is small and read one 32 ms window at a time).
- `VadOptions` carries the settings of Silero's reference utility with its defaults: `Threshold` (0.5; speech ends only
  once the probability has fallen 0.15 below it, so a wavering value does not cut a span), `MinSpeechDuration` (250 ms),
  `MinSilenceDuration` (100 ms — raise it to get turns instead of phrases), `SpeechPadding` (30 ms on each side; spans
  whose paddings meet share the gap) and `MaxSpeechDuration` (none; a longer run is cut at its latest pause of about
  100 ms or more, else at the limit). A setting out of range throws `ArgumentOutOfRangeException` before the audio is
  read; audio that is empty or no readable format throws `InvalidDataException`.
- `LocalVoiceActivityDetector.IsDownloadedAsync` (no request, writes nothing), `DownloadAsync` and `DownloadSizeBytes`
  serve an install or consent step; `VoiceActivityDetectorOptions.DisableAutoDownload` refuses a download. One loaded
  detector serves concurrent calls, and the recording is decoded into memory like the diarizer's. It runs on one thread
  unless `ThreadCount` says otherwise; more do not make it faster.
- This finds speech; it does not remove noise, and transcription does not use it — pass a transcriber the spans you want
  read. The model can take music or singing for speech; raise `Threshold` to be stricter.

### Model Configuration

```csharp
var options = new TranscriberOptions
{
    Provider = ExecutionProvider.Cuda,  // Use GPU
    CacheDirectory = "/custom/cache",   // Custom cache location of the model files (the native runtime has its own — see below)
    ThreadCount = 4                     // CPU threads
};

var transcriber = await LocalTranscriber.LoadAsync("balanced", options);
```

`CacheDirectory` moves the model files. The native ONNX Runtime package (about 160 MB for the CPU package) is provisioned once
per host into the library's runtime cache, which only the `LMSUPPLY_CACHE_DIR` environment variable relocates (or
`RuntimeManagerOptions.RuntimeDirectory`, for a host that ships its own runtime); a host that confines the library's writes
to one folder sets both.

## Working with Results

### TranscriptionResult

```csharp
var result = await transcriber.TranscribeAsync("audio.wav");

// Full transcribed text
Console.WriteLine(result.Text);

// Detected language with confidence
Console.WriteLine($"Language: {result.Language} ({result.LanguageProbability:P0})");

// Audio and processing metrics
Console.WriteLine($"Audio Duration: {result.DurationSeconds:F2}s");
Console.WriteLine($"Processing Time: {result.InferenceTimeMs:F0}ms");
Console.WriteLine($"Real-time Factor: {result.RealTimeFactor:F1}x");
```

### Working with Segments

```csharp
foreach (var segment in result.Segments)
{
    // Formatted timestamp output
    Console.WriteLine(segment.ToString());
    // Output: [00:05.50 --> 00:08.30] Hello, welcome to our podcast.

    // Access segment properties
    Console.WriteLine($"ID: {segment.Id}");
    Console.WriteLine($"Start: {segment.Start}s");
    Console.WriteLine($"End: {segment.End}s");
    Console.WriteLine($"Duration: {segment.Duration}s");
    Console.WriteLine($"Text: {segment.Text}");

    // Quality metrics
    Console.WriteLine($"Avg Log Prob: {segment.AvgLogProb}");
    Console.WriteLine($"No Speech Prob: {segment.NoSpeechProb}");
}
```

`Start` and `End` are seconds from the start of the audio you passed in, on one clock across the whole
file: long audio is decoded in 30-second windows, and each window's segments are shifted by where that
window starts. They line up with anything else measured from the same start — video frame times, a
speaker diarization track. For audio cut out of a longer recording, add the clip's own offset.

What `End` means depends on the mode. With `WordTimestamps = true` the model places segment boundaries
and a segment ends where its speech stops. In the default mode (no timestamps) audio of up to 30 seconds
yields one segment that ends at the end of the audio — where the input stops, not where the speech in it
stops. Longer audio is segmented by timestamps either way (see [Long audio](#long-audio)). Request
timestamps when you need to know where speech ends.

### Word-Level Timestamps

Not produced. Despite its name, `WordTimestamps = true` gives **segment**-level timestamps, and
`TranscriptionSegment.Words` is always null: word timing needs cross-attention alignment (dynamic time
warping), which the transcriber does not implement. For word timing use a tool built for it, such as
whisper-timestamped or faster-whisper.

## Microsoft.Extensions.AI

`model.AsSpeechToTextClient()` returns a `LocalSpeechToTextClient`, an `ISpeechToTextClient` over a loaded transcriber, so a
library that takes the standard contract uses a local Whisper or Parakeet model with no adapter of its own. Microsoft marks
that contract experimental (`MEAI001`), and so is the client: suppress the same diagnostic where you use it. The client does
not own the model.

- **Input** is a stream holding a whole encoded recording (WAV, MP3, Opus, ...); its sample rate is read from the container, so
  `SpeechToTextOptions.SpeechSampleRate` is not used.
- **Options**: `SpeechLanguage` is the language hint. `TextLanguage` may be the speech language, or English, which turns on
  Whisper's translation to English; any other text language throws `NotSupportedException`. `ModelId`, when set, must name the
  loaded model. Speaker labelling, an initial prompt and the other decoding controls have no standard name: return a
  `TranscribeOptions` from `RawRepresentationFactory` and it is used as it is, with the standard options applied over it.
  Without one the client asks for segment timestamps, so a recording longer than one 30-second window comes back as
  segments that follow the speech.
- **Response**: one `TextContent` per segment, in order (`response.Text` reads as the transcript). Each carries its place on the
  recording's time axis and its speaker (a label such as `"S1"`, stable within the recording, when `Diarize` was asked for) in
  `AdditionalProperties`, under `LocalSpeechToTextClient.SegmentStartSecondsKey`, `SegmentEndSecondsKey` and `SpeakerKey`. The
  response carries the model id, the span of the segments, and under `LanguageKey`, `LanguageProbabilityKey` and
  `DurationSecondsKey` the language, how sure the identification was (absent when a hint was given) and the recording's
  length. Word-level times are not available.
- **Streaming**: `GetStreamingTextAsync` transcribes the recording whole and yields its segments in order, one update each;
  it is the standard shape for a caller that handles segments one by one, not a way to get text before the model has finished.

```csharp
using Microsoft.Extensions.AI;

#pragma warning disable MEAI001 // Microsoft.Extensions.AI marks its speech-to-text contract experimental

await using var model = await LocalTranscriber.LoadAsync("default");
ISpeechToTextClient client = model.AsSpeechToTextClient();

await using var audio = File.OpenRead("meeting.wav");
var response = await client.GetTextAsync(audio, new SpeechToTextOptions
{
    SpeechLanguage = "en",
    RawRepresentationFactory = _ => new TranscribeOptions { Diarize = true, MaxSpeakers = 4 },
});

foreach (var segment in response.Contents.OfType<TextContent>())
{
    var properties = segment.AdditionalProperties!;
    Console.WriteLine($"[{properties[LocalSpeechToTextClient.SegmentStartSecondsKey]:F1}s] " +
        $"{properties[LocalSpeechToTextClient.SpeakerKey]}:{segment.Text}");
}
```

## Model Selection

### Query Available Models

```csharp
// List available aliases
foreach (var alias in LocalTranscriber.GetAvailableModels())
{
    Console.WriteLine(alias);
}

// Get detailed model information
foreach (var model in LocalTranscriber.GetAllModels())
{
    Console.WriteLine($"{model.AliasName}: {model.DisplayName}");
    Console.WriteLine($"  Parameters: {model.ParametersM}M");
    Console.WriteLine($"  Published WER: {model.WerLibriSpeech?.ToString() ?? "none"}");
    Console.WriteLine($"  Multilingual: {model.IsMultilingual}");
}
```

### Load by HuggingFace ID

You can use any Whisper ONNX model from HuggingFace by its full ID:

```csharp
// Use any Whisper ONNX model from HuggingFace
var whisperSmall = await LocalTranscriber.LoadAsync("onnx-community/whisper-small");
var whisperBase = await LocalTranscriber.LoadAsync("openai/whisper-base");
var distilSmall = await LocalTranscriber.LoadAsync("distil-whisper/distil-small.en");
```

The model repository must contain ONNX files (`encoder.onnx`, `decoder.onnx`) in the `onnx/` subfolder.

## Audio Format Support

Supported audio formats (decoded by managed code only — NAudio for WAV, NLayer for MP3, Concentus for Opus):
- WAV (recommended)
- MP3
- Opus in WebM or Ogg (what a browser records with `MediaRecorder`)

MP4/AAC (`.m4a`, Safari recordings) is not decoded and throws `NotSupportedException` with the advice to record WebM/Opus or
Ogg/Opus, or to convert to WAV; FLAC and Ogg Vorbis are not decoded either.

Audio with no bytes at all (a 0-byte file, an empty stream or array) throws an `InvalidDataException` that says it is empty.

Audio is automatically:
- Resampled to 16kHz
- Converted to mono
- Normalized to float samples

## Performance Tips

### Model Selection

```csharp
// For real-time applications (fast)
var realTime = await LocalTranscriber.LoadAsync("entry");

// For batch processing (quality)
var batch = await LocalTranscriber.LoadAsync("balanced");

// For maximum accuracy (large)
var accurate = await LocalTranscriber.LoadAsync("frontier");
```

### GPU Acceleration

```csharp
// Auto-detect best GPU
var auto = new TranscriberOptions { Provider = ExecutionProvider.Auto };

// Force specific GPU backend
var cuda = new TranscriberOptions { Provider = ExecutionProvider.Cuda };     // NVIDIA
var coreMl = new TranscriberOptions { Provider = ExecutionProvider.CoreML };   // macOS
```

### Memory Management

```csharp
// Dispose when done
await using var transcriber = await LocalTranscriber.LoadAsync("default");
var result = await transcriber.TranscribeAsync("audio.wav");

// Or explicit disposal
var other = await LocalTranscriber.LoadAsync("default");
await other.DisposeAsync();
```

### Named Pool (multi-model management)

```csharp
// Load and cache by name — reload returns cached instance
var transcriber = await LocalTranscriber.Pool.GetOrLoadAsync("frontier");

// Check what's loaded
bool loaded = LocalTranscriber.Pool.IsLoaded("frontier");
var allLoaded = LocalTranscriber.Pool.GetLoadedModels();

// Explicit unload
await LocalTranscriber.Pool.UnloadAsync("frontier");
await LocalTranscriber.Pool.UnloadAllAsync();
```

The pool uses LRU eviction and memory safety margins to stay within available GPU/RAM.

### ASP.NET Core Usage

When loading large models (e.g., `frontier` ~3GB) inside a `BackgroundService`, use the pool or load before `WebApplication.Run()` to avoid Kestrel heartbeat warnings. The library internally uses `TaskCreationOptions.LongRunning` to prevent thread pool starvation during model initialization.

```csharp
using Microsoft.AspNetCore.Builder;

// Recommended: load at startup before accepting requests
var builder = WebApplication.CreateBuilder(args);
var app = builder.Build();

// Pre-warm the model before starting the server
await using var transcriber = await LocalTranscriber.LoadAsync("frontier");
// ...or use the pool for persistent access
_ = await LocalTranscriber.Pool.GetOrLoadAsync("frontier");

app.Run();
```

## Interface Reference

### ITranscriberModel

```csharp
public interface ITranscriberModel : IAsyncDisposable
{
    string ModelId { get; }
    string? Language { get; }
    bool IsGpuActive { get; }
    IReadOnlyList<string> ActiveProviders { get; }
    ExecutionProvider RequestedProvider { get; }
    long? EstimatedMemoryBytes { get; }
    Task WarmupAsync(CancellationToken cancellationToken = default);
    TranscriberModelInfo? GetModelInfo();

    Task<TranscriptionResult> TranscribeAsync(string audioPath, TranscribeOptions? options = null, CancellationToken cancellationToken = default);
    Task<TranscriptionResult> TranscribeAsync(Stream audioStream, TranscribeOptions? options = null, CancellationToken cancellationToken = default);
    Task<TranscriptionResult> TranscribeAsync(byte[] audioData, TranscribeOptions? options = null, CancellationToken cancellationToken = default);
    IAsyncEnumerable<TranscriptionSegment> TranscribeStreamingAsync(string audioPath, TranscribeOptions? options = null, CancellationToken cancellationToken = default);
}
```

## License

All default Whisper models are MIT licensed.
