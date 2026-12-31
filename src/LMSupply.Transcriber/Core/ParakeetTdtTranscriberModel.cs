using System.Diagnostics;
using System.Runtime.CompilerServices;
using LMSupply.Core.Download;
using LMSupply.Download;
using LMSupply.Inference;
using LMSupply.Transcriber.Audio;
using LMSupply.Transcriber.Decoding;
using LMSupply.Transcriber.Internal;
using LMSupply.Transcriber.Models;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace LMSupply.Transcriber.Core;

/// <summary>
/// <see cref="ITranscriberModel"/> for the NVIDIA Parakeet TDT (Token-and-Duration Transducer) family. Runs on the three ONNX
/// graphs exported by onnx-asr (<c>nemo128.onnx</c> mel preprocessor, Conformer encoder, prediction network + joint) plus a SentencePiece vocabulary.
/// Shares nothing with the Whisper path (<see cref="OnnxTranscriberModel"/>): window length, feature extraction, decoding and tokenizer all differ.
/// </summary>
/// <remarks>
/// Deliberate limitations of this initial (spike) implementation: 60 s windows are concatenated without overlap; there is no
/// language-identification output, so <see cref="TranscriptionResult.Language"/> is the hint or <c>"und"</c>; translation, word timestamps
/// and beam search are not supported. It is not a candidate for automatic selection (<c>"auto"</c>) — this path is used only when an
/// alias or repository id is given explicitly.
/// </remarks>
internal sealed class ParakeetTdtTranscriberModel : ITranscriberModel, Diarization.IDiarizationPreload
{
    private const string PreprocessorFile = "nemo128.onnx";
    private const string VocabFile = "vocab.txt";
    private const string ConfigFile = "config.json";

    /// <summary><see cref="AudioProcessor"/> converts all input to 16 kHz mono, which is what the NeMo preprocessor expects.</summary>
    private const int SampleRate = 16000;

    /// <summary>NeMo preprocessor hop of 10 ms; one encoder frame = hop × subsampling.</summary>
    private const double HopSeconds = 0.01;
    private const int DefaultSubsamplingFactor = 8;
    private const int LstmLayers = 2;
    private const int LstmHidden = 640;

    /// <summary>Maximum length fed to the encoder at once. Simple non-overlapping split — words can be cut at window boundaries (spike limitation).</summary>
    private static readonly int s_windowSamples = AudioProcessor.SecondsToSamples(60);

    /// <summary>The prediction network always receives only the last token (the history lives in the LSTM state).</summary>
    private static readonly int[] s_singleTargetLength = [1];

    private readonly TranscriberOptions _options;
    private readonly TranscriberModelInfo _modelInfo;
    private readonly SemaphoreSlim _initLock = new(1, 1);
    private readonly ProviderBlacklist _providerBlacklist = new();

    private RecoverableOnnxSession? _preprocessor;
    private RecoverableOnnxSession? _encoder;
    private RecoverableOnnxSession? _decoderJoint;
    private SentencePieceVocabulary? _vocab;
    private int _hiddenSize;
    private int _numMelBins;
    private double _frameSeconds = HopSeconds * DefaultSubsamplingFactor;
    private bool _initialized;
    private bool _disposed;
    private readonly Diarization.DiarizationStage _diarization;
    private readonly Vad.SpeechOnlyStage _speechOnly;

    // Reported by the download the first initialization makes (LocalTranscriber.LoadAsync warms up at once).
    private readonly IProgress<DownloadProgress>? _downloadProgress;

    public ParakeetTdtTranscriberModel(
        TranscriberOptions options, TranscriberModelInfo modelInfo, IProgress<DownloadProgress>? downloadProgress = null)
    {
        _options = options ?? throw new ArgumentNullException(nameof(options));
        _downloadProgress = downloadProgress;
        _modelInfo = modelInfo ?? throw new ArgumentNullException(nameof(modelInfo));
        _hiddenSize = modelInfo.HiddenSize;
        _numMelBins = modelInfo.NumMelBins;
        _diarization = new Diarization.DiarizationStage(options);
        _speechOnly = new Vad.SpeechOnlyStage(options);
    }

    Task Diarization.IDiarizationPreload.PreloadDiarizationAsync(
        IProgress<DownloadProgress>? progress, CancellationToken cancellationToken)
        => _diarization.EnsureLoadedAsync(progress, cancellationToken);

    public string ModelId => _modelInfo.Id;

    /// <summary>TDT exports have no language-identification output — each transcription reports the hint or <c>"und"</c>.</summary>
    public string? Language => null;

    public bool IsGpuActive => _encoder?.IsGpuActive ?? false;

    public IReadOnlyList<string> ActiveProviders => _encoder?.ActiveProviders ?? [];

    public ExecutionProvider RequestedProvider => _options.Provider;

    public long? EstimatedMemoryBytes => _modelInfo.SizeBytes > 0 ? _modelInfo.SizeBytes * 2 : null;

    public Task WarmupAsync(CancellationToken cancellationToken = default) => EnsureInitializedAsync(cancellationToken);

    public TranscriberModelInfo? GetModelInfo() => _modelInfo;

    public async Task<TranscriptionResult> TranscribeAsync(string audioPath, TranscribeOptions? options = null, CancellationToken cancellationToken = default)
        => await TranscribeSamplesAsync(await AudioProcessor.LoadAudioAsync(audioPath, cancellationToken), options, cancellationToken);

    public async Task<TranscriptionResult> TranscribeAsync(Stream audioStream, TranscribeOptions? options = null, CancellationToken cancellationToken = default)
        => await TranscribeSamplesAsync(await AudioProcessor.LoadAudioAsync(audioStream, cancellationToken), options, cancellationToken);

    public async Task<TranscriptionResult> TranscribeAsync(byte[] audioData, TranscribeOptions? options = null, CancellationToken cancellationToken = default)
        => await TranscribeSamplesAsync(await AudioProcessor.LoadAudioAsync(audioData, cancellationToken), options, cancellationToken);

    public async IAsyncEnumerable<TranscriptionSegment> TranscribeStreamingAsync(
        string audioPath,
        TranscribeOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        Diarization.DiarizationStage.RejectOnStreaming(options);
        options = ValidateOptions(options);
        await EnsureInitializedAsync(cancellationToken);
        var samples = await AudioProcessor.LoadAudioAsync(audioPath, cancellationToken);
        var speech = await _speechOnly.DetectAsync(samples, options, cancellationToken);

        var nextId = 0;
        foreach (var (chunk, offsetSeconds) in Windows(samples))
        {
            foreach (var segment in await TranscribeWindowAsync(chunk, offsetSeconds, cancellationToken))
            {
                if (Vad.SpeechOnlyStage.Keeps(segment, speech))
                    yield return WithId(segment, nextId++);
            }
        }
    }

    private async Task<TranscriptionResult> TranscribeSamplesAsync(float[] samples, TranscribeOptions? options, CancellationToken cancellationToken)
    {
        options = ValidateOptions(options);
        Diarization.DiarizationStage.Validate(options);
        await EnsureInitializedAsync(cancellationToken);

        var stopwatch = Stopwatch.StartNew();
        var speech = await _speechOnly.DetectAsync(samples, options, cancellationToken);
        var segments = new List<TranscriptionSegment>();
        var leftOut = new List<TranscriptionSegment>();
        foreach (var (chunk, offsetSeconds) in Windows(samples))
        {
            foreach (var segment in await TranscribeWindowAsync(chunk, offsetSeconds, cancellationToken))
            {
                var target = Vad.SpeechOnlyStage.Keeps(segment, speech) ? segments : leftOut;
                target.Add(WithId(segment, target.Count));
            }
        }
        stopwatch.Stop();

        var result = new TranscriptionResult
        {
            Text = Internal.NonSpeechAnnotation.JoinText(segments, options),
            Language = options?.Language ?? "und",
            LanguageProbability = null,
            Segments = segments,
            LeftOutSegments = leftOut,
            DurationSeconds = AudioProcessor.GetDurationSeconds(samples),
            InferenceTimeMs = stopwatch.Elapsed.TotalMilliseconds
        };
        return await _diarization.ApplyAsync(result, samples, options, cancellationToken);
    }

    private TranscribeOptions? ValidateOptions(TranscribeOptions? options)
    {
        if (options?.Translate == true)
            throw new NotSupportedException("Parakeet TDT models transcribe only; translation to English is not supported by this model family.");

        return TranscriptionLanguage.Resolve(options, _modelInfo);
    }

    private static IEnumerable<(float[] Chunk, double OffsetSeconds)> Windows(float[] samples)
    {
        if (samples.Length == 0)
            yield break;

        for (var start = 0; start < samples.Length; start += s_windowSamples)
        {
            var length = Math.Min(s_windowSamples, samples.Length - start);
            var chunk = new float[length];
            Array.Copy(samples, start, chunk, 0, length);
            yield return (chunk, (double)start / SampleRate);
        }
    }

    private static TranscriptionSegment WithId(TranscriptionSegment s, int id) => new()
    {
        Id = id,
        Start = s.Start,
        End = s.End,
        Text = s.Text,
        AvgLogProb = s.AvgLogProb
    };

    // ── pipeline ────────────────────────────────────────────────────────────────

    private async Task<List<TranscriptionSegment>> TranscribeWindowAsync(float[] chunk, double offsetSeconds, CancellationToken cancellationToken)
    {
        var (features, featureFrames, featureLength) = await RunPreprocessorAsync(chunk, cancellationToken);
        var (encoded, encodedFrames, encodedLength) = await RunEncoderAsync(features, featureFrames, featureLength, cancellationToken);
        var tokens = await RunDecoderAsync(encoded, encodedFrames, encodedLength, cancellationToken);
        return BuildSegments(tokens, offsetSeconds);
    }

    private Task<(float[] Features, int Frames, long Length)> RunPreprocessorAsync(float[] chunk, CancellationToken cancellationToken)
    {
        var waveforms = new DenseTensor<float>(chunk, [1, chunk.Length]);
        var lens = new DenseTensor<long>(new long[] { chunk.Length }, [1]);
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("waveforms", waveforms),
            NamedOnnxValue.CreateFromTensor("waveforms_lens", lens)
        };

        return _preprocessor!.RunWithRecoveryAsync((session, runOptions) =>
        {
            using var results = session.Run(inputs, session.OutputNames, runOptions);
            var features = results.First(r => r.Name == "features").AsTensor<float>();
            var length = results.First(r => r.Name == "features_lens").AsTensor<long>()[0];
            return (features.ToArray(), features.Dimensions[2], length);
        }, cancellationToken: cancellationToken);
    }

    private Task<(float[] Encoded, int Frames, int Length)> RunEncoderAsync(float[] features, int frames, long featureLength, CancellationToken cancellationToken)
    {
        var signal = new DenseTensor<float>(features, [1, _numMelBins, frames]);
        var length = new DenseTensor<long>(new[] { featureLength }, [1]);
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("audio_signal", signal),
            NamedOnnxValue.CreateFromTensor("length", length)
        };

        return _encoder!.RunWithRecoveryAsync((session, runOptions) =>
        {
            using var results = session.Run(inputs, session.OutputNames, runOptions);
            var outputs = results.First(r => r.Name == "outputs").AsTensor<float>();   // [1, hidden, T'] channels-first
            var encodedLength = (int)results.First(r => r.Name == "encoded_lengths").AsTensor<long>()[0];
            return (outputs.ToArray(), outputs.Dimensions[2], encodedLength);
        }, cancellationToken: cancellationToken);
    }

    private Task<List<TdtToken>> RunDecoderAsync(float[] encoded, int encodedFrames, int encodedLength, CancellationToken cancellationToken)
    {
        var vocab = _vocab!;
        var hidden = _hiddenSize;
        var stateSize = LstmLayers * LstmHidden;

        // The whole greedy loop runs inside a single session Run, so recovery (provider fallback) applies once per window.
        return _decoderJoint!.RunWithRecoveryAsync((session, runOptions) =>
            TdtGreedyDecoder.Decode(
                Math.Min(encodedLength, encodedFrames),
                vocab.Size,
                vocab.BlankId,
                stateSize,
                (frame, lastToken, stateH, stateC) =>
                {
                    var column = new float[hidden];
                    for (var c = 0; c < hidden; c++)
                        column[c] = encoded[c * encodedFrames + frame];

                    var inputs = new List<NamedOnnxValue>
                    {
                        NamedOnnxValue.CreateFromTensor("encoder_outputs", new DenseTensor<float>(column, [1, hidden, 1])),
                        NamedOnnxValue.CreateFromTensor("targets", new DenseTensor<int>(new[] { lastToken }, [1, 1])),
                        NamedOnnxValue.CreateFromTensor("target_length", new DenseTensor<int>(s_singleTargetLength, [1])),
                        NamedOnnxValue.CreateFromTensor("input_states_1", new DenseTensor<float>(stateH, [LstmLayers, 1, LstmHidden])),
                        NamedOnnxValue.CreateFromTensor("input_states_2", new DenseTensor<float>(stateC, [LstmLayers, 1, LstmHidden]))
                    };

                    using var results = session.Run(inputs, session.OutputNames, runOptions);
                    var logits = results.First(r => r.Name == "outputs").AsTensor<float>().ToArray();
                    var h = results.First(r => r.Name == "output_states_1").AsTensor<float>().ToArray();
                    var c2 = results.First(r => r.Name == "output_states_2").AsTensor<float>().ToArray();
                    return new TdtJointOutput(logits, h, c2);
                }),
            cancellationToken: cancellationToken);
    }

    private List<TranscriptionSegment> BuildSegments(List<TdtToken> tokens, double offsetSeconds)
    {
        var segments = new List<TranscriptionSegment>();
        if (tokens.Count == 0)
            return segments;

        var vocab = _vocab!;
        var start = 0;
        for (var i = 0; i < tokens.Count; i++)
        {
            var piece = vocab.Piece(tokens[i].Id).TrimEnd();
            var sentenceEnd = piece.Length > 0 && piece[^1] is '.' or '?' or '!';
            if (sentenceEnd || i == tokens.Count - 1)
            {
                var slice = tokens.GetRange(start, i - start + 1);
                var text = vocab.Decode(slice.Select(t => t.Id));
                if (text.Length > 0)
                {
                    segments.Add(new TranscriptionSegment
                    {
                        Start = offsetSeconds + slice[0].Frame * _frameSeconds,
                        End = offsetSeconds + (slice[^1].Frame + 1) * _frameSeconds,
                        Text = text,
                        AvgLogProb = slice.Average(t => t.LogProb)
                    });
                }
                start = i + 1;
            }
        }

        return segments;
    }

    // ── initialization ───────────────────────────────────────────────────────────

    private async Task EnsureInitializedAsync(CancellationToken cancellationToken)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_initialized) return;

        await _initLock.WaitAsync(cancellationToken);
        try
        {
            if (_initialized) return;

            var modelDir = await ResolveModelDirectoryAsync(cancellationToken);

            var config = NemoConfigReader.ReadConfig(modelDir);
            if (config is { IsTdt: false })
                throw new InvalidDataException($"'{modelDir}/config.json' declares model_type '{config.ModelType}', not '{NemoModelConfig.ConformerTdt}'.");
            if (config?.FeaturesSize is { } mels) _numMelBins = mels;
            _frameSeconds = HopSeconds * (config?.SubsamplingFactor ?? DefaultSubsamplingFactor);

            var preprocessorPath = Require(Path.Combine(modelDir, PreprocessorFile));
            var encoderPath = Require(Path.Combine(modelDir, _modelInfo.EncoderFile));
            var decoderPath = Require(Path.Combine(modelDir, _modelInfo.DecoderFile));
            _vocab = await SentencePieceVocabulary.LoadAsync(Require(Path.Combine(modelDir, VocabFile)), cancellationToken);

            // The preprocessor is CPU-only because of its STFT operator (onnx-asr also runs it on CPU under CUDA/TensorRT).
            var pre = await OnnxSessionFactory.CreateWithInfoAsync(preprocessorPath, ExecutionProvider.Cpu, ConfigureSessionOptions, _downloadProgress, cancellationToken);
            _preprocessor = RecoverableOnnxSession.FromResult(pre, preprocessorPath, ConfigureSessionOptions, logPrefix: "[ParakeetTdt:preprocessor]");

            var enc = await OnnxSessionFactory.CreateWithInfoAsync(encoderPath, _options.Provider, ConfigureSessionOptions, _downloadProgress, cancellationToken);
            _encoder = RecoverableOnnxSession.FromResult(enc, encoderPath, ConfigureSessionOptions, logPrefix: "[ParakeetTdt:encoder]", blacklist: _providerBlacklist);

            var dec = await OnnxSessionFactory.CreateWithInfoAsync(decoderPath, _options.Provider, ConfigureSessionOptions, _downloadProgress, cancellationToken);
            _decoderJoint = RecoverableOnnxSession.FromResult(dec, decoderPath, ConfigureSessionOptions, logPrefix: "[ParakeetTdt:decoder_joint]", blacklist: _providerBlacklist);

            Trace.TraceInformation($"[ParakeetTdt] Loaded {_modelInfo.Id} — encoder providers: {string.Join(",", _encoder.ActiveProviders)}, vocab {_vocab.Size}, frame {_frameSeconds:F3}s");
            _initialized = true;
        }
        finally
        {
            _initLock.Release();
        }
    }

    private async Task<string> ResolveModelDirectoryAsync(CancellationToken cancellationToken)
    {
        if (Directory.Exists(_modelInfo.Id))
            return _modelInfo.Id;

        return await DownloadAsync(_options, _modelInfo, _downloadProgress, cancellationToken);
    }

    /// <summary>
    /// The download a load of <paramref name="modelInfo"/> makes — the same files — without creating a session. Shared by the
    /// load and <c>LocalTranscriber.DownloadModelAsync</c>.
    /// </summary>
    internal static async Task<string> DownloadAsync(
        TranscriberOptions options, TranscriberModelInfo modelInfo, IProgress<DownloadProgress>? progress,
        CancellationToken cancellationToken)
    {
        var cacheDir = options.CacheDirectory ?? CacheManager.GetDefaultCacheDirectory();
        using var downloader = new HuggingFaceDownloader(cacheDir, localFilesOnly: options.DisableAutoDownload);
        return await downloader.DownloadModelAsync(
            modelInfo.Id,
            files: DownloadFiles(modelInfo),
            progress: progress,
            cancellationToken: cancellationToken);
    }

    /// <summary>What a load of <paramref name="modelInfo"/> would download — the same files; null for a local directory.</summary>
    internal static async Task<DownloadPlan?> PlanDownloadAsync(
        TranscriberOptions options, TranscriberModelInfo modelInfo, CancellationToken cancellationToken)
    {
        if (Directory.Exists(modelInfo.Id))
            return null;

        var cacheDir = options.CacheDirectory ?? CacheManager.GetDefaultCacheDirectory();
        using var downloader = new HuggingFaceDownloader(cacheDir, localFilesOnly: options.DisableAutoDownload);
        return await downloader.PlanModelAsync(modelInfo.Id, DownloadFiles(modelInfo), cancellationToken: cancellationToken);
    }

    // List the files explicitly: this repository keeps two quantized variants side by side at its root, so discovery's Whisper-oriented "onnx subfolder" rule does not apply.
    private static string[] DownloadFiles(TranscriberModelInfo modelInfo)
        => [modelInfo.EncoderFile, modelInfo.DecoderFile, PreprocessorFile, VocabFile, ConfigFile];

    private static string Require(string path)
        => File.Exists(path) ? path : throw new FileNotFoundException($"Parakeet TDT model file not found: {path}");

    private void ConfigureSessionOptions(SessionOptions options)
    {
        options.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL;
        options.EnableMemoryPattern = true;
        options.EnableCpuMemArena = true;
        options.ApplyCommonOptions(_options);
    }

    public async ValueTask DisposeAsync()
    {
        if (_disposed) return;
        _disposed = true;
        _preprocessor?.Dispose();
        _encoder?.Dispose();
        _decoderJoint?.Dispose();
        _initLock.Dispose();
        await _speechOnly.DisposeAsync();
        await _diarization.DisposeAsync();
    }
}
