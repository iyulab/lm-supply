using System.Diagnostics;
using System.IO.Compression;
using System.Text;
using LMSupply.Inference;
using LMSupply.Transcriber.Internal;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace LMSupply.Transcriber.Decoding;

/// <summary>
/// Whisper autoregressive decoder using greedy search.
/// Supports both standard and merged (with KV cache) decoder models.
/// </summary>
internal sealed class WhisperDecoder
{
    // Each decode step runs through the session's recovery path: a provider crash or a hang inside
    // one step moves the session to the next provider and retries that step. The token list lives on the
    // managed side and the KV cache is refilled from it (WhisperDecoderCache), so a mid-loop provider
    // switch is transparent to the loop.
    private readonly RecoverableOnnxSession _decoderSession;
    private readonly WhisperTokenizer _tokenizer;
    private readonly int _maxLength;

    // Draws for sampling above temperature 0. The decoder is used under the model's lock.
    private readonly Random _random;

    // Whisper's defaults: a window is re-decoded at rising temperature up to 1.0, and a window whose
    // tokens average below -1.0 log-probability counts as failed.
    private const float DefaultTemperatureIncrement = 0.2f;
    private const float DefaultLogProbThreshold = -1.0f;
    private const float MaxFallbackTemperature = 1.0f + 1e-6f;

    // Repetition-cycle detection. A greedy decoder that has lost the
    // audio settles into a *periodic* token cycle, not a run of one identical token -- and the
    // three-identical-token guard in SelectNextToken cannot see it. Worse, a captured trace showed
    // that guard *stabilising* one: suppressing the repeated token at every third occurrence is
    // exactly what turns ".. x x x y x x x y .." into a fixed point. These thresholds decide when a
    // tail is degenerate enough to end the chunk on. Deliberately conservative -- a unit must both
    // repeat MinCycleRepeats times and cover MinCycleTokens generated tokens, so a single stutter
    // ("the the the") still decodes on, as the 0.42.6 EOT penalty intends.
    private const int MaxCyclePeriod = 8;
    private const int MinCycleRepeats = 3;
    private const int MinCycleTokens = 12;

    // Input/output names for onnx-community models
    private const string InputTokensName = "input_ids";
    private const string InputEncoderHiddenStates = "encoder_hidden_states";
    private const string OutputLogitsName = "logits";
    private const string UseCacheBranchName = "use_cache_branch";

    // Alternative names used by some ONNX exports
    private static readonly string[] TokenInputNames = ["input_ids", "tokens", "decoder_input_ids"];
    private static readonly string[] EncoderInputNames = ["encoder_hidden_states", "audio", "encoder_outputs"];

    private readonly string _actualTokenInputName;
    private readonly string _actualEncoderInputName;
    private readonly string _actualLogitsOutputName;

    // Merged model support
    private readonly bool _isMergedModel;
    private readonly List<(string Name, int[] Dims)> _pastKeyValueInputs = [];
    private readonly int _numAttentionHeads;
    private readonly int _headDim;

    /// <summary>
    /// Creates a decoder for testing probability computation only (no ONNX session).
    /// </summary>
    internal static WhisperDecoder CreateForTesting(WhisperTokenizer tokenizer, Random? random = null)
    {
        return new WhisperDecoder(tokenizer, random ?? new Random(0));
    }

    private WhisperDecoder(WhisperTokenizer tokenizer, Random random)
    {
        _decoderSession = null!;
        _tokenizer = tokenizer;
        _random = random;
        _maxLength = 0;
        _actualTokenInputName = "";
        _actualEncoderInputName = "";
        _actualLogitsOutputName = "";
    }

    public WhisperDecoder(
        RecoverableOnnxSession decoderSession,
        WhisperTokenizer tokenizer,
        int maxLength = 448)
    {
        _decoderSession = decoderSession;
        _tokenizer = tokenizer;
        _maxLength = maxLength;
        _random = Random.Shared;

        // Detect input/output names from session metadata (identical on every provider, so reading
        // it from the current underlying session once is safe across later recoveries)
        var metadataSession = decoderSession.Session;
        var inputNames = metadataSession.InputMetadata.Keys.ToHashSet(StringComparer.OrdinalIgnoreCase);
        var outputNames = metadataSession.OutputMetadata.Keys.ToHashSet(StringComparer.OrdinalIgnoreCase);

        _actualTokenInputName = TokenInputNames.FirstOrDefault(n => inputNames.Contains(n))
            ?? throw new InvalidOperationException(
                $"Could not find token input. Available inputs: {string.Join(", ", inputNames)}");

        _actualEncoderInputName = EncoderInputNames.FirstOrDefault(n => inputNames.Contains(n))
            ?? throw new InvalidOperationException(
                $"Could not find encoder input. Available inputs: {string.Join(", ", inputNames)}");

        _actualLogitsOutputName = outputNames.Contains(OutputLogitsName) ? OutputLogitsName
            : outputNames.FirstOrDefault(n => n.Contains("logit", StringComparison.OrdinalIgnoreCase))
            ?? outputNames.First();

        // Detect if this is a merged model (has use_cache_branch input)
        _isMergedModel = inputNames.Contains(UseCacheBranchName);

        if (_isMergedModel)
        {
            // Collect past_key_values input metadata
            foreach (var input in metadataSession.InputMetadata)
            {
                if (input.Key.StartsWith("past_key_values", StringComparison.OrdinalIgnoreCase))
                {
                    var dims = input.Value.Dimensions;
                    _pastKeyValueInputs.Add((input.Key, dims));

                    // Extract attention head info from first past_key_values tensor
                    // Shape is typically [batch, num_heads, seq_len, head_dim]
                    if (_numAttentionHeads == 0 && dims.Length >= 4)
                    {
                        _numAttentionHeads = dims[1] > 0 ? dims[1] : 8; // Default to 8 if dynamic
                        _headDim = dims[3] > 0 ? dims[3] : 64; // Default to 64 if dynamic
                    }
                }
            }

            // Sort by name for consistent ordering
            _pastKeyValueInputs.Sort((a, b) => string.Compare(a.Name, b.Name, StringComparison.Ordinal));
        }
    }

    /// <summary>
    /// Runs Whisper's language-identification step on one chunk: a single decoder step prompted with
    /// <c>[SOT]</c> alone, argmax over the language-token range of the resulting logits. This is the
    /// step the reference implementation runs before transcribing when no language is given — the
    /// transcription prompt itself (<c>[SOT, &lt;lang&gt;, task, …]</c>) needs the language token
    /// filled in, so "auto-detect" is not something the model does on its own inside that prompt.
    /// Returns null when the logits carry no language range (an English-only export).
    /// </summary>
    public async Task<LanguageDetection?> DetectLanguageAsync(
        float[] encoderOutput,
        int encoderSequenceLength,
        int hiddenSize,
        CancellationToken cancellationToken = default)
    {
        var logits = await RunDecoderStepAsync(
            [_tokenizer.StartOfTranscriptToken], encoderOutput, [1, encoderSequenceLength, hiddenSize], cache: null, cancellationToken);
        var detection = SelectLanguage(logits);

        Trace.TraceInformation(detection is null
            ? "[WhisperDecoder] Language detection: logits carry no language-token range; skipping."
            : $"[WhisperDecoder] Language detection: {detection.Language} (p={detection.Probability.ToString("F3", System.Globalization.CultureInfo.InvariantCulture)})");
        return detection;
    }

    /// <summary>
    /// The pure half of <see cref="DetectLanguageAsync"/>: the most likely language token in the
    /// language range of one <c>[SOT]</c>-step logit vector, with its softmax probability over that
    /// range. Exposed so the selection can be asserted on a synthetic vector without a session.
    /// </summary>
    internal LanguageDetection? SelectLanguage(float[] logits)
    {
        var start = _tokenizer.LanguageTokenStart;
        var end = Math.Min(_tokenizer.LanguageTokenEnd, logits.Length - 1);
        if (start > end)
            return null;

        var best = start;
        for (int i = start + 1; i <= end; i++)
        {
            if (logits[i] > logits[best])
                best = i;
        }

        var language = _tokenizer.GetLanguageFromToken(best);
        if (language is null)
            return null;

        return new LanguageDetection(language, ComputeLanguageTokenProbability(logits, best));
    }

    /// <summary>
    /// The decoder's prefix: Whisper's prompt layout when <paramref name="initialPrompt"/> is set —
    /// <c>&lt;|startofprev|&gt;</c>, the prompt's tokens (the last <c>n_ctx / 2 - 1</c> of them, as the
    /// reference decoder keeps), then the start-of-transcript sequence — otherwise the sequence alone.
    /// The prompt is encoded with a leading space and surrounding whitespace trimmed, as the reference does.
    /// </summary>
    internal static int[] BuildInitialTokens(
        WhisperTokenizer tokenizer, string? initialPrompt, int[] sotSequence, int contextLength)
    {
        if (string.IsNullOrWhiteSpace(initialPrompt))
        {
            return sotSequence;
        }

        var promptTokens = tokenizer.Encode(" " + initialPrompt.Trim());
        var keep = Math.Min(promptTokens.Length, Math.Max(0, contextLength / 2 - 1));
        return [tokenizer.StartOfPrevToken, .. promptTokens.AsSpan(promptTokens.Length - keep), .. sotSequence];
    }

    /// <summary>
    /// The decode loop's bound on the token sequence (prompt included): the prompt plus
    /// <see cref="TranscribeOptions.MaxTokens"/> generated tokens, capped by the model's text context.
    /// </summary>
    internal static int ComputeTokenLimit(int contextLength, int promptLength, TranscribeOptions? options)
    {
        var maxTokens = options?.MaxTokens ?? contextLength;
        if (maxTokens < 1)
        {
            throw new ArgumentOutOfRangeException(
                nameof(options), maxTokens, "TranscribeOptions.MaxTokens must be at least 1.");
        }

        return (int)Math.Min(contextLength, (long)promptLength + maxTokens);
    }

    /// <summary>
    /// Decodes encoder output to text. The language token in the prompt comes
    /// from <see cref="TranscribeOptions.Language"/>, else from <paramref name="detectedLanguage"/>
    /// (see <see cref="DetectLanguageAsync"/>), else the prompt carries no language token and the
    /// model falls back to its training bias (English on the multilingual checkpoints).
    /// The first decode runs at <see cref="TranscribeOptions.Temperature"/> (0 = greedy); a result that
    /// fails the quality checks is decoded again at a higher temperature (<see cref="DecodeWithFallbackAsync"/>).
    /// </summary>
    public Task<DecodingResult> DecodeAsync(
        float[] encoderOutput,
        int encoderSequenceLength,
        int hiddenSize,
        double chunkDurationSeconds,
        TranscribeOptions? options = null,
        LanguageDetection? detectedLanguage = null,
        CancellationToken cancellationToken = default)
    {
        ValidateSamplingOptions(options);

        // One source of draws for the window's attempts: seeded when asked, so the window decodes the
        // same way every time.
        var random = DrawsFor(options);
        return DecodeWithFallbackAsync(
            (temperature, ct) => DecodeOnceAsync(
                encoderOutput, encoderSequenceLength, hiddenSize, chunkDurationSeconds,
                options, detectedLanguage, temperature, random, ct),
            options,
            cancellationToken);
    }

    // One decode of the window at one temperature.
    private async Task<DecodingResult> DecodeOnceAsync(
        float[] encoderOutput,
        int encoderSequenceLength,
        int hiddenSize,
        double chunkDurationSeconds,
        TranscribeOptions? options,
        LanguageDetection? detectedLanguage,
        float temperature,
        Random random,
        CancellationToken cancellationToken)
    {
        // Initialize tokens with SOT sequence
        var useTimestamps = options?.WordTimestamps ?? false;
        var translate = options?.Translate ?? false;
        var language = options?.Language ?? detectedLanguage?.Language;
        var initialTokens = BuildInitialTokens(
            _tokenizer, options?.InitialPrompt, _tokenizer.GetSotSequence(language, useTimestamps, translate), _maxLength);
        var tokens = new List<int>(initialTokens);

        var segments = new List<TranscriptionSegment>();
        var currentSegmentTokens = new List<int>();
        var currentSegmentStart = 0.0;

        // The long-form loop seeks to the end of the last segment a timestamp token closed (LongFormSeek).
        var closedSegmentCount = 0;
        double? lastClosedEnd = null;

        long[] encoderShape = [1, encoderSequenceLength, hiddenSize];

        int segmentId = 0;

        // Per-segment metric tracking
        var currentSegmentLogProbs = new List<float>();
        float? chunkNoSpeechProb = null;

        // Window-level log probability over every selected token, for the fallback check.
        double sumLogProb = 0;
        var selectedCount = 0;

        using var cache = _isMergedModel ? new WhisperDecoderCache() : null;

        // After a prompt the probability says less about the audio: clear speech read 0.68 behind a list of names. It is
        // read without the prompt then, at the cost of one step.
        var prompted = initialTokens[0] == _tokenizer.StartOfPrevToken;
        if (prompted)
        {
            chunkNoSpeechProb = ComputeNoSpeechProb(await RunDecoderStepAsync(
                [_tokenizer.StartOfTranscriptToken], encoderOutput, encoderShape, cache: null, cancellationToken));
        }

        // Autoregressive generation loop
        var tokenLimit = ComputeTokenLimit(_maxLength, initialTokens.Length, options);
        while (tokens.Count < tokenLimit)
        {
            cancellationToken.ThrowIfCancellationRequested();

            // The no-speech token is predicted right after start-of-transcript. The position the text starts from comes after
            // the language and task tokens, where the model has already been told to transcribe and the probability is near 0.
            var first = !prompted && tokens.Count == initialTokens.Length;
            var (lastLogits, startLogits) = await RunDecoderStepAsync(
                tokens, encoderOutput, encoderShape, cache,
                first ? Array.LastIndexOf(initialTokens, _tokenizer.StartOfTranscriptToken) : null, cancellationToken);
            if (first)
            {
                chunkNoSpeechProb = startLogits is null ? null : ComputeNoSpeechProb(startLogits);
            }

            // Argmax at temperature 0, a draw above it -- after the hallucination guard and the
            // timestamp rules have filtered the logits.
            var nextToken = SelectNextToken(lastLogits, tokens, initialTokens, options, temperature, chunkDurationSeconds, random);

            // Log probability from the filtered, unscaled logits (as the reference decoder takes it):
            // per segment over text tokens for AvgLogProb, and over every selected token for the
            // window's fallback check.
            var logProb = ComputeLogProb(lastLogits, nextToken);
            sumLogProb += logProb;
            selectedCount++;
            if (!_tokenizer.IsSpecialToken(nextToken))
            {
                currentSegmentLogProbs.Add(logProb);
            }

            // Check for end of text
            if (nextToken == _tokenizer.EndOfTextToken)
            {
                Trace.TraceInformation($"[WhisperDecoder] EOT at step {tokens.Count - initialTokens.Length}, totalTokens={tokens.Count}");
                break;
            }

            // Handle timestamp tokens
            if (_tokenizer.IsTimestampToken(nextToken))
            {
                var timestamp = _tokenizer.TimestampTokenToSeconds(nextToken);

                // Start timestamp
                if (currentSegmentTokens.Count == 0)
                {
                    currentSegmentStart = timestamp;
                }
                else
                {
                    // End timestamp - create segment
                    var segmentText = _tokenizer.Decode(
                        currentSegmentTokens.ToArray().AsSpan(),
                        skipSpecialTokens: true);

                    if (!string.IsNullOrWhiteSpace(segmentText))
                    {
                        var trimmedText = segmentText.Trim();
                        segments.Add(new TranscriptionSegment
                        {
                            Id = segmentId++,
                            Start = currentSegmentStart,
                            End = timestamp,
                            Text = trimmedText,
                            AvgLogProb = currentSegmentLogProbs.Count > 0
                                ? currentSegmentLogProbs.Average() : null,
                            NoSpeechProb = chunkNoSpeechProb,
                            CompressionRatio = SegmentPostProcessor.ComputeCompressionRatio(trimmedText)
                        });
                    }

                    currentSegmentLogProbs.Clear();
                    currentSegmentTokens.Clear();
                    closedSegmentCount = segments.Count;
                    lastClosedEnd = timestamp;
                }
            }
            else if (!_tokenizer.IsSpecialToken(nextToken))
            {
                // Regular text token
                currentSegmentTokens.Add(nextToken);
            }

            tokens.Add(nextToken);

            // A detected cycle means the decoder stopped tracking the audio: everything from where
            // the cycle began is hallucination, so end the chunk here instead of grinding on to
            // _maxLength. Ending (rather than penalising yet another token) is the only exit that
            // works -- the cycle is a fixed point of the greedy selection, so any per-token nudge
            // is absorbed by the next turn of the same loop.
            if (TryDetectRepetitionCycle(tokens, initialTokens.Length, out var cycleStart))
            {
                Trace.TraceWarning(
                    $"[WhisperDecoder] Repetition cycle detected at step {tokens.Count - initialTokens.Length}; " +
                    $"ending chunk and discarding {tokens.Count - cycleStart} degenerate tokens.");

                // Drop the degenerate tail from the pending segment, keeping whatever real text
                // preceded it. Only non-special tokens ever reached currentSegmentTokens, so the
                // discard count is the number of those within the cyclic span.
                var degenerateTextTokens = 0;
                for (int i = cycleStart; i < tokens.Count; i++)
                {
                    if (!_tokenizer.IsSpecialToken(tokens[i]))
                        degenerateTextTokens++;
                }

                var trim = Math.Min(degenerateTextTokens, currentSegmentTokens.Count);
                currentSegmentTokens.RemoveRange(currentSegmentTokens.Count - trim, trim);
                break;
            }
        }

        FinalizeSegments(
            segments,
            tokens,
            initialTokens,
            currentSegmentTokens,
            currentSegmentLogProbs,
            segmentId,
            currentSegmentStart,
            chunkNoSpeechProb,
            chunkDurationSeconds);

        // Combine all segment texts for full transcription
        var fullTranscription = string.Join(" ", segments.Select(s => s.Text));

        return new DecodingResult
        {
            Text = fullTranscription,
            Language = language ?? "en",
            LanguageProbability = options?.Language is null ? detectedLanguage?.Probability : null,
            Segments = segments,
            TokenCount = tokens.Count - initialTokens.Length,
            Temperature = temperature,
            AvgLogProb = selectedCount > 0 ? (float)(sumLogProb / selectedCount) : null,
            NoSpeechProb = chunkNoSpeechProb,
            CompressionRatio = SegmentPostProcessor.ComputeCompressionRatio(fullTranscription),
            ClosedSegmentCount = closedSegmentCount,
            LastClosedSegmentEnd = lastClosedEnd
        };
    }

    /// <summary>
    /// Whisper's temperature fallback: decodes at <see cref="TranscribeOptions.Temperature"/>, and while
    /// the result fails <see cref="NeedsFallback"/> decodes again at a temperature raised by
    /// <see cref="TranscribeOptions.TemperatureIncrementOnFallback"/>, up to 1.0. Returns the first result
    /// that passes. When every attempt fails, it returns the best of them (<see cref="IsBetterFailure"/>),
    /// not the last: the last attempt is the one decoded at temperature 1.0, a near-random draw that is
    /// usually the worst of the lot. Takes the single decode as a delegate so the loop can be
    /// exercised without an ONNX session.
    /// </summary>
    internal static async Task<DecodingResult> DecodeWithFallbackAsync(
        Func<float, CancellationToken, Task<DecodingResult>> decodeAt,
        TranscribeOptions? options,
        CancellationToken cancellationToken)
    {
        var start = options?.Temperature ?? 0f;
        var increment = options?.TemperatureIncrementOnFallback ?? DefaultTemperatureIncrement;

        DecodingResult? best = null;
        for (var attempt = 0; ; attempt++)
        {
            // From the start value each time, so rounding does not accumulate across attempts.
            var temperature = start + attempt * increment;
            var result = await decodeAt(temperature, cancellationToken).ConfigureAwait(false);

            if (!NeedsFallback(result, options))
            {
                return result;
            }

            if (best is null || IsBetterFailure(result, best, options))
            {
                best = result;
            }

            var next = start + (attempt + 1) * increment;
            if (increment <= 0 || next > MaxFallbackTemperature)
            {
                return best;
            }

            Trace.TraceInformation(
                $"[WhisperDecoder] Window failed the quality checks at temperature {temperature:0.0#} " +
                $"(compression {result.CompressionRatio:0.00}, avg log-prob {result.AvgLogProb:0.00}); " +
                $"decoding again at {next:0.0#}.");
        }
    }

    /// <summary>
    /// Which of two failed attempts to keep: one whose text is not over the compression threshold beats
    /// one that is (a repetition loop scores a high log-probability), then the higher average
    /// log-probability wins; a tie keeps the earlier, lower-temperature attempt.
    /// </summary>
    private static bool IsBetterFailure(DecodingResult candidate, DecodingResult current, TranscribeOptions? options)
    {
        var compressionThreshold = options?.CompressionRatioThreshold ?? 2.4f;
        var candidateRepeats = candidate.CompressionRatio > compressionThreshold;
        var currentRepeats = current.CompressionRatio > compressionThreshold;
        if (candidateRepeats != currentRepeats)
        {
            return !candidateRepeats;
        }

        return (candidate.AvgLogProb ?? float.NegativeInfinity) > (current.AvgLogProb ?? float.NegativeInfinity);
    }

    /// <summary>
    /// Whether a window's result should be decoded again: its text compresses above
    /// <see cref="TranscribeOptions.CompressionRatioThreshold"/>, or its tokens average below
    /// <see cref="TranscribeOptions.LogProbThreshold"/> — unless it holds no speech
    /// (<see cref="HoldsNoSpeech"/>).
    /// </summary>
    internal static bool NeedsFallback(DecodingResult result, TranscribeOptions? options)
    {
        var compressionThreshold = options?.CompressionRatioThreshold ?? 2.4f;
        var logProbThreshold = options is null ? DefaultLogProbThreshold : options.LogProbThreshold;

        var tooRepetitive = result.CompressionRatio > compressionThreshold;
        var tooUnsure = logProbThreshold is { } threshold && result.AvgLogProb < threshold;
        if (!tooRepetitive && !tooUnsure)
        {
            return false;
        }

        // What is written for a window without speech is left out, so there is nothing to decode better.
        return !HoldsNoSpeech(result, options);
    }

    /// <summary>
    /// Whether a window's no-speech probability is above <see cref="TranscribeOptions.NoSpeechThreshold"/>. The probability
    /// decides alone: the reference decoder also asks that the words be unlikely, and so keeps what the model writes for
    /// noise with confidence.
    /// </summary>
    internal static bool HoldsNoSpeech(DecodingResult result, TranscribeOptions? options)
        => result.NoSpeechProb > (options?.NoSpeechThreshold ?? 0.6f);

    internal static void ValidateSamplingOptions(TranscribeOptions? options)
    {
        if (options is null)
        {
            return;
        }

        if (options.Temperature is not (>= 0f and <= 1f))
        {
            throw new ArgumentOutOfRangeException(
                nameof(options), options.Temperature, "TranscribeOptions.Temperature must be between 0 and 1.");
        }

        if (!(options.TemperatureIncrementOnFallback >= 0f))
        {
            throw new ArgumentOutOfRangeException(
                nameof(options), options.TemperatureIncrementOnFallback,
                "TranscribeOptions.TemperatureIncrementOnFallback must be 0 or more.");
        }
    }

    /// <summary>
    /// One bounded decoder step for the given token prefix. The bound (and provider recovery)
    /// applies per step: a cold GPU kernel hang is a property of a single native call, and a long
    /// transcript that legitimately takes many steps must not be cut off by a whole-loop timeout.
    /// Shared by the transcription loop and the language-identification step, which passes no <paramref name="cache"/>.
    /// </summary>
    private async Task<float[]> RunDecoderStepAsync(
        List<int> tokens,
        float[] encoderOutput,
        long[] encoderShape,
        WhisperDecoderCache? cache,
        CancellationToken cancellationToken)
        => (await RunDecoderStepAsync(tokens, encoderOutput, encoderShape, cache, alsoAt: null, cancellationToken)).Last;

    /// <summary>
    /// The same step, with the logits after the token at <paramref name="alsoAt"/> as well — null when the export emits the
    /// last position only.
    /// </summary>
    private async Task<(float[] Last, float[]? At)> RunDecoderStepAsync(
        List<int> tokens,
        float[] encoderOutput,
        long[] encoderShape,
        WhisperDecoderCache? cache,
        int? alsoAt,
        CancellationToken cancellationToken)
    {
        cache?.BeginStep();
        var (logits, at, session, present) = await _decoderSession.RunWithRecoveryAsync((session, runOptions) =>
        {
            var keep = cache is not null && !_decoderSession.IsGpuActive;
            var continues = keep && ReferenceEquals(cache!.Session, session);
            var step = continues ? tokens.TakeLast(1) : tokens;
            var ids = step.Select(t => (long)t).ToArray();

            var own = new List<OrtValue>();
            OrtValue Own(OrtValue value)
            {
                own.Add(value);
                return value;
            }

            try
            {
                var inputs = new Dictionary<string, OrtValue>
                {
                    [_actualTokenInputName] = Own(OrtValue.CreateTensorValueFromMemory(ids, [1, ids.Length])),
                    [_actualEncoderInputName] = Own(OrtValue.CreateTensorValueFromMemory(encoderOutput, encoderShape)),
                };
                if (_isMergedModel)
                {
                    inputs[UseCacheBranchName] = Own(OrtValue.CreateTensorValueFromMemory(new[] { continues }, [1]));
                    foreach (var (name, dims) in _pastKeyValueInputs)
                        inputs[name] = continues ? cache!.Past[name] : Own(CreateEmptyPast(dims));
                }

                // A cached step leaves the encoder's keys and values as they are, and exports return them empty.
                var kept = keep
                    ? _pastKeyValueInputs.Select(i => i.Name).Where(name => !continues || !IsEncoderPast(name)).ToList()
                    : [];
                var results = session.Run(runOptions, inputs, [_actualLogitsOutputName, .. kept.Select(PresentName)]);
                GC.KeepAlive(inputs);

                Own(results[0]);
                var values = new Dictionary<string, OrtValue>(kept.Count);
                for (var i = 0; i < kept.Count; i++)
                    values[kept[i]] = results[i + 1];
                var extra = alsoAt is { } position ? ExtractPositionLogits(results[0], position) : null;
                return (ExtractLastPositionLogits(results[0]), extra, session, values);
            }
            finally
            {
                foreach (var value in own)
                    value.Dispose();
            }
        }, cancellationToken: cancellationToken);

        cache?.EndStep(present.Count > 0 ? session : null, present);
        return (logits, at);
    }

    private static bool IsEncoderPast(string name) => name.Contains(".encoder.", StringComparison.Ordinal);

    private static string PresentName(string pastName) => string.Concat("present", pastName.AsSpan("past_key_values".Length));

    private OrtValue CreateEmptyPast(int[] dims) => OrtValue.CreateTensorValueFromMemory(
        Array.Empty<float>(),
        [1, dims[1] > 0 ? dims[1] : _numAttentionHeads, 0, dims[3] > 0 ? dims[3] : _headDim]);

    /// <summary>
    /// Copies the last position's logits out of a decoder output so the native result can be
    /// disposed before the step returns. Handles both export shapes: <c>[batch, seq_len, vocab]</c>
    /// (standard transformer output) and <c>[batch, vocab]</c> (decoder that only emits the last
    /// position). The vocab size is the model's, not the tokenizer's.
    /// </summary>
    private static float[] ExtractLastPositionLogits(OrtValue logits)
    {
        var shape = logits.GetTensorTypeAndShape().Shape;
        if (shape.Length is not (2 or 3))
            throw new InvalidOperationException($"Unexpected logits shape: [{string.Join(", ", shape)}]");

        return logits.GetTensorDataAsSpan<float>()[^(int)shape[^1]..].ToArray();
    }

    // The logits after one position of a [batch, seq_len, vocab] output; null for an output without that position.
    private static float[]? ExtractPositionLogits(OrtValue logits, int position)
    {
        var shape = logits.GetTensorTypeAndShape().Shape;
        if (shape.Length != 3 || position >= shape[1])
            return null;

        var vocabulary = (int)shape[2];
        return logits.GetTensorDataAsSpan<float>().Slice(position * vocabulary, vocabulary).ToArray();
    }

    /// <summary>
    /// Applies the hallucination-suppression guard and (in timestamp mode) the timestamp rules to one
    /// decode step's raw logits, then selects the next token: the argmax at temperature 0, otherwise a
    /// draw from the distribution scaled by <paramref name="temperature"/>. Mutates
    /// <paramref name="logits"/> in place — the filtering, never the temperature scaling, so the caller's
    /// log-probability is taken from the filtered logits. Extracted from the decode loop (same reasoning as
    /// <see cref="FinalizeSegments"/>) so a captured decode-step logit vector can exercise this
    /// exact selection logic directly, without a real ONNX session.
    /// </summary>
    internal int SelectNextToken(
        float[] logits, List<int> tokens, int[] initialTokens, TranscribeOptions? options, float temperature = 0f,
        double? audioSeconds = null, Random? random = null)
    {
        // No blanket repetition penalty. The reference decoder applies none, and neither do the
        // mainstream Whisper runtimes: speech legitimately reuses short tokens within a few tokens
        // of each other -- "the", ".", a sentence opener -- and dividing every recently used logit
        // by a constant taxes exactly those. Example: after "... about the
        // delayed order." the next sentence opens with "The", which was inside the ten-token window,
        // so end-of-text overtook it and the final sentence of a single-window clip was dropped --
        // deterministically, with the segment still claiming to cover the whole clip. The same tax
        // pushed "the" out mid-sentence ("update The budget sheet" on base, "update budget sheet" on
        // small). Degenerate loops are handled by the targeted guard below and by
        // TryDetectRepetitionCycle, which look at the shape of the tail instead of at every token.

        // Suppress specific tokens that cause hallucination loops
        if (tokens.Count > initialTokens.Length + 3)
        {
            var last3 = tokens.Skip(tokens.Count - 3).ToArray();
            if (last3[0] == last3[1] && last3[1] == last3[2])
            {
                // Three consecutive same tokens - heavily suppress this token
                var repeatedToken = last3[0];
                if (repeatedToken < logits.Length)
                {
                    logits[repeatedToken] = float.NegativeInfinity;
                }

                // A hard-suppression event means the model was mid-hallucination; end-of-text is
                // the other easy way out at exactly this point: a
                // captured decode trace showed EOT beating the real continuation token by a margin
                // as small as 0.165 immediately after this guard fired. Give EOT a soft penalty
                // here -- and only here -- so it has to clearly beat a real continuation rather
                // than merely edge it out right when the decoder was caught repeating itself.
                const float suppressionEotPenalty = 1.2f;
                var eot = _tokenizer.EndOfTextToken;
                if (eot < logits.Length)
                {
                    if (logits[eot] > 0)
                        logits[eot] /= suppressionEotPenalty;
                    else
                        logits[eot] *= suppressionEotPenalty;
                }
            }
        }

        if (options?.WordTimestamps == true)
        {
            ApplyTimestampRules(logits, tokens, initialTokens, audioSeconds);
        }

        return temperature > 0f ? Sample(logits, temperature, random ?? _random) : ArgMax(logits);
    }

    /// <summary>
    /// Where a window's draws come from: a generator seeded with <see cref="TranscribeOptions.Seed"/>
    /// when it is set, new for each window so every window decodes the same way each time; otherwise
    /// the decoder's own.
    /// </summary>
    internal Random DrawsFor(TranscribeOptions? options) =>
        options?.Seed is { } seed ? new Random(seed) : _random;

    /// <summary>
    /// Draws a token from softmax(<paramref name="logits"/> / <paramref name="temperature"/>). A token the
    /// filters set to negative infinity has probability zero and is never drawn.
    /// </summary>
    private static int Sample(float[] logits, float temperature, Random random)
    {
        var max = float.NegativeInfinity;
        foreach (var logit in logits)
        {
            if (logit > max) max = logit;
        }

        if (float.IsNegativeInfinity(max))
        {
            return ArgMax(logits);
        }

        var weights = new double[logits.Length];
        double total = 0;
        for (int i = 0; i < logits.Length; i++)
        {
            var weight = float.IsNegativeInfinity(logits[i]) ? 0 : Math.Exp((logits[i] - max) / temperature);
            weights[i] = weight;
            total += weight;
        }

        var target = random.NextDouble() * total;
        double cumulative = 0;
        for (int i = 0; i < weights.Length; i++)
        {
            cumulative += weights[i];
            if (weights[i] > 0 && target < cumulative)
            {
                return i;
            }
        }

        // Only reachable through rounding at the very top of the range.
        return ArgMax(logits);
    }

    // The latest a transcript may start: the reference decoder's max_initial_timestamp (1.0 s), as a
    // timestamp-token index (20 ms per token).
    private const int MaxInitialTimestampIndex = 50;

    // Seconds per timestamp token.
    private const double SecondsPerTimestamp = 0.02;

    /// <summary>
    /// The reference decoder's timestamp rules (openai/whisper <c>ApplyTimestampRules</c>), applied when
    /// segment timestamps are requested. A greedy decoder left alone almost never picks a timestamp after
    /// the first one, so without these "timestamp mode" produced one segment spanning the whole window.
    /// Rules: the no-timestamps token is never selected; timestamps come in pairs (after a pair, text;
    /// after a closing timestamp, not text); timestamps never go backwards and a segment cannot be empty;
    /// the first token is a timestamp within the first second; and when the timestamps together carry
    /// more probability than the single best text token, a timestamp is taken. With
    /// <paramref name="audioSeconds"/>, no timestamp lies past the window's real (unpadded) audio.
    /// </summary>
    internal void ApplyTimestampRules(float[] logits, List<int> tokens, int[] initialTokens, double? audioSeconds = null)
    {
        var timestampBegin = _tokenizer.TimestampBeginToken;
        var eot = _tokenizer.EndOfTextToken;
        if (timestampBegin >= logits.Length)
        {
            return;
        }

        var noTimestamps = _tokenizer.NoTimestampsToken;
        if (noTimestamps < logits.Length)
        {
            logits[noTimestamps] = float.NegativeInfinity;
        }

        var sampleBegin = initialTokens.Length;
        var sampled = tokens.Count - sampleBegin;
        var lastWasTimestamp = sampled >= 1 && tokens[^1] >= timestampBegin;
        var penultimateWasTimestamp = sampled < 2 || tokens[^2] >= timestampBegin;

        if (lastWasTimestamp)
        {
            if (penultimateWasTimestamp)
            {
                SuppressRange(logits, timestampBegin, logits.Length); // after a pair: text (or end of text)
            }
            else
            {
                SuppressRange(logits, 0, eot); // after a closing timestamp: no text
            }
        }

        var lastTimestamp = -1;
        for (var i = tokens.Count - 1; i >= sampleBegin; i--)
        {
            if (tokens[i] >= timestampBegin)
            {
                lastTimestamp = tokens[i];
                break;
            }
        }

        if (lastTimestamp >= 0)
        {
            // Never backwards; and unless this timestamp closes a segment, strictly forwards, so a
            // segment cannot have zero length (which would let the decoder loop on empty segments).
            var floor = lastWasTimestamp && !penultimateWasTimestamp ? lastTimestamp : lastTimestamp + 1;
            SuppressRange(logits, timestampBegin, Math.Min(floor, logits.Length));
        }

        // Never past the window's audio. A window shorter than 30 s is padded to 30 s, and the
        // timestamp range still spans all of it, so a decoder hallucinating over the padding could
        // close a segment seconds after the input ends. Once a segment
        // closes at the end of the audio nothing can follow: a new one could never be closed.
        if (audioSeconds is { } seconds)
        {
            var lastAllowed = timestampBegin + (int)Math.Floor(seconds / SecondsPerTimestamp + 1e-6);
            if (lastWasTimestamp && !penultimateWasTimestamp && lastTimestamp >= lastAllowed)
            {
                SuppressRange(logits, timestampBegin, logits.Length);
            }
            else
            {
                SuppressRange(logits, Math.Min(lastAllowed + 1, logits.Length), logits.Length);
            }
        }

        if (sampled == 0)
        {
            SuppressRange(logits, 0, timestampBegin);
            SuppressRange(logits, Math.Min(timestampBegin + MaxInitialTimestampIndex + 1, logits.Length), logits.Length);
        }

        // Probability mass. Both sides of the comparison share the softmax normaliser, so it cancels:
        // compare log(sum(exp(timestamp logits))) with the best text logit directly.
        var max = float.NegativeInfinity;
        for (var i = 0; i < logits.Length; i++)
        {
            if (logits[i] > max) max = logits[i];
        }

        if (float.IsNegativeInfinity(max))
        {
            return;
        }

        double timestampSum = 0;
        for (var i = timestampBegin; i < logits.Length; i++)
        {
            timestampSum += Math.Exp(logits[i] - max);
        }

        var maxText = float.NegativeInfinity;
        for (var i = 0; i < timestampBegin; i++)
        {
            if (logits[i] > maxText) maxText = logits[i];
        }

        if (timestampSum > 0 && Math.Log(timestampSum) + max > maxText)
        {
            SuppressRange(logits, 0, timestampBegin);
        }
    }

    private static void SuppressRange(float[] logits, int from, int to)
    {
        for (var i = Math.Max(0, from); i < to; i++)
        {
            logits[i] = float.NegativeInfinity;
        }
    }

    /// <summary>
    /// Reports whether the generated token tail has collapsed into a repeating cycle, and if so
    /// where that cycle starts in <paramref name="tokens"/>.
    /// </summary>
    /// <remarks>
    /// Finds the shortest period (the fundamental one) whose repetition explains the tail, then
    /// extends that period backwards as far as it holds. A tail qualifies only when the unit
    /// repeats at least <see cref="MinCycleRepeats"/> times <i>and</i> spans at least
    /// <see cref="MinCycleTokens"/> tokens, so ordinary repeated words are never mistaken for a
    /// decoder collapse: a period-1 tail has to be a dozen identical tokens, not three.
    /// <para>
    /// Only generated tokens are considered -- the prompt/SOT prefix is never part of a cycle.
    /// </para>
    /// </remarks>
    internal static bool TryDetectRepetitionCycle(
        IReadOnlyList<int> tokens,
        int generatedStart,
        out int cycleStartIndex)
    {
        cycleStartIndex = -1;
        var generated = tokens.Count - generatedStart;
        if (generated < MinCycleTokens)
            return false;

        for (int period = 1; period <= MaxCyclePeriod; period++)
        {
            if (generated < period * MinCycleRepeats)
                break;

            // The last `period` tokens are the candidate unit; walk backwards while each earlier
            // token still matches the one a full period ahead of it.
            var length = period;
            while (generated - length - 1 >= 0 &&
                   tokens[generatedStart + generated - length - 1] ==
                   tokens[generatedStart + generated - length - 1 + period])
            {
                length++;
            }

            if (length >= MinCycleTokens && length / period >= MinCycleRepeats)
            {
                cycleStartIndex = tokens.Count - length;
                return true;
            }
        }

        return false;
    }

    /// <summary>
    /// Flushes any segment still open when the decode loop ended (no closing timestamp token was
    /// generated), or — if no segment was ever opened at all (no-timestamps mode) — builds one
    /// segment from the full decoded token stream. Pure token/text logic with no ONNX involved,
    /// so it is independently unit-testable without a real decoder session.
    /// </summary>
    internal void FinalizeSegments(
        List<TranscriptionSegment> segments,
        List<int> tokens,
        int[] initialTokens,
        List<int> currentSegmentTokens,
        List<float> currentSegmentLogProbs,
        int segmentId,
        double currentSegmentStart,
        float? chunkNoSpeechProb,
        double chunkDurationSeconds)
    {
        // Handle remaining tokens as final segment
        if (currentSegmentTokens.Count > 0)
        {
            var segmentText = _tokenizer.Decode(
                currentSegmentTokens.ToArray().AsSpan(),
                skipSpecialTokens: true);

            if (!string.IsNullOrWhiteSpace(segmentText))
            {
                var trimmedText = segmentText.Trim();
                segments.Add(new TranscriptionSegment
                {
                    Id = segmentId,
                    Start = currentSegmentStart,
                    // No timestamp token was ever generated for this segment (decoder hit EOT
                    // before emitting one) — fall back to the chunk's actual pre-padding
                    // duration rather than the fixed 30s the encoder always pads/truncates to.
                    End = chunkDurationSeconds,
                    Text = trimmedText,
                    AvgLogProb = currentSegmentLogProbs.Count > 0
                        ? currentSegmentLogProbs.Average() : null,
                    NoSpeechProb = chunkNoSpeechProb,
                    CompressionRatio = SegmentPostProcessor.ComputeCompressionRatio(trimmedText)
                });
            }
        }

        // If no segments created (no timestamps mode), create single segment
        if (segments.Count == 0)
        {
            var allTokens = tokens.Skip(initialTokens.Length).ToArray();
            var fullText = _tokenizer.Decode(allTokens.AsSpan(), skipSpecialTokens: true);

            if (!string.IsNullOrWhiteSpace(fullText))
            {
                var trimmedText = fullText.Trim();
                segments.Add(new TranscriptionSegment
                {
                    Id = 0,
                    Start = 0,
                    // No timestamp tokens at all (no-timestamps mode, or decoder hit EOT
                    // immediately) — same fallback as above.
                    End = chunkDurationSeconds,
                    Text = trimmedText,
                    AvgLogProb = currentSegmentLogProbs.Count > 0
                        ? currentSegmentLogProbs.Average() : null,
                    NoSpeechProb = chunkNoSpeechProb,
                    CompressionRatio = SegmentPostProcessor.ComputeCompressionRatio(trimmedText)
                });
            }
        }
    }

    /// <summary>
    /// Computes the softmax probability of the selected language token
    /// over all language tokens in the logits.
    /// </summary>
    internal float ComputeLanguageTokenProbability(float[] logits, int selectedToken)
    {
        var start = _tokenizer.LanguageTokenStart;
        var end = Math.Min(_tokenizer.LanguageTokenEnd, logits.Length - 1);

        if (start > end || selectedToken < start || selectedToken > end)
            return 0f;

        // Numerically stable softmax: subtract max before exp
        var maxLogit = float.NegativeInfinity;
        for (int i = start; i <= end; i++)
        {
            if (logits[i] > maxLogit) maxLogit = logits[i];
        }

        float sumExp = 0f;
        for (int i = start; i <= end; i++)
        {
            sumExp += MathF.Exp(logits[i] - maxLogit);
        }

        return MathF.Exp(logits[selectedToken] - maxLogit) / sumExp;
    }

    /// <summary>
    /// Computes log probability of the selected token using log-softmax.
    /// </summary>
    private static float ComputeLogProb(float[] logits, int token)
    {
        // log P(token) = logits[token] - log(sum(exp(logits)))
        // For numerical stability: subtract max first
        var max = float.NegativeInfinity;
        for (int i = 0; i < logits.Length; i++)
        {
            if (logits[i] > max) max = logits[i];
        }

        float sumExp = 0f;
        for (int i = 0; i < logits.Length; i++)
        {
            sumExp += MathF.Exp(logits[i] - max);
        }

        return (logits[token] - max) - MathF.Log(sumExp);
    }

    /// <summary>
    /// Computes the probability that the current audio chunk contains no speech.
    /// Uses the no-speech token's softmax probability over the full vocabulary; null when the model has no such token.
    /// </summary>
    private float? ComputeNoSpeechProb(float[] logits)
    {
        var noSpeechToken = _tokenizer.NoSpeechToken;
        if (noSpeechToken >= logits.Length)
            return null;

        var max = float.NegativeInfinity;
        for (int i = 0; i < logits.Length; i++)
        {
            if (logits[i] > max) max = logits[i];
        }

        float sumExp = 0f;
        for (int i = 0; i < logits.Length; i++)
        {
            sumExp += MathF.Exp(logits[i] - max);
        }

        return MathF.Exp(logits[noSpeechToken] - max) / sumExp;
    }

    private static int ArgMax(float[] values)
    {
        int maxIndex = 0;
        float maxValue = values[0];

        for (int i = 1; i < values.Length; i++)
        {
            if (values[i] > maxValue)
            {
                maxValue = values[i];
                maxIndex = i;
            }
        }

        return maxIndex;
    }
}

/// <summary>
/// Result from the Whisper decoder.
/// </summary>
internal sealed class DecodingResult
{
    public required string Text { get; init; }
    public required string Language { get; init; }
    public float? LanguageProbability { get; init; }
    public required List<TranscriptionSegment> Segments { get; init; }
    public int TokenCount { get; init; }

    /// <summary>The temperature this result was decoded at.</summary>
    public float Temperature { get; init; }

    /// <summary>Mean log-probability over every selected token of the window (end-of-text included).</summary>
    public float? AvgLogProb { get; init; }

    /// <summary>No-speech probability read at the window's first decoder step.</summary>
    public float? NoSpeechProb { get; init; }

    /// <summary>Compression ratio of the window's full text.</summary>
    public float? CompressionRatio { get; init; }

    /// <summary>
    /// How many leading <see cref="Segments"/> a timestamp token closed. The rest (at most one) is an
    /// open segment the window ended inside of, whose end is only the window's length.
    /// </summary>
    public int ClosedSegmentCount { get; init; }

    /// <summary>Window-relative end, in seconds, of the last closed segment; null when none closed.</summary>
    public double? LastClosedSegmentEnd { get; init; }
}

/// <summary>
/// Outcome of Whisper's language-identification step: the ISO 639-1 code of the most likely
/// language token and its softmax probability over the language-token range.
/// </summary>
internal sealed record LanguageDetection(string Language, float Probability);
