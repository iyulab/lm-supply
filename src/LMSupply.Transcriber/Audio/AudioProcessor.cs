using System.Collections.Concurrent;
using System.Diagnostics;
using System.Numerics.Tensors;
using NAudio.Wave;
using NAudio.Wave.SampleProviders;
using NLayer.NAudioSupport;

namespace LMSupply.Transcriber.Audio;

/// <summary>
/// Processes audio files for Whisper model input.
/// Handles resampling, mono conversion, and mel spectrogram computation.
/// </summary>
internal static class AudioProcessor
{
    internal const int WhisperSampleRate = 16000;
    private const int HopLength = 160;
    private const int ChunkLengthSeconds = 30;

    /// <summary>Samples in one 30 s encoder window (480 000).</summary>
    internal const int NumSamples = WhisperSampleRate * ChunkLengthSeconds;

    /// <summary>
    /// Shortest trailing remainder (in samples) that still becomes its own window: 500 ms. A shorter
    /// tail zero-padded to the 30 s window is a chunk of silence with a sliver of sound at the start,
    /// and Whisper hallucinates text into it — a 60.07 s file produced a segment at 60→70 s reading
    /// "[BLANK_AUDIO]" (auto) or a polite sign-off (with a language hint). Whisper's own front ends
    /// apply a minimum of a few hundred milliseconds for the same reason.
    /// </summary>
    public const int MinTailSamples = WhisperSampleRate / 2;

    /// <summary>
    /// Loads audio from a file and converts to float samples at 16kHz mono.
    /// </summary>
    /// <param name="audioPath">Path to the audio file.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>Float array of audio samples normalized to [-1, 1].</returns>
    public static async Task<float[]> LoadAudioAsync(string audioPath, CancellationToken cancellationToken = default)
    {
        return await Task.Run(() => LoadAudio(audioPath), cancellationToken);
    }

    /// <summary>
    /// Loads audio from a stream and converts to float samples at 16kHz mono.
    /// </summary>
    /// <param name="audioStream">Stream containing audio data.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>Float array of audio samples normalized to [-1, 1].</returns>
    public static async Task<float[]> LoadAudioAsync(Stream audioStream, CancellationToken cancellationToken = default)
    {
        // Copy to memory stream for NAudio compatibility
        using var memoryStream = new MemoryStream();
        await audioStream.CopyToAsync(memoryStream, cancellationToken);
        memoryStream.Position = 0;

        return await Task.Run(() => LoadAudioFromStream(memoryStream), cancellationToken);
    }

    /// <summary>
    /// Loads audio from a byte array and converts to float samples at 16kHz mono.
    /// </summary>
    /// <param name="audioData">Byte array containing audio data.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>Float array of audio samples normalized to [-1, 1].</returns>
    public static async Task<float[]> LoadAudioAsync(byte[] audioData, CancellationToken cancellationToken = default)
    {
        using var memoryStream = new MemoryStream(audioData);
        return await Task.Run(() => LoadAudioFromStream(memoryStream), cancellationToken);
    }

    /// <summary>
    /// The refusal of audio that holds no bytes: a recording that never started, a file truncated to nothing. The decoders
    /// would fail on it with an end-of-stream error that does not say the audio is empty.
    /// </summary>
    private static InvalidDataException EmptyAudio(string source) =>
        new($"The audio is empty ({source} holds 0 bytes), so there is nothing to transcribe. Record or supply audio first.");

    /// <summary>
    /// Runs a decoder and holds its result to what the callers rely on: input that is no audio format the library reads surfaces as
    /// <see cref="InvalidDataException"/> (the decoder's <see cref="FormatException"/> says it in the decoder's words, and is no type a
    /// caller can tell from a bug), and audio that decodes to no samples is refused instead of being handed to the model, which
    /// answers silence with a sentence of its own.
    /// </summary>
    private static float[] Decoded(Func<float[]> decode, string source)
    {
        float[] samples;
        try
        {
            samples = decode();
        }
        catch (FormatException ex)
        {
            throw new InvalidDataException(
                $"The audio ({source}) is not in a format this library reads (WAV, MP3, or Opus in WebM or Ogg): {ex.Message}", ex);
        }

        if (samples.Length == 0)
            throw new InvalidDataException($"The audio ({source}) holds no samples, so there is nothing to transcribe. Record or supply audio first.");

        return samples;
    }

    private static float[] LoadAudio(string audioPath) =>
        Decoded(() => ReadAudioFile(audioPath), $"the file '{Path.GetFileName(audioPath)}'");

    private static float[] ReadAudioFile(string audioPath)
    {
        // The length through the cache manager: a file that is a link (an audio file linked into place) is read at its target's size.
        if (LMSupply.Download.CacheManager.TryGetContentLength(audioPath, out var fileLength) && fileLength == 0)
            throw EmptyAudio($"the file '{Path.GetFileName(audioPath)}'");

        // Recorder containers (WebM, Ogg, MP4) are recognised from their bytes, whatever the extension.
        if (RecorderContainer(audioPath) != OpusAudio.Container.Unknown)
        {
            using var recording = new MemoryStream(File.ReadAllBytes(audioPath));
            return LoadAudioFromStream(recording);
        }

        // NAudio 3.0's cross-platform build dropped its bundled MP3 decoder — AudioFileReader throws for .mp3 input on this project's plain
        // net10.0 TFM. NLayer.NAudioSupport plugs a pure-managed MP3 decoder into NAudio's own
        // Mp3FileReader, keeping this fully cross-platform (no Windows-only reader reintroduced,
        // same reasoning as the WdlResamplingSampleProvider choice below).
        using WaveStream reader = string.Equals(Path.GetExtension(audioPath), ".mp3", StringComparison.OrdinalIgnoreCase)
            ? new Mp3FileReaderBase(audioPath, wf => new Mp3FrameDecompressor(wf))
            : new AudioFileReader(audioPath);
        return ProcessAudioReader(reader);
    }

    private static float[] LoadAudioFromStream(MemoryStream stream) =>
        Decoded(() => ReadAudioStream(stream), "the stream or byte array");

    private static float[] ReadAudioStream(MemoryStream stream)
    {
        // The same processing as a file: mono, then resampled to 16 kHz. This path used to read the WAV as it was —
        // a 44.1 kHz stereo stream came back as 16 000 samples per second of *interleaved 44.1 kHz frames*, audio at
        // the wrong speed that the model transcribed as noise — and an MP3 stream threw, though the file overload
        // decodes MP3. A stream has no extension, so the container is recognised from its first bytes.
        Span<byte> head = stackalloc byte[16];
        var start = stream.Position;
        var headLength = stream.Read(head);
        stream.Position = start;
        if (headLength == 0)
            throw EmptyAudio("the stream or byte array");

        switch (OpusAudio.Detect(head[..headLength]))
        {
            case OpusAudio.Container.WebM:
            case OpusAudio.Container.Ogg:
                // What a browser records (MediaRecorder: WebM/Opus in Chromium, Ogg/Opus in Firefox).
                return ResampleMono(OpusAudio.DecodeToMono(stream.ToArray()), OpusAudio.SampleRate);
            case OpusAudio.Container.Mp4:
                throw new NotSupportedException(
                    "MP4/AAC audio (Safari MediaRecorder, .m4a) is not supported: this library decodes WAV, MP3 and " +
                    "Opus in WebM or Ogg with managed code only. Record WebM/Opus or Ogg/Opus, or convert to WAV.");
        }

        using WaveStream reader = LooksLikeMp3(stream)
            ? new Mp3FileReaderBase(stream, wf => new Mp3FrameDecompressor(wf))
            : new WaveFileReader(stream);
        return ProcessAudioReader(reader);
    }

    /// <summary>
    /// An ID3v2 tag or an MPEG audio frame sync (11 set bits) at the start; a RIFF/WAVE header is not. The stream is left at
    /// its start.
    /// </summary>
    internal static bool LooksLikeMp3(MemoryStream stream)
    {
        Span<byte> head = stackalloc byte[3];
        var start = stream.Position;
        var read = stream.Read(head);
        stream.Position = start;
        if (read < 2)
            return false;
        if (read == 3 && head[0] == (byte)'I' && head[1] == (byte)'D' && head[2] == (byte)'3')
            return true;
        return head[0] == 0xFF && (head[1] & 0xE0) == 0xE0;
    }

    private static OpusAudio.Container RecorderContainer(string path)
    {
        Span<byte> head = stackalloc byte[16];
        using var file = File.OpenRead(path);
        var read = file.Read(head);
        return OpusAudio.Detect(head[..read]);
    }

    /// <summary>Mono samples at <paramref name="sampleRate"/> resampled to Whisper's 16 kHz.</summary>
    private static float[] ResampleMono(float[] samples, int sampleRate)
    {
        if (sampleRate == WhisperSampleRate)
            return samples;

        var provider = new WdlResamplingSampleProvider(new FloatArraySampleProvider(samples, sampleRate), WhisperSampleRate);
        return ProcessSampleProvider(provider, TimeSpan.FromSeconds((double)samples.Length / sampleRate));
    }

    private sealed class FloatArraySampleProvider(float[] samples, int sampleRate) : ISampleProvider
    {
        private int _position;

        public WaveFormat WaveFormat { get; } = WaveFormat.CreateIeeeFloatWaveFormat(sampleRate, 1);

        public int Read(Span<float> buffer)
        {
            var count = Math.Min(buffer.Length, samples.Length - _position);
            samples.AsSpan(_position, count).CopyTo(buffer);
            _position += count;
            return count;
        }
    }

    private static float[] ProcessAudioReader(WaveStream reader)
    {
        // AudioFileReader already implements ISampleProvider directly (with volume control);
        // Mp3FileReader does not, so it needs the ToSampleProvider() wrap ToMono() requires.
        ISampleProvider sampleProvider = (reader as ISampleProvider ?? reader.ToSampleProvider()).ToMono();

        // Resample if necessary. WdlResamplingSampleProvider (pure managed, cross-platform)
        // replaces MediaFoundationResampler here: the latter wraps a Windows Media Foundation COM
        // API and is unavailable on this project's cross-platform net10.0 TFM (NAudio 3.0 gates it
        // behind a Windows-specific surface) — chasing it into a Windows-conditional build would
        // reintroduce a platform dependency this library never actually needed.
        if (sampleProvider.WaveFormat.SampleRate != WhisperSampleRate)
        {
            sampleProvider = new WdlResamplingSampleProvider(sampleProvider, WhisperSampleRate);
        }

        return ProcessSampleProvider(sampleProvider, reader.TotalTime);
    }

    private static float[] ProcessSampleProvider(ISampleProvider provider, TimeSpan duration)
    {
        var totalSamples = (int)(duration.TotalSeconds * WhisperSampleRate);
        var samples = new float[totalSamples];
        var read = provider.Read(samples.AsSpan(0, totalSamples));

        if (read < totalSamples)
        {
            Array.Resize(ref samples, read);
        }

        return samples;
    }

    /// <summary>
    /// Pads or truncates audio to exactly 30 seconds (480000 samples).
    /// </summary>
    /// <param name="samples">Input audio samples.</param>
    /// <returns>Padded/truncated audio samples.</returns>
    public static float[] PadOrTruncate(float[] samples)
    {
        if (samples.Length == NumSamples)
            return samples;

        var result = new float[NumSamples];

        if (samples.Length > NumSamples)
        {
            // Truncate
            Array.Copy(samples, result, NumSamples);
        }
        else
        {
            // Pad with zeros
            Array.Copy(samples, result, samples.Length);
        }

        return result;
    }

    /// <summary>
    /// Computes the log-mel spectrogram for Whisper input.
    /// </summary>
    /// <param name="samples">Audio samples at 16kHz.</param>
    /// <param name="numMelBins">Number of mel frequency bins (80 or 128).</param>
    /// <returns>Log-mel spectrogram tensor [1, numMelBins, 3000].</returns>
    public static float[] ComputeLogMelSpectrogram(float[] samples, int numMelBins = 80)
    {
        samples = PadOrTruncate(samples);

        const int numFrames = 3000; // 30 seconds * 16000 / 160
        const int numFreqBins = NFft / 2 + 1;
        var (cosines, sines) = s_windowedDft.Value;
        var melFilters = s_melFilters.GetOrAdd(numMelBins, static bins => CreateMelFilterBank(NFft, bins, WhisperSampleRate));

        var logMelSpec = new float[numMelBins * numFrames];
        var padded = PadReflected(samples, NFft / 2);
        Span<float> power = stackalloc float[numFreqBins];
        var maxVal = float.NegativeInfinity;
        for (var t = 0; t < numFrames; t++)
        {
            // Centred on t * hop, as the reference frames it.
            var frame = padded.AsSpan(t * HopLength, NFft);
            if (frame.ContainsAnyExcept(0f))
            {
                for (var k = 0; k < numFreqBins; k++)
                {
                    var re = TensorPrimitives.Dot(frame, cosines.AsSpan(k * NFft, NFft));
                    var im = TensorPrimitives.Dot(frame, sines.AsSpan(k * NFft, NFft));
                    power[k] = re * re + im * im;
                }
            }
            else
            {
                power.Clear(); // the padding after a short recording
            }

            for (var m = 0; m < numMelBins; m++)
            {
                var mel = TensorPrimitives.Dot(power, melFilters.AsSpan(m * numFreqBins, numFreqBins));
                var logMel = MathF.Log10(MathF.Max(mel, 1e-10f));
                maxVal = MathF.Max(maxVal, logMel);
                logMelSpec[m * numFrames + t] = logMel;
            }
        }

        for (var i = 0; i < logMelSpec.Length; i++)
            logMelSpec[i] = (MathF.Max(logMelSpec[i], maxVal - 8.0f) + 4.0f) / 4.0f;

        return logMelSpec;
    }

    private const int NFft = 400;

    // [bin * NFft + sample], the Hann window already applied. A dot product with each of the 201 bins is cheaper than a
    // general FFT here: 400 is not a power of two, and the products vectorize.
    private static readonly Lazy<(float[] Cosines, float[] Sines)> s_windowedDft = new(static () =>
    {
        var window = CreateHannWindow(NFft);
        var cosines = new float[(NFft / 2 + 1) * NFft];
        var sines = new float[cosines.Length];
        for (var k = 0; k <= NFft / 2; k++)
        {
            for (var n = 0; n < NFft; n++)
            {
                var (sin, cos) = Math.SinCos(2 * Math.PI * (k * n % NFft) / NFft);
                cosines[k * NFft + n] = (float)(window[n] * cos);
                sines[k * NFft + n] = (float)(window[n] * sin);
            }
        }

        return (cosines, sines);
    });

    // By the number of mel bins (80 or 128); [mel * bins + bin].
    private static readonly ConcurrentDictionary<int, float[]> s_melFilters = new();

    private static float[] PadReflected(float[] samples, int count)
    {
        var padded = new float[samples.Length + 2 * count];
        samples.CopyTo(padded, count);
        for (var i = 1; i <= count; i++)
        {
            padded[count - i] = samples[i];
            padded[count + samples.Length - 1 + i] = samples[samples.Length - 1 - i];
        }

        return padded;
    }

    private static float[] CreateHannWindow(int length)
    {
        var window = new float[length];
        for (int i = 0; i < length; i++)
        {
            window[i] = 0.5f * (1 - MathF.Cos(2 * MathF.PI * i / length));
        }
        return window;
    }

    private static float[] CreateMelFilterBank(int nFft, int numMelBins, int sampleRate)
    {
        var numFreqBins = nFft / 2 + 1;
        var melFilters = new float[numMelBins * numFreqBins];

        var fMin = 0f;
        var fMax = sampleRate / 2f;
        var melMin = HzToMel(fMin);
        var melMax = HzToMel(fMax);

        var melPoints = new float[numMelBins + 2];
        for (int i = 0; i < melPoints.Length; i++)
        {
            melPoints[i] = MelToHz(melMin + (melMax - melMin) * i / (numMelBins + 1));
        }

        var fftFreqs = new float[nFft / 2 + 1];
        for (int i = 0; i < fftFreqs.Length; i++)
        {
            fftFreqs[i] = (float)sampleRate * i / nFft;
        }

        for (int m = 0; m < numMelBins; m++)
        {
            for (int k = 0; k < fftFreqs.Length; k++)
            {
                if (fftFreqs[k] >= melPoints[m] && fftFreqs[k] <= melPoints[m + 1])
                {
                    melFilters[m * numFreqBins + k] = (fftFreqs[k] - melPoints[m]) / (melPoints[m + 1] - melPoints[m]);
                }
                else if (fftFreqs[k] >= melPoints[m + 1] && fftFreqs[k] <= melPoints[m + 2])
                {
                    melFilters[m * numFreqBins + k] = (melPoints[m + 2] - fftFreqs[k]) / (melPoints[m + 2] - melPoints[m + 1]);
                }
            }
        }

        // Apply Slaney normalization (librosa's default for Whisper compatibility)
        // This normalizes each filter to have approximately constant energy per channel
        // Formula: enorm = 2.0 / (mel_f[m+2] - mel_f[m])
        for (int m = 0; m < numMelBins; m++)
        {
            float enorm = 2.0f / (melPoints[m + 2] - melPoints[m]);
            for (int k = 0; k < fftFreqs.Length; k++)
            {
                melFilters[m * numFreqBins + k] *= enorm;
            }
        }

        return melFilters;
    }

    // Slaney mel scale (librosa default, used by OpenAI Whisper)
    // Linear below 1000 Hz, logarithmic above
    private const float SlaneyFMin = 0f;
    private const float SlaneyFSp = 200f / 3f; // 66.667 Hz per mel below 1000 Hz
    private const float SlaneyMinLogHz = 1000f;
    private const float SlaneyMinLogMel = (SlaneyMinLogHz - SlaneyFMin) / SlaneyFSp; // 15.0
    private static readonly float SlaneyLogStep = MathF.Log(6.4f) / 27f;

    private static float HzToMel(float hz)
    {
        if (hz < SlaneyMinLogHz)
            return (hz - SlaneyFMin) / SlaneyFSp;
        return SlaneyMinLogMel + MathF.Log(hz / SlaneyMinLogHz) / SlaneyLogStep;
    }

    private static float MelToHz(float mel)
    {
        if (mel < SlaneyMinLogMel)
            return SlaneyFMin + SlaneyFSp * mel;
        return SlaneyMinLogHz * MathF.Exp(SlaneyLogStep * (mel - SlaneyMinLogMel));
    }

    /// <summary>
    /// Extracts a 30-second chunk starting at the given sample position.
    /// The chunk is zero-padded if there aren't enough remaining samples.
    /// </summary>
    /// <param name="samples">Full audio samples.</param>
    /// <param name="startPosition">Start position in samples.</param>
    /// <returns>A 30-second (480000 samples) chunk.</returns>
    public static float[] ExtractChunk(float[] samples, int startPosition)
    {
        var chunk = new float[NumSamples];
        var remaining = Math.Min(NumSamples, samples.Length - startPosition);
        if (remaining > 0)
            Array.Copy(samples, startPosition, chunk, 0, remaining);
        return chunk;
    }

    /// <summary>
    /// Converts seconds to sample position.
    /// </summary>
    public static int SecondsToSamples(double seconds) => (int)(seconds * WhisperSampleRate);

    /// <summary>
    /// Gets the duration of audio samples in seconds.
    /// </summary>
    /// <param name="samples">Audio samples.</param>
    /// <returns>Duration in seconds.</returns>
    public static double GetDurationSeconds(float[] samples) => (double)samples.Length / WhisperSampleRate;
}
