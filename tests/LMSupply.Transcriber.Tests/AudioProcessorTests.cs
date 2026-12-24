using AwesomeAssertions;
using LMSupply.Transcriber.Audio;

namespace LMSupply.Transcriber.Tests;

/// <summary>
/// Tests for AudioProcessor static helper methods, mostly pure math functions plus one
/// LoadAudioAsync MP3 file-decode regression test.
/// </summary>
public class AudioProcessorTests
{
    private const int WhisperSampleRate = 16000;
    private const int NumSamples = WhisperSampleRate * 30; // 480000

    // --- PadOrTruncate ---

    [Fact]
    public void PadOrTruncate_ExactLength_ShouldReturnSameArray()
    {
        var samples = new float[NumSamples];
        samples[0] = 1.0f;

        var result = AudioProcessor.PadOrTruncate(samples);

        result.Should().BeSameAs(samples, "exact length returns same reference");
    }

    [Fact]
    public void PadOrTruncate_ShorterThanChunk_ShouldPadWithZeros()
    {
        var samples = new float[] { 0.5f, -0.5f, 1.0f };

        var result = AudioProcessor.PadOrTruncate(samples);

        result.Length.Should().Be(NumSamples);
        result[0].Should().Be(0.5f);
        result[1].Should().Be(-0.5f);
        result[2].Should().Be(1.0f);
        result[3].Should().Be(0f, "padded with zeros");
        result[NumSamples - 1].Should().Be(0f, "last element is zero");
    }

    [Fact]
    public void PadOrTruncate_LongerThanChunk_ShouldTruncate()
    {
        var samples = new float[NumSamples + 1000];
        samples[0] = 0.1f;
        samples[NumSamples - 1] = 0.9f;
        samples[NumSamples] = -1.0f; // beyond chunk

        var result = AudioProcessor.PadOrTruncate(samples);

        result.Length.Should().Be(NumSamples);
        result[0].Should().Be(0.1f);
        result[NumSamples - 1].Should().Be(0.9f);
    }

    [Fact]
    public void PadOrTruncate_EmptyArray_ShouldReturnZeroPaddedArray()
    {
        var samples = Array.Empty<float>();

        var result = AudioProcessor.PadOrTruncate(samples);

        result.Length.Should().Be(NumSamples);
        result.Should().OnlyContain(x => x == 0f);
    }

    [Fact]
    public void PadOrTruncate_SingleSample_ShouldPreserveAndPad()
    {
        var samples = new float[] { 0.42f };

        var result = AudioProcessor.PadOrTruncate(samples);

        result.Length.Should().Be(NumSamples);
        result[0].Should().Be(0.42f);
        result[1].Should().Be(0f);
    }

    // --- GetDurationSeconds ---

    [Theory]
    [InlineData(0, 0.0)]
    [InlineData(16000, 1.0)]
    [InlineData(480000, 30.0)]
    [InlineData(32000, 2.0)]
    [InlineData(8000, 0.5)]
    public void GetDurationSeconds_ShouldComputeCorrectly(int sampleCount, double expectedSeconds)
    {
        var samples = new float[sampleCount];

        AudioProcessor.GetDurationSeconds(samples).Should().BeApproximately(expectedSeconds, 0.0001);
    }

    [Fact]
    public void GetDurationSeconds_LargeAudio_ShouldBeAccurate()
    {
        // 5 minutes of audio
        var samples = new float[16000 * 300];

        AudioProcessor.GetDurationSeconds(samples).Should().BeApproximately(300.0, 0.0001);
    }

    // --- ComputeLogMelSpectrogram ---

    // Values of the reference implementation's formula (centred frames, reflected edges, Slaney filters) over the same signal,
    // computed in double precision. Uncentred frames give other values wherever the signal changes.
    [Theory]
    [InlineData(80, -0.58507, new[] { 1.2307, 0.4020, -0.1792, -0.3619, -0.5979, -0.1889, 0.3353, -0.5979 })]
    [InlineData(128, -0.53754, new[] { 1.2108, 1.2704, -0.5489, -0.5489, -0.5489, -0.1173, 0.3538, -0.5489 })]
    public void ComputeLogMelSpectrogram_MatchesTheReference(int numMelBins, double mean, double[] expected)
    {
        (int Mel, int Frame)[] at = [(5, 0), (10, 1), (20, 50), (40, 100), (60, 150), (70, 199), (30, 200), (30, 2999)];
        var samples = Enumerable.Range(0, 32000).Select(i => i / 16000.0)
            .Select(t => (float)(0.4 * Math.Sin(2 * Math.PI * (200 * t + 900 * t * t)) + 0.1 * Math.Cos(2 * Math.PI * 3000 * t)))
            .ToArray();

        var result = AudioProcessor.ComputeLogMelSpectrogram(samples, numMelBins);

        at.Select((x, i) => Math.Abs(result[x.Mel * 3000 + x.Frame] - expected[i])).Should().OnlyContain(difference => difference < 0.002);
        result.Average(x => (double)x).Should().BeApproximately(mean, 0.0005);
    }

    [Fact]
    public void ComputeLogMelSpectrogram_SilentAudio_ShouldReturnCorrectShape()
    {
        var samples = new float[NumSamples]; // all zeros (silence)

        var result = AudioProcessor.ComputeLogMelSpectrogram(samples, numMelBins: 80);

        // Shape: numMelBins * numFrames = 80 * 3000 = 240000
        result.Length.Should().Be(80 * 3000);
    }

    [Fact]
    public void ComputeLogMelSpectrogram_128MelBins_ShouldReturnCorrectShape()
    {
        var samples = new float[NumSamples];

        var result = AudioProcessor.ComputeLogMelSpectrogram(samples, numMelBins: 128);

        result.Length.Should().Be(128 * 3000);
    }

    [Fact]
    public void ComputeLogMelSpectrogram_ShortAudio_ShouldPadAndCompute()
    {
        // Shorter than 30s - should be padded internally
        var samples = new float[16000]; // 1 second

        var result = AudioProcessor.ComputeLogMelSpectrogram(samples);

        result.Length.Should().Be(80 * 3000);
    }

    [Fact]
    public void ComputeLogMelSpectrogram_Values_ShouldBeNormalized()
    {
        // Create a simple sine wave
        var samples = new float[NumSamples];
        for (int i = 0; i < samples.Length; i++)
        {
            samples[i] = MathF.Sin(2 * MathF.PI * 440 * i / WhisperSampleRate); // 440 Hz sine
        }

        var result = AudioProcessor.ComputeLogMelSpectrogram(samples);

        // After normalization: (logMel + 4.0) / 4.0
        // Values should be finite and within a reasonable range
        result.Should().OnlyContain(x => float.IsFinite(x));
    }

    // --- LoadAudioAsync ---

    [Fact]
    public async Task LoadAudioAsync_RealMp3File_DecodesViaNLayer()
    {
        // Regression test: NAudio 3.0's cross-platform net10.0
        // asset dropped its bundled MP3 decoder entirely, so AudioFileReader threw "MP3 is not
        // supported by the cross-platform build of NAudio" for any .mp3 input. Decodes a real,
        // checked-in MP3 (a 1s 440Hz tone encoded via LAME, not a WAV renamed to .mp3) so this
        // exercises the actual Mp3FileReaderBase + NLayer decode path added to fix it. The
        // fixture is checked in rather than encoded at test time because LAME encoding requires
        // a Windows-only native library — the decode path under test is cross-platform and the
        // test needs to actually run on the cross-platform CI runners.
        const double durationSeconds = 1.0;
        var mp3Path = Path.Combine(AppContext.BaseDirectory, "Fixtures", "tone-440hz-1s.mp3");

        var samples = await AudioProcessor.LoadAudioAsync(mp3Path, TestContext.Current.CancellationToken);

        // Resampled to Whisper's 16kHz; tolerant range accounts for LAME encoder priming
        // and decoder frame alignment rather than asserting an exact sample count.
        var expectedSamples = (int)(durationSeconds * WhisperSampleRate);
        samples.Should().NotBeEmpty();
        samples.Length.Should().BeInRange((int)(expectedSamples * 0.9), (int)(expectedSamples * 1.3));
        samples.Should().Contain(s => s != 0f, "a decoded 440Hz tone should not be silent");
    }
    // --- LoadAudioAsync(Stream): the same result as the file overload ---

    // A 44.1 kHz stereo WAV used to come back from the stream overload un-resampled and still interleaved (16 000
    // "samples" per second of 44.1 kHz frames, audio at the wrong speed). It now matches the file overload.
    [Fact]
    public async Task LoadAudioAsync_StereoWavStream_MatchesTheFileOverload()
    {
        var path = Path.Combine(Path.GetTempPath(), $"lms-stereo-{Guid.NewGuid():N}.wav");
        try
        {
            WriteStereoTone(path, sampleRate: 44100, seconds: 1.0);
            var fromFile = await AudioProcessor.LoadAudioAsync(path, TestContext.Current.CancellationToken);
            await using var stream = File.OpenRead(path);
            var fromStream = await AudioProcessor.LoadAudioAsync(stream, TestContext.Current.CancellationToken);

            fromFile.Length.Should().BeInRange(15800, 16200, "one second at 16 kHz");
            fromStream.Length.Should().Be(fromFile.Length);
            Correlation(fromFile, fromStream).Should().BeGreaterThan(0.999);
        }
        finally
        {
            File.Delete(path);
        }
    }

    // The file overload decodes MP3; the stream overload threw. A stream has no extension, so the container is sniffed.
    [Fact]
    public async Task LoadAudioAsync_Mp3Stream_MatchesTheFileOverload()
    {
        var mp3Path = Path.Combine(AppContext.BaseDirectory, "Fixtures", "tone-440hz-1s.mp3");
        var fromFile = await AudioProcessor.LoadAudioAsync(mp3Path, TestContext.Current.CancellationToken);

        var fromBytes = await AudioProcessor.LoadAudioAsync(await File.ReadAllBytesAsync(mp3Path, TestContext.Current.CancellationToken), TestContext.Current.CancellationToken);

        fromBytes.Length.Should().Be(fromFile.Length);
        Correlation(fromFile, fromBytes).Should().BeGreaterThan(0.999);
    }

    [Theory]
    [InlineData(new byte[] { (byte)'I', (byte)'D', (byte)'3', 4 }, true)]
    [InlineData(new byte[] { 0xFF, 0xFB, 0x90, 0x00 }, true)]
    [InlineData(new byte[] { (byte)'R', (byte)'I', (byte)'F', (byte)'F' }, false)]
    public void LooksLikeMp3_RecognisesTheContainer(byte[] head, bool expected)
    {
        using var stream = new MemoryStream(head);

        AudioProcessor.LooksLikeMp3(stream).Should().Be(expected);
        stream.Position.Should().Be(0);
    }

    private static void WriteStereoTone(string path, int sampleRate, double seconds)
    {
        using var writer = new NAudio.Wave.WaveFileWriter(path, new NAudio.Wave.WaveFormat(sampleRate, 16, 2));
        var frames = (int)(sampleRate * seconds);
        for (var i = 0; i < frames; i++)
        {
            var value = (float)(0.5 * Math.Sin(2 * Math.PI * 440 * i / sampleRate));
            writer.WriteSample(value); // left
            writer.WriteSample(value); // right
        }
    }

    private static double Correlation(float[] a, float[] b)
    {
        var n = Math.Min(a.Length, b.Length);
        double ma = 0, mb = 0;
        for (var i = 0; i < n; i++) { ma += a[i]; mb += b[i]; }
        ma /= n; mb /= n;
        double num = 0, da = 0, db = 0;
        for (var i = 0; i < n; i++)
        {
            num += (a[i] - ma) * (b[i] - mb);
            da += (a[i] - ma) * (a[i] - ma);
            db += (b[i] - mb) * (b[i] - mb);
        }
        return num / Math.Sqrt(da * db);
    }
}
