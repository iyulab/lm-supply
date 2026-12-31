using AwesomeAssertions;
using LMSupply.Transcriber.Audio;

namespace LMSupply.Transcriber.Tests;

/// <summary>
/// The no-speech probability of a real Whisper model (excluded from CI via <c>Category=Integration</c>; the model is
/// downloaded on first run): near 1 for noise and near 0 for speech, so noise is not written as words. Read after the
/// language and task tokens, where it was taken before, it is 0 for both.
/// </summary>
[Trait("Category", "Integration")]
public sealed class WhisperNoSpeechConformanceTests
{
    private const string Model = "onnx-community/whisper-base";
    private const int Rate = AudioProcessor.WhisperSampleRate;

    [Fact]
    public async Task NoiseAlone_WritesNothing()
    {
        var ct = TestContext.Current.CancellationToken;
        await using var model = await LocalTranscriber.LoadAsync(Model, cancellationToken: ct);

        var result = await model.TranscribeAsync(Wav(Noise(40)), cancellationToken: ct);
        var kept = await model.TranscribeAsync(Wav(Noise(40)), new TranscribeOptions { NoSpeechThreshold = 2f, Seed = 1 }, ct);

        result.Segments.Should().BeEmpty();
        result.Text.Should().BeEmpty();
        kept.Segments.Should().NotBeEmpty("without the threshold the model writes something for noise");
        kept.Segments.Should().OnlyContain(s => s.NoSpeechProb > 0.6f);
    }

    // The probability is read without the prompt: behind one, clear speech read above the threshold.
    [Fact]
    public async Task APrompt_DoesNotChangeTheProbability()
    {
        var ct = TestContext.Current.CancellationToken;
        await using var model = await LocalTranscriber.LoadAsync(Model, cancellationToken: ct);
        var speech = await AudioProcessor.LoadAudioAsync(
            Path.Combine(AppContext.BaseDirectory, "Fixtures", "korean-meeting-notice-11s.wav"), ct);

        var plain = await model.TranscribeAsync(Wav(speech), cancellationToken: ct);
        var prompted = await model.TranscribeAsync(Wav(speech), new TranscribeOptions { InitialPrompt = "회의록. 참석자: 이서연, 김민준." }, ct);
        var noise = await model.TranscribeAsync(Wav(Noise(40)), new TranscribeOptions { InitialPrompt = "회의록. 참석자: 이서연, 김민준." }, ct);

        prompted.Segments[0].NoSpeechProb.Should().BeApproximately(plain.Segments[0].NoSpeechProb!.Value, 0.01f);
        noise.Segments.Should().BeEmpty();
    }

    [Fact]
    public async Task SpeechBetweenNoise_IsKept_InItsOwnLanguage()
    {
        var ct = TestContext.Current.CancellationToken;
        await using var model = await LocalTranscriber.LoadAsync(Model, cancellationToken: ct);
        var speech = await AudioProcessor.LoadAudioAsync(
            Path.Combine(AppContext.BaseDirectory, "Fixtures", "korean-meeting-notice-11s.wav"), ct);

        var result = await model.TranscribeAsync(Wav([.. Noise(30), .. speech, .. Noise(35)]), cancellationToken: ct);

        result.Language.Should().Be("ko", "the first window is noise and says nothing about the language");
        result.Text.Should().Contain("회의").And.Contain("팀장");
        result.Segments.Should().OnlyContain(s => s.NoSpeechProb < 0.2f && s.Start >= 29 && s.Start < 45);
    }

    // The threshold is off so that the model does write for the noise; the filter has to be what leaves it out.
    [Fact]
    public async Task SpeechOnly_LeavesOutWhatIsWrittenForNoise_AndKeepsEverySpokenLine()
    {
        var ct = TestContext.Current.CancellationToken;
        await using var model = await LocalTranscriber.LoadAsync(Model, cancellationToken: ct);
        var speech = await AudioProcessor.LoadAudioAsync(
            Path.Combine(AppContext.BaseDirectory, "Fixtures", "korean-meeting-notice-11s.wav"), ct);
        var wav = Wav([.. speech, .. Noise(40)]);
        var path = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".wav");
        await File.WriteAllBytesAsync(path, wav, ct);
        try
        {
            var all = await model.TranscribeAsync(wav, new TranscribeOptions { NoSpeechThreshold = 2f, Seed = 1 }, ct);
            var filtered = await model.TranscribeAsync(wav, new TranscribeOptions { NoSpeechThreshold = 2f, Seed = 1, SpeechOnly = true }, ct);
            var streamed = new List<string>();
            await foreach (var segment in model.TranscribeStreamingAsync(path, new TranscribeOptions { NoSpeechThreshold = 2f, Seed = 1, SpeechOnly = true }, ct))
                streamed.Add(segment.Text);

            all.Segments.Should().Contain(s => s.Start > 11.5, "without the filter something is written for the noise");
            filtered.Segments.Select(s => s.Text).Should().Equal(all.Segments.Where(s => s.Start < 11).Select(s => s.Text));
            streamed.Should().Equal(filtered.Segments.Select(s => s.Text));

            all.LeftOutSegments.Should().BeEmpty("the filter was off");
            filtered.LeftOutSegments.Should().NotBeEmpty().And.OnlyContain(s => s.Start > 11 && s.AvgLogProb != null);
            filtered.LeftOutSegments.Select(s => s.Id).Should().Equal(Enumerable.Range(0, filtered.LeftOutSegments.Count));

            var labelled = await model.TranscribeAsync(
                wav, new TranscribeOptions { NoSpeechThreshold = 2f, Seed = 1, SpeechOnly = true, Diarize = true }, ct);
            labelled.LeftOutSegments.Select(s => s.Text).Should().Equal(filtered.LeftOutSegments.Select(s => s.Text));
        }
        finally
        {
            File.Delete(path);
        }
    }

    // Quiet pink-like noise: white noise through a one-pole low-pass, the same samples every time.
    private static float[] Noise(int seconds)
    {
        var random = new Random(7);
        var samples = new float[seconds * Rate];
        var state = 0f;
        for (var i = 0; i < samples.Length; i++)
        {
            state = 0.9f * state + 0.1f * (float)(random.NextDouble() * 2 - 1);
            samples[i] = 0.01f * state;
        }

        return samples;
    }

    private static byte[] Wav(float[] samples)
    {
        using var stream = new MemoryStream();
        using var writer = new BinaryWriter(stream);
        writer.Write("RIFF"u8);
        writer.Write(36 + samples.Length * 2);
        writer.Write("WAVEfmt "u8);
        writer.Write(16);
        writer.Write((short)1);
        writer.Write((short)1);
        writer.Write(Rate);
        writer.Write(Rate * 2);
        writer.Write((short)2);
        writer.Write((short)16);
        writer.Write("data"u8);
        writer.Write(samples.Length * 2);
        foreach (var sample in samples)
            writer.Write((short)Math.Clamp(sample * 32767f, short.MinValue, short.MaxValue));
        writer.Flush();
        return stream.ToArray();
    }
}
